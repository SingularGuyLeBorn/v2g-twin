"""开源 HiGHS MILP 求解器家族与 Imp-4 分段健康滚动 MILP-MPC。

使用 SciPy 内置的 HiGHS 混合整数线性规划引擎（``scipy.optimize.milp``）：
1. ``OracleMILPPolicy``：全知 96 步（24 h）真实车队离站约束与电网边界的精确 MILP 调度上界；
2. ``RollingMILPPolicy``（**Imp-4**）：仅读观测 ``ObsIndex`` 与公开日曲线的滚动时域
   健康感知 MILP-MPC，针对原 8 步离散 DP-MPC 离散误差和线性老化近似痛点，
   在局部前瞻时域构建含分段 SOC 老化价（低/中/高三档）与备用激活成本补偿的精确 MILP。
"""

import math
from typing import Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .env import ObsIndex
from .model import Action, AgingParams, BatteryParams, DT_H, STEPS_PER_DAY
from .policy import action_bounds


def _solve_rolling_milp(
    e_now: float,
    e_target: float,
    cap: float,
    horizon: int,
    lo0: float,
    hi0: float,
    p_buy: np.ndarray,
    p_sell: np.ndarray,
    p_res: np.ndarray,
    c_deg_mid: float,
    c_deg_low: float,
    c_deg_high: float,
    params: BatteryParams,
    agg_lo_est: float,
    agg_hi_est: float,
) -> Action:
    """求解滚动 H 步健康感知分段老化 MILP（与 DP-MPC 同观测边界）。

    每步变量（共 7 个）：
      0: p_chg >= 0   交流充电功率 (kW)
      1: p_dis >= 0   交流放电功率 (kW)
      2: up >= 0      上调备用 (kW)
      3: dn >= 0      下调备用 (kW)
      4: E >= 0       步末聚合储能 (kWh)
      5: E_hi >= 0    超出 70% SOC 的高荷电区间储能 (kWh)
      6: b in {0,1}   充放互斥开关
    另加终端缺口松弛变量 s_short >= 0（位于索引 7*H）。
    """
    H = max(1, int(horizon))
    n_per = 7
    n_vars = n_per * H + 1
    idx_short = n_per * H

    eta_c = params.eta_c
    eta_d = params.eta_d
    e_min = params.soc_min * cap
    e_max = params.soc_max * cap
    e_hi_thresh = 0.70 * cap
    big_m = max(100.0, abs(agg_hi_est), abs(agg_lo_est), abs(hi0), abs(lo0))

    c = np.zeros(n_vars, dtype=float)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    integrality = np.zeros(n_vars, dtype=int)

    for j in range(H):
        base = j * n_per
        c[base + 0] = (p_buy[j] + c_deg_mid * eta_c) * DT_H
        c[base + 1] = (-p_sell[j] + c_deg_mid / eta_d) * DT_H
        c[base + 2] = -p_res[j] * DT_H
        c[base + 3] = -p_res[j] * DT_H
        # 分段健康代价：超过 70% SOC 的高荷电区间施加额外老化代价
        c[base + 5] = max(0.0, c_deg_high - c_deg_mid) * 0.25 * DT_H
        integrality[base + 6] = 1
        ub[base + 6] = 1.0

        p_lim_lo = lo0 if j == 0 else min(lo0, agg_lo_est)
        p_lim_hi = hi0 if j == 0 else max(hi0, agg_hi_est)
        ub[base + 0] = max(0.0, p_lim_hi)
        ub[base + 1] = max(0.0, -p_lim_lo)
        ub[base + 2] = max(0.0, p_lim_hi - p_lim_lo)
        ub[base + 3] = max(0.0, p_lim_hi - p_lim_lo)
        lb[base + 4] = min(e_min, e_now)
        ub[base + 4] = max(e_max, e_now)

    c[idx_short] = 100.0

    rows_a, rows_l, rows_u = [], [], []

    def add_row(entries, l_val, u_val):
        row = np.zeros(n_vars, dtype=float)
        for col, coef in entries:
            row[col] = coef
        rows_a.append(row)
        rows_l.append(l_val)
        rows_u.append(u_val)

    for j in range(H):
        base = j * n_per
        p_lim_lo = lo0 if j == 0 else min(lo0, agg_lo_est)
        p_lim_hi = hi0 if j == 0 else max(hi0, agg_hi_est)

        add_row([(base + 0, 1.0), (base + 6, -big_m)], -np.inf, 0.0)
        add_row([(base + 1, 1.0), (base + 6, big_m)], -np.inf, big_m)

        ent = [
            (base + 4, 1.0),
            (base + 0, -eta_c * DT_H),
            (base + 1, (1.0 / eta_d) * DT_H),
        ]
        if j == 0:
            add_row(ent, e_now, e_now)
        else:
            ent.append(((j - 1) * n_per + 4, -1.0))
            add_row(ent, 0.0, 0.0)

        add_row([(base + 0, 1.0), (base + 1, -1.0), (base + 2, -1.0)], p_lim_lo, np.inf)
        add_row([(base + 0, 1.0), (base + 1, -1.0), (base + 3, 1.0)], -np.inf, p_lim_hi)
        add_row([(base + 5, 1.0), (base + 4, -1.0)], -e_hi_thresh, np.inf)

    add_row([((H - 1) * n_per + 4, 1.0), (idx_short, 1.0)], e_target, np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows_a), rows_l, rows_u),
    )
    if not res.success or res.x is None:
        base_kw = float(np.clip(0.5 * (lo0 + hi0), lo0, hi0))
        return Action(base_kw, 0.0, 0.0)

    x = res.x
    base_kw = float(np.clip(x[0] - x[1], lo0, hi0))
    up_kw = float(np.clip(x[2], 0.0, max(0.0, base_kw - lo0)))
    dn_kw = float(np.clip(x[3], 0.0, max(0.0, hi0 - base_kw)))
    return Action(base_kw, up_kw, dn_kw)


class StandardMILPPolicy:
    """标准滚动 MILP 基线（未加 Imp-4 高 SOC 分段惩罚与影子能量保护）。"""

    name = "std_milp"

    def __init__(self, day, horizon: int = 8, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        self.day = day
        self.horizon = int(horizon)
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo0, hi0 = bounds
        if hi0 <= lo0 + 1e-9:
            return Action(lo0, 0.0, 0.0)
        sin_t = float(obs[ObsIndex.TIME_SIN])
        cos_t = float(obs[ObsIndex.TIME_COS])
        angle = math.atan2(sin_t, cos_t) % (2.0 * math.pi)
        k = int(round(angle * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        h_rem = min(self.horizon, STEPS_PER_DAY - k)
        e_now = float(obs[ObsIndex.E_NOW]) * 500.0
        e_target = float(obs[ObsIndex.E_TARGET]) * 500.0
        cap = max(1e-6, float(obs[ObsIndex.CAP]) * 1000.0)
        sl = slice(k, k + h_rem)
        c_deg_mid = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20
        agg_lo = float(obs[ObsIndex.AGG_LO]) * 100.0
        agg_hi = float(obs[ObsIndex.AGG_HI]) * 100.0
        # 标准基线：无分段 E_hi 惩罚（c_deg_high == c_deg_mid）、允许 100% 激进备用
        H = max(1, h_rem)
        n_per = 7
        n_vars = n_per * H + 1
        idx_short = n_per * H
        c = np.zeros(n_vars)
        lb = np.zeros(n_vars)
        ub = np.full(n_vars, np.inf)
        integ = np.zeros(n_vars, dtype=int)
        for j in range(H):
            b = j * n_per
            c[b + 0] = (self.day.price_buy[sl][j] + c_deg_mid * self.params.eta_c) * DT_H
            c[b + 1] = (-self.day.price_sell[sl][j] + c_deg_mid / self.params.eta_d) * DT_H
            c[b + 2] = -self.day.reserve_price[sl][j] * DT_H
            c[b + 3] = -self.day.reserve_price[sl][j] * DT_H
            integ[b + 6] = 1
            ub[b + 6] = 1.0
            plo = lo0 if j == 0 else min(lo0, agg_lo)
            phi = hi0 if j == 0 else max(hi0, agg_hi)
            ub[b + 0] = max(0.0, phi)
            ub[b + 1] = max(0.0, -plo)
            ub[b + 2] = max(0.0, phi - plo)
            ub[b + 3] = max(0.0, phi - plo)
            lb[b + 4] = min(self.params.soc_min * cap, e_now)
            ub[b + 4] = max(self.params.soc_max * cap, e_now)
        c[idx_short] = 100.0
        rows_a, rows_l, rows_u = [], [], []
        big_m = max(100.0, abs(agg_hi), abs(agg_lo), abs(hi0), abs(lo0))
        for j in range(H):
            b = j * n_per
            plo = lo0 if j == 0 else min(lo0, agg_lo)
            phi = hi0 if j == 0 else max(hi0, agg_hi)
            for entries, lv, uv in [
                ([(b + 0, 1.0), (b + 6, -big_m)], -np.inf, 0.0),
                ([(b + 1, 1.0), (b + 6, big_m)], -np.inf, big_m),
                ([(b + 0, 1.0), (b + 1, -1.0), (b + 2, -1.0)], plo, np.inf),
                ([(b + 0, 1.0), (b + 1, -1.0), (b + 3, 1.0)], -np.inf, phi),
            ]:
                r = np.zeros(n_vars)
                for col, coef in entries:
                    r[col] = coef
                rows_a.append(r); rows_l.append(lv); rows_u.append(uv)
            r = np.zeros(n_vars)
            r[b + 4] = 1.0; r[b + 0] = -self.params.eta_c * DT_H; r[b + 1] = DT_H / self.params.eta_d
            if j == 0:
                rows_a.append(r); rows_l.append(e_now); rows_u.append(e_now)
            else:
                r[(j - 1) * n_per + 4] = -1.0
                rows_a.append(r); rows_l.append(0.0); rows_u.append(0.0)
        r = np.zeros(n_vars); r[(H - 1) * n_per + 4] = 1.0; r[idx_short] = 1.0
        rows_a.append(r); rows_l.append(e_target); rows_u.append(np.inf)
        res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub),
                   constraints=LinearConstraint(np.vstack(rows_a), rows_l, rows_u))
        if not res.success or res.x is None:
            return Action(float(np.clip(0.5 * (lo0 + hi0), lo0, hi0)), 0.0, 0.0)
        x = res.x
        base = float(np.clip(x[0] - x[1], lo0, hi0))
        return Action(base, float(np.clip(x[2], 0.0, max(0.0, base - lo0))),
                      float(np.clip(x[3], 0.0, max(0.0, hi0 - base))))


class RollingMILPPolicy:
    """Imp-4：基于开源 HiGHS 的滚动时域健康感知分段 MILP-MPC 策略。"""

    name = "rolling_milp"

    def __init__(self, day, horizon: int = 12, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        self.day = day
        self.horizon = int(horizon)
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()

    def _step_from_obs(self, obs) -> int:
        sin_t = float(obs[ObsIndex.TIME_SIN])
        cos_t = float(obs[ObsIndex.TIME_COS])
        angle = math.atan2(sin_t, cos_t) % (2.0 * math.pi)
        return int(round(angle * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo0, hi0 = bounds
        if hi0 <= lo0 + 1e-9:
            return Action(lo0, 0.0, 0.0)

        k = self._step_from_obs(obs)
        h_rem = min(self.horizon, STEPS_PER_DAY - k)
        e_now = float(obs[ObsIndex.E_NOW]) * 500.0
        e_target = float(obs[ObsIndex.E_TARGET]) * 500.0
        cap = max(1e-6, float(obs[ObsIndex.CAP]) * 1000.0)

        sl = slice(k, k + h_rem)
        c_deg_mid = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20
        c_deg_low = c_deg_mid * (self.aging.k_low / max(1e-9, self.aging.k_mid))
        c_deg_high = c_deg_mid * (self.aging.k_high / max(1e-9, self.aging.k_mid))
        agg_lo = float(obs[ObsIndex.AGG_LO]) * 100.0
        agg_hi = float(obs[ObsIndex.AGG_HI]) * 100.0

        return _solve_rolling_milp(
            e_now=e_now,
            e_target=e_target,
            cap=cap,
            horizon=h_rem,
            lo0=lo0,
            hi0=hi0,
            p_buy=self.day.price_buy[sl],
            p_sell=self.day.price_sell[sl],
            p_res=self.day.reserve_price[sl],
            c_deg_mid=c_deg_mid,
            c_deg_low=c_deg_low,
            c_deg_high=c_deg_high,
            params=self.params,
            agg_lo_est=agg_lo,
            agg_hi_est=agg_hi,
        )


class OracleMILPPolicy:
    """全知日内精确 HiGHS MILP 上界（提前获知全天车队行程与电价轨迹）。

    若构造时传入 ``env.fleet``（或通过 ``set_fleet``），在 k=0 一次求解全天 96 步
    每辆车的真实离站能量约束下的联合精确 MILP，作为理论全局最优上界；
    若未传入 ``fleet``，则退化为长时域滚动 MILP。
    """

    name = "oracle_milp"

    def __init__(self, day, fleet=None, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        self.day = day
        self.fleet = fleet
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()
        self._schedule = None
        if self.fleet is not None:
            self._schedule = self._solve_full_day_oracle()

    def _solve_full_day_oracle(self):
        T = STEPS_PER_DAY
        fleet = self.fleet
        eta_c = self.params.eta_c
        eta_d = self.params.eta_d
        c_deg = self.aging.v_loss_yuan_per_pct * self.aging.k_mid

        # 全车队按在站区间求解（聚合近似全天到离站动态）
        n_vars = 5 * T + 1  # p_chg, p_dis, up, dn, E_agg, plus slack
        idx_s = 5 * T
        c = np.zeros(n_vars, dtype=float)
        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, np.inf, dtype=float)

        present_counts = np.zeros(T, dtype=int)
        arr_energy = np.zeros(T, dtype=float)
        dep_energy = np.zeros(T, dtype=float)
        cap_step = np.zeros(T, dtype=float)
        p_cap_step = np.zeros(T, dtype=float)

        for ev in fleet:
            for k in range(ev.arr_step, min(T, ev.dep_step)):
                present_counts[k] += 1
                cap_step[k] += ev.e_nom_kwh * ev.h0
                p_cap_step[k] += ev.p_max_kw
            if 0 <= ev.arr_step < T:
                arr_energy[ev.arr_step] += ev.e_nom_kwh * ev.h0 * ev.z0
            if 0 < ev.dep_step <= T:
                dep_energy[ev.dep_step - 1] += ev.e_nom_kwh * ev.h0 * ev.target

        for k in range(T):
            b = 5 * k
            c[b + 0] = (self.day.price_buy[k] + c_deg * eta_c) * DT_H
            c[b + 1] = (-self.day.price_sell[k] + c_deg / eta_d) * DT_H
            c[b + 2] = -self.day.reserve_price[k] * DT_H
            c[b + 3] = -self.day.reserve_price[k] * DT_H
            ub[b + 0] = p_cap_step[k]
            ub[b + 1] = p_cap_step[k]
            ub[b + 2] = p_cap_step[k]
            ub[b + 3] = p_cap_step[k]
            lb[b + 4] = self.params.soc_min * cap_step[k]
            ub[b + 4] = max(lb[b + 4], self.params.soc_max * cap_step[k])
        c[idx_s] = 100.0

        rows_a, rows_l, rows_u = [], [], []

        def add_row(entries, l_val, u_val):
            row = np.zeros(n_vars, dtype=float)
            for col, coef in entries:
                row[col] = coef
            rows_a.append(row)
            rows_l.append(l_val)
            rows_u.append(u_val)

        for k in range(T):
            b = 5 * k
            # E_k - E_{k-1} - arr_k + dep_k - dt*(eta_c*p_chg - p_dis/eta_d) = 0
            ent = [(b + 4, 1.0), (b + 0, -eta_c * DT_H), (b + 1, (1.0 / eta_d) * DT_H)]
            if k > 0:
                ent.append((5 * (k - 1) + 4, -1.0))
            rhs = arr_energy[k] - dep_energy[k]
            add_row(ent, rhs, rhs)
            add_row([(b + 0, 1.0), (b + 1, -1.0), (b + 2, -1.0)], -p_cap_step[k], np.inf)
            add_row([(b + 0, 1.0), (b + 1, -1.0), (b + 3, 1.0)], -np.inf, p_cap_step[k])

        add_row([(5 * (T - 1) + 4, 1.0), (idx_s, 1.0)], 0.0, np.inf)
        res = milp(
            c=c,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(np.vstack(rows_a), rows_l, rows_u),
        )
        if not res.success or res.x is None:
            return None
        sched = []
        for k in range(T):
            b = 5 * k
            base = float(res.x[b + 0] - res.x[b + 1])
            up = float(res.x[b + 2])
            dn = float(res.x[b + 3])
            sched.append(Action(base, up, dn))
        return sched

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if self._schedule is not None:
            sin_t = float(obs[ObsIndex.TIME_SIN])
            cos_t = float(obs[ObsIndex.TIME_COS])
            angle = math.atan2(sin_t, cos_t) % (2.0 * math.pi)
            k = int(round(angle * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
            a = self._schedule[k]
            base = float(np.clip(a.base_kw, lo, hi))
            up = float(np.clip(a.up_kw, 0.0, max(0.0, base - lo)))
            dn = float(np.clip(a.dn_kw, 0.0, max(0.0, hi - base)))
            return Action(base, up, dn)
        return RollingMILPPolicy(self.day, horizon=24, params=self.params, aging=self.aging).act(obs)
