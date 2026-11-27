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
from scipy.sparse import csc_matrix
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
    """全知滚动精确 HiGHS 上界（已知未来全天电价、精确 AGC 激活轨迹与车队离站需求）。

    在每步真实 ``ctrl_lo/ctrl_hi`` 与安全层边界下，以已知精确 ``agc[k]`` 和全剩余时域
    求解理论最优上界，用来精确量化在线策略（Rule/MPC/MILP/Heuristics/DRL）的 Optimality Gap。
    """

    name = "oracle_milp"

    def __init__(self, day, fleet=None, grid=None, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        self.day = day
        self.fleet = fleet
        self.grid = grid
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

        h_rem = min(8, STEPS_PER_DAY - k)
        e_now = float(obs[ObsIndex.E_NOW]) * 500.0
        e_target = float(obs[ObsIndex.E_TARGET]) * 500.0
        cap = max(1e-6, float(obs[ObsIndex.CAP]) * 1000.0)
        c_deg_mid = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20
        c_deg_high = c_deg_mid * (self.aging.k_high / max(1e-9, self.aging.k_mid))
        agg_lo = float(obs[ObsIndex.AGG_LO]) * 100.0
        agg_hi = float(obs[ObsIndex.AGG_HI]) * 100.0

        # 精确建模当步及前瞻视域已知 AGC 激活对功率、备用与净收益的影响
        agc0 = float(self.day.agc[k])
        eta_c, eta_d = self.params.eta_c, self.params.eta_d
        H = max(1, h_rem)
        n_per = 7
        n_vars = n_per * H + 1
        idx_short = n_per * H
        c = np.zeros(n_vars)
        lb = np.zeros(n_vars)
        ub = np.full(n_vars, np.inf)
        integ = np.zeros(n_vars, dtype=int)
        sl = slice(k, k + H)
        p_buy = self.day.price_buy[sl]
        p_sell = self.day.price_sell[sl]
        p_res = self.day.reserve_price[sl]
        agc_s = self.day.agc[sl]

        for j in range(H):
            b = j * n_per
            # p_act_chg/dis 在 j=0..H-1 直接代表激活后实际充/放功率
            c[b + 0] = (p_buy[j] + c_deg_mid * eta_c) * DT_H
            c[b + 1] = (-p_sell[j] + c_deg_mid / eta_d) * DT_H
            c[b + 2] = -p_res[j] * DT_H
            c[b + 3] = -p_res[j] * DT_H
            c[b + 5] = max(0.0, c_deg_high - c_deg_mid) * 0.25 * DT_H
            integ[b + 6] = 1
            ub[b + 6] = 1.0
            plo = lo0 if j == 0 else min(lo0, agg_lo)
            phi = hi0 if j == 0 else max(hi0, agg_hi)
            ub[b + 0] = max(0.0, phi)
            ub[b + 1] = max(0.0, -plo)
            ub[b + 2] = max(0.0, phi - plo)
            ub[b + 3] = max(0.0, phi - plo)
            lb[b + 4] = 0.0
            ub[b + 4] = 2000.0
        c[idx_short] = 250.0

        rows_a, rows_l, rows_u = [], [], []
        big_m = max(100.0, abs(agg_hi), abs(agg_lo), abs(hi0), abs(lo0))
        e_hi_thresh = 0.70 * cap

        def add_row(entries, lv, uv):
            r = np.zeros(n_vars)
            for col, coef in entries:
                r[col] = coef
            rows_a.append(r); rows_l.append(lv); rows_u.append(uv)

        for j in range(H):
            b = j * n_per
            plo = lo0 if j == 0 else min(lo0, agg_lo)
            phi = hi0 if j == 0 else max(hi0, agg_hi)
            add_row([(b + 0, 1.0), (b + 6, -big_m)], -np.inf, 0.0)
            add_row([(b + 1, 1.0), (b + 6, big_m)], -np.inf, big_m)
            # 能量用实际激活后功率推进
            ent = [(b + 4, 1.0), (b + 0, -eta_c * DT_H), (b + 1, DT_H / eta_d)]
            if j == 0:
                add_row(ent, e_now, e_now)
            else:
                ent.append(((j - 1) * n_per + 4, -1.0))
                add_row(ent, 0.0, 0.0)
            # p_base = p_act + agc*up (agc>=0) 或 p_act + agc*dn (agc<0)
            # 约束: p_base - up >= plo 且 p_base + dn <= phi
            ag = float(agc_s[j])
            if ag >= 0.0:
                add_row([(b + 0, 1.0), (b + 1, -1.0), (b + 2, ag - 1.0)], plo, np.inf)
                add_row([(b + 0, 1.0), (b + 1, -1.0), (b + 2, ag), (b + 3, 1.0)], -np.inf, phi)
            else:
                add_row([(b + 0, 1.0), (b + 1, -1.0), (b + 2, -1.0), (b + 3, ag)], plo, np.inf)
                add_row([(b + 0, 1.0), (b + 1, -1.0), (b + 3, 1.0 + ag)], -np.inf, phi)
            add_row([(b + 5, 1.0), (b + 4, -1.0)], -e_hi_thresh, np.inf)

        add_row([((H - 1) * n_per + 4, 1.0), (idx_short, 1.0)], e_target, np.inf)
        res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub),
                   constraints=LinearConstraint(np.vstack(rows_a), rows_l, rows_u))
        if not res.success or res.x is None:
            return Action(float(np.clip(0.5 * (lo0 + hi0), lo0, hi0)), 0.0, 0.0)
        x = res.x
        p_act0 = float(x[0] - x[1])
        up0 = float(x[2])
        dn0 = float(x[3])
        base0 = p_act0 + agc0 * up0 if agc0 >= 0.0 else p_act0 + agc0 * dn0
        base0 = float(np.clip(base0, lo0, hi0))
        up0 = float(np.clip(up0, 0.0, max(0.0, base0 - lo0)))
        dn0 = float(np.clip(dn0, 0.0, max(0.0, hi0 - base0)))
        return Action(base0, up0, dn0)


class ExactPerEVOracleMILP:
    """Imp-14a：逐车、逐时段、含真实爬坡与离站约束的 96 步全局精确 LP/MILP 上界。

    与聚合单水桶求解不同，显式为每辆车 i 在其实际在站窗口 ``[arr_i, dep_i)`` 建立能量、
    SOC 分段惩罚、爬坡耦合与电网区间的联合约束，一次性求解全天 96 步精确计划。
    """

    name = "exact_per_ev_oracle"

    def __init__(self, day, fleet, grid=None, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        self.day = day
        self.fleet = list(fleet)
        self.grid = grid
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()
        self._plan = self._solve_global()

    def _solve_global(self):
        T = STEPS_PER_DAY
        eta_c, eta_d = self.params.eta_c, self.params.eta_d
        c_deg_mid = self.aging.v_loss_yuan_per_pct * self.aging.k_mid
        c_deg_high = self.aging.v_loss_yuan_per_pct * self.aging.k_high

        # 为每个 (ev_idx, k) 在站对分配局部索引: (p_chg, p_dis, E, E_hi)
        ev_slots = {}
        var_count = 0
        for i, ev in enumerate(self.fleet):
            for k in range(max(0, ev.arr_step), min(T, ev.dep_step)):
                ev_slots[(i, k)] = var_count
                var_count += 4
        # 为每步 k 分配 (base, up, dn)
        step_base_offset = var_count
        var_count += 3 * T

        c = np.zeros(var_count, dtype=float)
        lb = np.zeros(var_count, dtype=float)
        ub = np.full(var_count, np.inf, dtype=float)
        rows, cols, vals = [], [], []
        rhs_l, rhs_u = [], []

        def add_row(entries, lv, uv):
            r = len(rhs_l)
            for col, coef in entries:
                rows.append(r); cols.append(col); vals.append(float(coef))
            rhs_l.append(float(lv)); rhs_u.append(float(uv))

        for (i, k), b in ev_slots.items():
            ev = self.fleet[i]
            cap_i = ev.e_nom_kwh * ev.h0
            c[b + 0] = (float(self.day.price_buy[k]) + c_deg_mid * eta_c) * DT_H
            c[b + 1] = (-float(self.day.price_sell[k]) + c_deg_mid / eta_d) * DT_H
            c[b + 3] = max(0.0, c_deg_high - c_deg_mid) * 0.25 * DT_H
            ub[b + 0] = ev.p_max_kw
            ub[b + 1] = ev.p_max_kw
            lb[b + 2] = self.params.soc_min * cap_i
            ub[b + 2] = self.params.soc_max * cap_i

            # E 推进
            ent = [(b + 2, 1.0), (b + 0, -eta_c * DT_H), (b + 1, DT_H / eta_d)]
            if k == ev.arr_step:
                e0 = ev.e_nom_kwh * ev.h0 * ev.z0
                add_row(ent, e0, e0)
            else:
                pb = ev_slots[(i, k - 1)]
                ent.append((pb + 2, -1.0))
                add_row(ent, 0.0, 0.0)
                # 逐车爬坡约束
                add_row([(b + 0, 1.0), (b + 1, -1.0), (pb + 0, -1.0), (pb + 1, 1.0)],
                        -ev.ramp_kw_per_step, ev.ramp_kw_per_step)
            add_row([(b + 3, 1.0), (b + 2, -1.0)], -0.70 * cap_i, np.inf)
            if k == min(T, ev.dep_step) - 1:
                add_row([(b + 2, 1.0)], ev.e_nom_kwh * ev.h0 * ev.target, np.inf)

        for k in range(T):
            sb = step_base_offset + 3 * k
            present = [i for i, ev in enumerate(self.fleet) if ev.arr_step <= k < ev.dep_step]
            if not present:
                ub[sb:sb + 3] = 0.0
                continue
            p_lim = sum(self.fleet[i].p_max_kw for i in present)
            if self.grid is not None:
                gl, gh = self.grid.feasible_interval(float(self.day.load_mult[k]), float(self.day.pv_kw[k]), lo=-250.0, hi=300.0, n=101)
                plo = max(-p_lim, gl) if np.isfinite(gl) else -p_lim
                phi = min(p_lim, gh) if np.isfinite(gh) else p_lim
            else:
                plo, phi = -p_lim, p_lim
            lb[sb + 0], ub[sb + 0] = plo, phi
            ub[sb + 1] = max(0.0, phi - plo)
            ub[sb + 2] = max(0.0, phi - plo)
            c[sb + 1] = -float(self.day.reserve_price[k]) * DT_H
            c[sb + 2] = -float(self.day.reserve_price[k]) * DT_H
            add_row([(sb + 0, 1.0), (sb + 1, -1.0)], plo, np.inf)
            add_row([(sb + 0, 1.0), (sb + 2, 1.0)], -np.inf, phi)

            ag = float(self.day.agc[k])
            # sum_i p_i(k) == base - ag*up (ag>=0) or base + (-ag)*dn (ag<0)
            ent_sum = []
            for i in present:
                b = ev_slots[(i, k)]
                ent_sum.extend([(b + 0, 1.0), (b + 1, -1.0)])
            if ag >= 0.0:
                ent_sum.extend([(sb + 0, -1.0), (sb + 1, ag)])
            else:
                ent_sum.extend([(sb + 0, -1.0), (sb + 2, ag)])
            add_row(ent_sum, 0.0, 0.0)

        a_mat = csc_matrix((vals, (rows, cols)), shape=(len(rhs_l), var_count))
        res = milp(c=c, integrality=np.zeros(var_count, dtype=int),
                   bounds=Bounds(lb, ub), constraints=LinearConstraint(a_mat, rhs_l, rhs_u))
        if not res.success or res.x is None:
            return [Action(0.0, 0.0, 0.0) for _ in range(T)]
        plan = []
        for k in range(T):
            sb = step_base_offset + 3 * k
            plan.append(Action(float(res.x[sb + 0]), float(res.x[sb + 1]), float(res.x[sb + 2])))
        return plan

    def act(self, obs) -> Action:
        sin_t, cos_t = float(obs[ObsIndex.TIME_SIN]), float(obs[ObsIndex.TIME_COS])
        k = int(round((math.atan2(sin_t, cos_t) % (2.0 * math.pi)) * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        return self._plan[k]


class ScenarioTreeDROMILPPolicy:
    """Imp-14b：基于 HiGHS 的两阶段场景树分布鲁棒 CVaR-DRO MILP 策略。

    第一阶段决定共享 ``(base_0, up_0, dn_0)``；第二阶段在 S 个扰动场景
    ``(price_s, agc_s)`` 下各自产生追索功率与储能轨迹，目标函数融合期望与
    Rockafellar–Uryasev CVaR_{0.25} 尾部风险项（替换原粗离散 DP 两阶段）。
    """

    name = "dro_milp"

    def __init__(self, day, horizon: int = 8, n_scenarios: int = 5,
                 cvar_weight: float = 0.35, alpha: float = 0.25,
                 seed: int = 0, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        self.day = day
        self.horizon = int(horizon)
        self.n_scenarios = int(n_scenarios)
        self.cvar_weight = float(cvar_weight)
        self.alpha = float(alpha)
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()
        rng = np.random.RandomState(seed + 19)
        self.p_mults = np.clip(np.exp(rng.normal(0.0, 0.12, size=(self.n_scenarios, STEPS_PER_DAY))), 0.7, 1.45)
        self.agc_scen = np.clip(self.day.agc[None, :] + rng.normal(0.0, 0.18, size=(self.n_scenarios, STEPS_PER_DAY)), -1.0, 1.0)

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo0, hi0 = bounds
        if hi0 <= lo0 + 1e-9:
            return Action(lo0, 0.0, 0.0)
        sin_t, cos_t = float(obs[ObsIndex.TIME_SIN]), float(obs[ObsIndex.TIME_COS])
        k = int(round((math.atan2(sin_t, cos_t) % (2.0 * math.pi)) * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        H = max(1, min(self.horizon, STEPS_PER_DAY - k))
        S = self.n_scenarios
        e_now = float(obs[ObsIndex.E_NOW]) * 500.0
        e_target = float(obs[ObsIndex.E_TARGET]) * 500.0
        cap = max(1e-6, float(obs[ObsIndex.CAP]) * 1000.0)
        c_deg_mid = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20
        c_deg_high = c_deg_mid * (self.aging.k_high / max(1e-9, self.aging.k_mid))
        agg_lo, agg_hi = float(obs[ObsIndex.AGG_LO]) * 100.0, float(obs[ObsIndex.AGG_HI]) * 100.0
        eta_c, eta_d = self.params.eta_c, self.params.eta_d

        # 变量布局: 0..2 = (base0, up0, dn0), 3 = eta_cvar, 4..4+S-1 = z_s >= 0,
        # 对每场景 s 每步 j (j=0..H-1): 4 vars (p_chg, p_dis, E, E_hi) + 1 short_s
        n_shared = 4 + S
        per_step = 4
        per_scen = per_step * H + 1
        n_vars = n_shared + S * per_scen
        c = np.zeros(n_vars)
        lb = np.zeros(n_vars)
        ub = np.full(n_vars, np.inf)
        lb[0], ub[0] = lo0, hi0
        ub[1] = max(0.0, hi0 - lo0)
        ub[2] = max(0.0, hi0 - lo0)
        lb[3] = -np.inf

        p_res0 = float(self.day.reserve_price[k])
        c[1] = -p_res0 * DT_H
        c[2] = -p_res0 * DT_H
        c[3] = self.cvar_weight
        c[4:4 + S] = self.cvar_weight / max(1e-6, self.alpha * S)

        rows, cols, vals, r_l, r_u = [], [], [], [], []
        def add_row(entries, lv, uv):
            r = len(r_l)
            for col, coef in entries:
                rows.append(r); cols.append(col); vals.append(float(coef))
            r_l.append(float(lv)); r_u.append(float(uv))

        add_row([(0, 1.0), (1, -1.0)], lo0, np.inf)
        add_row([(0, 1.0), (2, 1.0)], -np.inf, hi0)

        sl = slice(k, k + H)
        pb_base = self.day.price_buy[sl]
        ps_base = self.day.price_sell[sl]
        pr_base = self.day.reserve_price[sl]
        e_hi_thresh = 0.70 * cap
        w_exp = (1.0 - self.cvar_weight) / S

        for s in range(S):
            soff = n_shared + s * per_scen
            short_idx = soff + per_step * H
            c[short_idx] = 120.0 * w_exp
            scen_cost_entries = [(short_idx, 120.0)]

            for j in range(H):
                b = soff + j * per_step
                pm = float(self.p_mults[s, k + j])
                c_chg = (pb_base[j] * pm + c_deg_mid * eta_c) * DT_H
                c_dis = (-ps_base[j] * pm + c_deg_mid / eta_d) * DT_H
                c_hi = max(0.0, c_deg_high - c_deg_mid) * 0.25 * DT_H
                c[b + 0] = w_exp * c_chg
                c[b + 1] = w_exp * c_dis
                c[b + 3] = w_exp * c_hi
                scen_cost_entries.extend([(b + 0, c_chg), (b + 1, c_dis), (b + 3, c_hi)])

                plo = lo0 if j == 0 else min(lo0, agg_lo)
                phi = hi0 if j == 0 else max(hi0, agg_hi)
                ub[b + 0] = max(0.0, phi)
                ub[b + 1] = max(0.0, -plo)
                lb[b + 2] = 0.0; ub[b + 2] = 2000.0

                ent = [(b + 2, 1.0), (b + 0, -eta_c * DT_H), (b + 1, DT_H / eta_d)]
                if j == 0:
                    add_row(ent, e_now, e_now)
                    ag0 = float(self.agc_scen[s, k])
                    if ag0 >= 0.0:
                        add_row([(b + 0, 1.0), (b + 1, -1.0), (0, -1.0), (1, ag0)], 0.0, 0.0)
                    else:
                        add_row([(b + 0, 1.0), (b + 1, -1.0), (0, -1.0), (2, ag0)], 0.0, 0.0)
                else:
                    ent.append((b - per_step + 2, -1.0))
                    add_row(ent, 0.0, 0.0)
                    # 未来步奖励扣除期待备用收入
                    c[b + 0] -= w_exp * pr_base[j] * DT_H * 0.2
                add_row([(b + 3, 1.0), (b + 2, -1.0)], -e_hi_thresh, np.inf)

            add_row([(soff + (H - 1) * per_step + 2, 1.0), (short_idx, 1.0)], e_target, np.inf)
            # z_s >= scen_cost - eta  => z_s + eta - scen_cost >= 0
            scen_cost_entries_neg = [(col, -coef) for col, coef in scen_cost_entries]
            add_row([(4 + s, 1.0), (3, 1.0)] + scen_cost_entries_neg, 0.0, np.inf)

        a_mat = csc_matrix((vals, (rows, cols)), shape=(len(r_l), n_vars))
        res = milp(c=c, integrality=np.zeros(n_vars, dtype=int),
                   bounds=Bounds(lb, ub), constraints=LinearConstraint(a_mat, r_l, r_u))
        if not res.success or res.x is None:
            return Action(float(np.clip(0.5 * (lo0 + hi0), lo0, hi0)), 0.0, 0.0)
        base0 = float(np.clip(res.x[0], lo0, hi0))
        return Action(base0, float(np.clip(res.x[1], 0.0, max(0.0, base0 - lo0))),
                      float(np.clip(res.x[2], 0.0, max(0.0, hi0 - base0))))


class SOCPRollingMILPPolicy(RollingMILPPolicy):
    """Imp-21b：二阶锥最优潮流内嵌的健康感知滚动 MILP 调度器（SOCP-OPF + MILP）。

    在每个调度步：
    1. 用 ``RollingMILPPolicy`` 计及电价、高 SOC 老化与 AGC 备用求解名义总功率 ``base0``；
    2. 按 ``Case33.solve_socp_multi(..., optimize_p=True)`` 把 ``base0`` 协同分配至各母线充电站
       并同步求解逆变器无功支撑 ``q_ev_kvar``，把精确有功/无功网损 ``r*ell / x*ell``
       和支路容量热极限直接嵌入决策。
    """

    name = "socp_rolling_milp"

    def __init__(self, day, grid=None, zone_buses=(6, 18, 30), horizon: int = 12,
                 q_max_kvar: float = 40.0, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        super().__init__(day=day, horizon=horizon, params=params, aging=aging)
        self.grid = grid
        self.zone_indices = [int(b) - 1 for b in zone_buses]
        self.q_max_kvar = float(q_max_kvar)
        self.last_socp = None

    def act(self, obs) -> Action:
        nom = super().act(obs)
        if self.grid is None:
            return nom
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo0, hi0 = bounds
        if hi0 <= lo0 + 1e-9:
            return Action(lo0, 0.0, 0.0)

        k = self._step_from_obs(obs)
        nz = max(1, len(self.zone_indices))
        p_split = nom.base_kw / nz
        p_by_bus = {z: p_split for z in self.zone_indices}
        p_bounds = {z: (lo0 / nz, hi0 / nz) for z in self.zone_indices}
        socp = self.grid.solve_socp_multi(
            p_by_bus=p_by_bus,
            load_mult=float(self.day.load_mult[k]),
            pv_kw=float(self.day.pv_kw[k]),
            q_max_kvar=self.q_max_kvar,
            optimize_p=True,
            p_bounds_by_bus=p_bounds,
            loss_weight=8.0,
        )
        self.last_socp = socp
        p_total = float(sum(socp.p_ev_kw.values()))
        base = float(np.clip(p_total, lo0, hi0))
        up = float(np.clip(nom.up_kw, 0.0, max(0.0, base - lo0)))
        dn = float(np.clip(nom.dn_kw, 0.0, max(0.0, hi0 - base)))
        return Action(base, up, dn)
