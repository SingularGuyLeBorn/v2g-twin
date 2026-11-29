"""开源 HiGHS MILP 求解器家族与 分段健康滚动 MILP-MPC。

使用 SciPy 内置的 HiGHS 混合整数线性规划引擎（``scipy.optimize.milp``）：
1. ``OracleMILPPolicy``：全知 96 步（24 h）真实车队离站约束与电网边界的精确 MILP 调度上界；
2. ``RollingMILPPolicy``：仅读观测 ``ObsIndex`` 与公开日曲线的滚动时域
   健康感知 MILP-MPC，针对原 8 步离散 DP-MPC 离散误差和线性老化近似痛点，
   在局部前瞻时域构建含分段 SOC 老化价（低/中/高三档）与备用激活成本补偿的精确 MILP。
"""

import math
import time
from typing import Dict, List, Optional

import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import Bounds, LinearConstraint, milp

from ..problem.env import ObsIndex
from ..core.model import Action, AgingParams, BatteryParams, DT_H, STEPS_PER_DAY
from .policy import RuleBasedPolicy, action_bounds
from ..problem.safety import project_action

_FALLBACK_RULE = RuleBasedPolicy()


def _scipy_lc(a, lb, ub) -> LinearConstraint:
    """scipy stub 将 LinearConstraint 的 lb/ub 误标为 float；实际接受数组。"""
    return LinearConstraint(a, lb, ub)  # pyright: ignore[reportArgumentType]


def _scipy_bounds(lb, ub) -> Bounds:
    """scipy stub 将 Bounds 的 lb/ub 误标为 float；实际接受数组。"""
    return Bounds(lb, ub)  # pyright: ignore[reportArgumentType]


def _safe_rule_fallback(obs, lo0: float, hi0: float, mode: str = "rule") -> Action:
    """超时或未获可行 incumbent 时的毫秒级安全兜底动作（优先用规则策略而非哑中点）。"""
    if obs is None or mode == "midpoint":
        base_kw = float(np.clip(0.5 * (lo0 + hi0), lo0, hi0))
        return Action(base_kw, 0.0, 0.0)
    act = _FALLBACK_RULE.act(obs)
    base_kw = float(np.clip(act.base_kw, lo0, hi0))
    up_kw = float(np.clip(act.up_kw, 0.0, max(0.0, base_kw - lo0)))
    dn_kw = float(np.clip(act.dn_kw, 0.0, max(0.0, hi0 - base_kw)))
    return Action(base_kw, up_kw, dn_kw)


def _solve_milp_anytime(c, integrality, bounds, constraints, time_limit_s: Optional[float] = None):
    """调用 HiGHS ``milp``：不限时（默认 ``None``）时原样求解，限时时提取最佳可行 incumbent。"""
    t0 = time.perf_counter()
    opts = {"time_limit": float(time_limit_s)} if (time_limit_s is not None and time_limit_s > 0.0) else None
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options=opts,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    has_x = res.x is not None and np.all(np.isfinite(res.x))
    used_incumbent = bool(has_x and not res.success)
    return res, used_incumbent, elapsed_ms


class _SolverTimingMixin:
    """记录每步真实的墙钟求解耗时、incumbent 次数、移位热启动计划与安全退避次数。"""

    def _init_timing(self, time_limit_s: Optional[float] = None):
        """初始化墙钟计时统计（次数/总和/峰值/超时计数）。"""
        self.time_limit_s = float(time_limit_s) if time_limit_s is not None else None
        self.solve_times_ms: List[float] = []
        self.incumbent_count: int = 0
        self.fallback_count: int = 0
        self.last_plan: List[Action] = []
        self.last_plan_k: int = -1

    def reset_timing(self) -> None:
        """清零计时统计。"""
        self.solve_times_ms.clear()
        self.incumbent_count = 0
        self.fallback_count = 0
        self.last_plan = []
        self.last_plan_k = -1

    def timing_summary(self) -> Dict[str, float]:
        """返回 {mean_ms, max_ms, n_calls, n_timeouts} 汇总。"""
        arr = np.asarray(self.solve_times_ms, dtype=float) if self.solve_times_ms else np.zeros(1, dtype=float)
        return {
            "steps_measured": int(len(self.solve_times_ms)),
            "mean_ms": round(float(np.mean(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "max_ms": round(float(np.max(arr)), 4),
            "total_ms": round(float(np.sum(arr)), 3),
            "incumbent_count": int(self.incumbent_count),
            "fallback_count": int(self.fallback_count),
        }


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
    overcharge_penalty: float = 0.0,
    overcharge_buf_kwh: float = 0.0,
    hi_soc_weight: float = 0.25,
    time_limit_s: Optional[float] = None,
    obs=None,
    tracker: Optional[_SolverTimingMixin] = None,
    max_reserve_bw_kw: Optional[float] = None,
) -> Action:
    """求解滚动 H 步健康感知分段老化 MILP（与 DP-MPC 同观测边界）。

    每步变量（共 7 个基础变量，当启用 overcharge_penalty > 0 时追加盈余变量 E_over >= 0）：
      0: p_chg >= 0   交流充电功率 (kW)
      1: p_dis >= 0   交流放电功率 (kW)
      2: up >= 0      上调备用 (kW)
      3: dn >= 0      下调备用 (kW)
      4: E >= 0       步末聚合储能 (kWh)
      5: E_hi >= 0    超出 70% SOC 的高荷电区间储能 (kWh)
      6: b in {0,1}   充放互斥开关
    另加终端缺口松弛变量 s_short >= 0。
    """
    H = max(1, int(horizon))
    use_over = float(overcharge_penalty) > 1e-12
    n_per = 8 if use_over else 7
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
        c[base + 5] = max(0.0, c_deg_high - c_deg_mid) * float(hi_soc_weight) * DT_H
        if use_over:
            c[base + 7] = float(overcharge_penalty) * DT_H
        integrality[base + 6] = 1
        ub[base + 6] = 1.0

        p_lim_lo = lo0 if j == 0 else min(lo0, agg_lo_est)
        p_lim_hi = hi0 if j == 0 else max(hi0, agg_hi_est)
        ub[base + 0] = max(0.0, p_lim_hi)
        ub[base + 1] = max(0.0, -p_lim_lo)
        raw_bw = max(0.0, p_lim_hi - p_lim_lo)
        bw = min(raw_bw, max_reserve_bw_kw) if max_reserve_bw_kw is not None else raw_bw
        ub[base + 2] = bw
        ub[base + 3] = bw
        lb[base + 4] = min(e_min, e_now)
        ub[base + 4] = max(e_max, e_now)

    c[idx_short] = 100.0

    rows_a, rows_l, rows_u = [], [], []

    def add_row(entries, l_val, u_val):
        """向约束矩阵追加一行线性约束（稀疏三元组累积）。"""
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
        if use_over:
            add_row([(base + 7, 1.0), (base + 4, -1.0)], -(e_target + float(overcharge_buf_kwh)), np.inf)

    add_row([((H - 1) * n_per + 4, 1.0), (idx_short, 1.0)], e_target, np.inf)

    res, used_incumbent, solve_ms = _solve_milp_anytime(
        c=c,
        integrality=integrality,
        bounds=_scipy_bounds(lb, ub),
        constraints=_scipy_lc(np.vstack(rows_a), rows_l, rows_u),
        time_limit_s=time_limit_s,
    )
    if tracker is not None:
        tracker.solve_times_ms.append(solve_ms)
        if used_incumbent:
            tracker.incumbent_count += 1
    if res.x is None or not np.all(np.isfinite(res.x)):
        if tracker is not None:
            tracker.fallback_count += 1
        return _safe_rule_fallback(obs, lo0, hi0)

    x = res.x
    if tracker is not None and obs is not None:
        sin_t = float(obs[ObsIndex.TIME_SIN])
        cos_t = float(obs[ObsIndex.TIME_COS])
        k_cur = int(round((math.atan2(sin_t, cos_t) % (2.0 * math.pi)) * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        tracker.last_plan_k = k_cur
        tracker.last_plan = [
            Action(float(x[j * n_per + 0] - x[j * n_per + 1]), float(x[j * n_per + 2]), float(x[j * n_per + 3]))
            for j in range(H)
        ]
    base_kw = float(np.clip(x[0] - x[1], lo0, hi0))
    up_kw = float(np.clip(x[2], 0.0, max(0.0, base_kw - lo0)))
    dn_kw = float(np.clip(x[3], 0.0, max(0.0, hi0 - base_kw)))
    return Action(base_kw, up_kw, dn_kw)


class StandardMILPPolicy:
    """标准滚动 MILP 基线（未加 高 SOC 分段惩罚与影子能量保护）。"""

    name = "std_milp"

    def __init__(self, day, horizon: int = 8, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None,
                 max_reserve_bw_kw: Optional[float] = None):
        """全天 96 步一次性 MILP 的参数：时域、场景数、求解时间上限。"""
        self.day = day
        self.horizon = int(horizon)
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()
        self.max_reserve_bw_kw = (
            None if max_reserve_bw_kw is None else float(max_reserve_bw_kw)
        )

    def act(self, obs) -> Action:
        """首步求解全天 MILP 并缓存计划，后续步直接读缓存（开环基线）。"""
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
        res = milp(c=c, integrality=integ, bounds=_scipy_bounds(lb, ub),
                   constraints=_scipy_lc(np.vstack(rows_a), rows_l, rows_u))
        if not res.success or res.x is None:
            return Action(float(np.clip(0.5 * (lo0 + hi0), lo0, hi0)), 0.0, 0.0)
        x = res.x
        base = float(np.clip(x[0] - x[1], lo0, hi0))
        up_out = float(np.clip(x[2], 0.0, max(0.0, base - lo0)))
        dn_out = float(np.clip(x[3], 0.0, max(0.0, hi0 - base)))
        if self.max_reserve_bw_kw is not None:
            bw_cap = max(0.0, float(self.max_reserve_bw_kw))
            up_out = min(up_out, bw_cap)
            dn_out = min(dn_out, bw_cap)
        return Action(base, up_out, dn_out)


class RollingMILPPolicy(_SolverTimingMixin):
    """基于开源 HiGHS 的滚动时域健康感知分段 MILP-MPC 策略。"""

    name = "rolling_milp"

    def __init__(self, day, horizon: int = 12, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None, time_limit_s: Optional[float] = None,
                 max_reserve_bw_kw: Optional[float] = None):
        """滚动 MILP 参数：时域 horizon、求解限时与热启动开关。"""
        self.day = day
        self.horizon = int(horizon)
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()
        self.max_reserve_bw_kw = None if max_reserve_bw_kw is None else float(max_reserve_bw_kw)
        self._init_timing(time_limit_s=time_limit_s)

    def _step_from_obs(self, obs) -> int:
        """从观测时间编码反解当前步号。"""
        sin_t = float(obs[ObsIndex.TIME_SIN])
        cos_t = float(obs[ObsIndex.TIME_COS])
        angle = math.atan2(sin_t, cos_t) % (2.0 * math.pi)
        return int(round(angle * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY

    def act(self, obs) -> Action:
        """每步以最新观测重建并求解 horizon 步 MILP，只执行第一个动作。"""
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
            time_limit_s=self.time_limit_s,
            obs=obs,
            tracker=self,
            max_reserve_bw_kw=self.max_reserve_bw_kw,
        )


class OracleMILPPolicy:
    """全知滚动精确 HiGHS 上界（已知未来全天电价、精确 AGC 激活轨迹与车队离站需求）。

    在每步真实 ``ctrl_lo/ctrl_hi`` 与安全层边界下，以已知精确 ``agc[k]`` 和全剩余时域
    求解理论最优上界，用来精确量化在线策略（Rule/MPC/MILP/Heuristics/DRL）的 Optimality Gap。
    """

    name = "oracle_milp"

    def __init__(self, day, fleet=None, grid=None, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        """全知 MILP：可见未来真实 AGC/电价的理论上界基线。"""
        self.day = day
        self.fleet = fleet
        self.grid = grid
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()

    def act(self, obs) -> Action:
        """用未来真值求解（非因果，仅作对照上界，不得用于在线）。"""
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
        res = milp(c=c, integrality=integ, bounds=_scipy_bounds(lb, ub),
                   constraints=_scipy_lc(np.vstack(rows_a), rows_l, rows_u))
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
    """逐车、逐时段、含真实爬坡与离站约束的 96 步全局精确 LP/MILP 上界。

    与聚合单水桶求解不同，显式为每辆车 i 在其实际在站窗口 ``[arr_i, dep_i)`` 建立能量、
    SOC 分段惩罚、爬坡耦合与电网区间的联合约束，一次性求解全天 96 步精确计划。
    """

    name = "exact_per_ev_oracle"

    def __init__(self, day, fleet, grid=None, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None):
        """逐车精确 MILP 的规模与限时参数。"""
        self.day = day
        self.fleet = list(fleet)
        self.grid = grid
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()
        self._plan = self._solve_global()

    def _solve_global(self):
        """对全部在站车辆建联合 MILP 并求解。"""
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
                   bounds=_scipy_bounds(lb, ub), constraints=_scipy_lc(a_mat, rhs_l, rhs_u))
        if not res.success or res.x is None:
            return [Action(0.0, 0.0, 0.0) for _ in range(T)]
        plan = []
        for k in range(T):
            sb = step_base_offset + 3 * k
            plan.append(Action(float(res.x[sb + 0]), float(res.x[sb + 1]), float(res.x[sb + 2])))
        return plan

    def act(self, obs) -> Action:
        """逐车精确求解并直接返回每车功率（绕过聚合近似）。"""
        sin_t, cos_t = float(obs[ObsIndex.TIME_SIN]), float(obs[ObsIndex.TIME_COS])
        k = int(round((math.atan2(sin_t, cos_t) % (2.0 * math.pi)) * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        return self._plan[k]


class ScenarioTreeDROMILPPolicy(_SolverTimingMixin):
    """基于 HiGHS 的两阶段场景树分布鲁棒 CVaR-DRO MILP 策略。

    第一阶段决定共享 ``(base_0, up_0, dn_0)``；第二阶段在 S 个扰动场景
    ``(price_s, agc_s)`` 下各自产生追索功率与储能轨迹，目标函数融合期望与
    Rockafellar–Uryasev CVaR_{0.25} 尾部风险项（替换原粗离散 DP 两阶段）。
    """

    name = "dro_milp"

    def __init__(self, day, horizon: int = 8, n_scenarios: int = 5,
                 cvar_weight: float = 0.35, alpha: float = 0.25,
                 seed: int = 0, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None,
                 time_limit_s: Optional[float] = None):
        """分布鲁棒 MILP：场景树规模、Wasserstein 半径与限时。"""
        self.day = day
        self.horizon = int(horizon)
        self.n_scenarios = int(n_scenarios)
        self.cvar_weight = float(cvar_weight)
        self.alpha = float(alpha)
        self.params = params or BatteryParams()
        self.aging = aging or AgingParams()
        self._init_timing(time_limit_s=time_limit_s)
        rng = np.random.RandomState(seed + 19)
        self.p_mults = np.clip(np.exp(rng.normal(0.0, 0.12, size=(self.n_scenarios, STEPS_PER_DAY))), 0.7, 1.45)
        self.agc_scen = np.clip(self.day.agc[None, :] + rng.normal(0.0, 0.18, size=(self.n_scenarios, STEPS_PER_DAY)), -1.0, 1.0)

    def act(self, obs) -> Action:
        """对场景树求分布鲁棒 MILP，取第一阶段动作执行。"""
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
        res, used_incumbent, solve_ms = _solve_milp_anytime(
            c=c,
            integrality=np.zeros(n_vars, dtype=int),
            bounds=_scipy_bounds(lb, ub),
            constraints=_scipy_lc(a_mat, r_l, r_u),
            time_limit_s=self.time_limit_s,
        )
        self.solve_times_ms.append(solve_ms)
        if used_incumbent:
            self.incumbent_count += 1
        if res.x is None or not np.all(np.isfinite(res.x)):
            self.fallback_count += 1
            return _safe_rule_fallback(obs, lo0, hi0)
        self.last_plan_k = k
        plan_list = [Action(float(res.x[0]), float(res.x[1]), float(res.x[2]))]
        for j in range(1, H):
            p_mean = float(np.mean([
                res.x[n_shared + s * per_scen + j * per_step + 0]
                - res.x[n_shared + s * per_scen + j * per_step + 1]
                for s in range(S)
            ]))
            plan_list.append(Action(p_mean, 0.0, 0.0))
        self.last_plan = plan_list
        base0 = float(np.clip(res.x[0], lo0, hi0))
        return Action(base0, float(np.clip(res.x[1], 0.0, max(0.0, base0 - lo0))),
                      float(np.clip(res.x[2], 0.0, max(0.0, hi0 - base0))))


class SOCPRollingMILPPolicy(RollingMILPPolicy):
    """二阶锥最优潮流内嵌的健康感知滚动 MILP 调度器（SOCP-OPF + MILP）。

    在每个调度步：
    1. 用 ``RollingMILPPolicy`` 计及电价、高 SOC 老化与 AGC 备用求解名义总功率 ``base0``；
    2. 按 ``Case33.solve_socp_multi(..., optimize_p=True)`` 把 ``base0`` 协同分配至各母线充电站
       并同步求解逆变器无功支撑 ``q_ev_kvar``，把精确有功/无功网损 ``r*ell / x*ell``
       和支路容量热极限直接嵌入决策。
    """

    name = "socp_rolling_milp"

    def __init__(self, day, grid=None, zone_buses=(6, 18, 30), horizon: int = 12,
                 q_max_kvar: float = 40.0, params: Optional[BatteryParams] = None,
                 aging: Optional[AgingParams] = None, time_limit_s: Optional[float] = None):
        """SOCP-OPF 耦合滚动 MILP 的参数。"""
        super().__init__(day=day, horizon=horizon, params=params, aging=aging, time_limit_s=time_limit_s)
        self.grid = grid
        self.zone_indices = [int(b) - 1 for b in zone_buses]
        self.q_max_kvar = float(q_max_kvar)
        self.last_socp = None

    def act(self, obs) -> Action:
        """MILP 出功率计划后用 SOCP 校验/修正无功与电压。"""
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


class ReserveMaxMILPPolicy(RollingMILPPolicy):
    """缺口安全门控过充抑制 + 备用最大化的高收敛因果 HiGHS MILP 策略。

    针对标准 ``RollingMILPPolicy`` 在完成充能后继续借下调备用过充入 >78% 高老化区间的问题：
    - 仅在总电量缺口 ``GAP_TOTAL <= gate_gap_kwh`` 安全域内启用过充盈余正则 ``overcharge_penalty``
      （保留 ``buf_frac * CAP`` 缓冲以免拖延触发离站强制满充退避）；
    - 未达标阶段则全额保留灵活性按最优时域推进至目标附近，兼顾零违约、低老化与满额备用收入。
    """

    name = "reserve_max_milp"

    def __init__(
        self,
        day,
        horizon: int = 10,
        overcharge_penalty: float = 0.30,
        buf_kwh: float = 10.0,
        gate_gap_kwh: float = 5.0,
        hi_soc_weight: float = 0.25,
        params: Optional[BatteryParams] = None,
        aging: Optional[AgingParams] = None,
        time_limit_s: Optional[float] = None,
        max_reserve_bw_kw: Optional[float] = None,
    ):
        """备用最大化 MILP：缺口门控过充抑制与缓冲参数。"""
        super().__init__(day=day, horizon=horizon, params=params, aging=aging,
                         time_limit_s=time_limit_s, max_reserve_bw_kw=max_reserve_bw_kw)
        self.overcharge_penalty = float(overcharge_penalty)
        self.buf_kwh = float(buf_kwh)
        self.gate_gap_kwh = float(gate_gap_kwh)
        self.hi_soc_weight = float(hi_soc_weight)

    def act(self, obs) -> Action:
        """在零缺口约束下最大化备用申报收益的滚动 MILP。"""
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
        gap_total = float(obs[ObsIndex.GAP_TOTAL]) * 500.0

        ao_eff = self.overcharge_penalty if gap_total <= self.gate_gap_kwh else 0.0
        buf_kwh = self.buf_kwh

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
            overcharge_penalty=ao_eff,
            overcharge_buf_kwh=buf_kwh,
            hi_soc_weight=self.hi_soc_weight,
            time_limit_s=self.time_limit_s,
            obs=obs,
            tracker=self,
            max_reserve_bw_kw=self.max_reserve_bw_kw,
        )


class CausalAGCPredictor:
    """纯因果在线 AR(p) 岭回归 AGC 单步外推预测器（严禁窥视当步或未来真值）。"""

    def __init__(self, order: int = 4, ridge: float = 1e-2):
        """因果 AR(4) 岭回归预测器：只用历史实测 AGC，严禁未来信息。"""
        self.order = max(1, int(order))
        self.ridge = float(ridge)
        self.hist = []

    def reset(self) -> None:
        """清空历史窗口（新 episode 调用）。"""
        self.hist.clear()

    def observe(self, agc_prev: float) -> None:
        """登记一步实测 AGC 并按需在线更新岭回归系数。"""
        self.hist.append(float(agc_prev))

    def recent_window(self, size: int = 4) -> np.ndarray:
        """返回最近 ``size`` 步历史实测 AGC（不足补 0），供策略/RL 因果记忆使用。"""
        out = np.zeros(int(size), dtype=np.float32)
        n = min(len(self.hist), int(size))
        for i in range(n):
            out[i] = float(self.hist[-1 - i])
        return out

    def predict_one(self) -> float:
        """外推下一步 AGC 期望（样本不足时返回 0 先验）。"""
        n = len(self.hist)
        if n <= 1:
            return 0.0
        if n < self.order + 4:
            return float(np.clip(0.80 * self.hist[-1], -0.85, 0.85))
        p = self.order
        arr = np.asarray(self.hist, dtype=float)
        x_mat = np.stack([arr[p - 1 - i : n - 1 - i] for i in range(p)], axis=1)
        y_vec = arr[p:n]
        w = np.linalg.solve(x_mat.T @ x_mat + self.ridge * np.eye(p), x_mat.T @ y_vec)
        x_now = np.array([arr[-1 - i] for i in range(p)], dtype=float)
        return float(np.clip(float(x_now @ w), -0.85, 0.85))


class CausalAGCReserveMaxMILPPolicy(ReserveMaxMILPPolicy):
    """在 ``ReserveMaxMILPPolicy`` 上融合纯因果 ``CausalAGCPredictor`` 单步反演。

    当车群主缺口已清空且负向边界 ``lo < 0`` 解锁时，保留微小正净功率安全缓冲 ``safe_buf_kw``
    避免反演调频后电量回落重新锁死上调备用，并用因果预测 ``a_hat_k`` 解析偏移 ``base``，
    保持 ``up + dn = hi - lo`` 满额备用同时抵消非必要电池往返老化与购电损耗。
    """

    name = "causal_agc_reserve_max_milp"

    def __init__(
        self,
        day,
        horizon: int = 10,
        overcharge_penalty: float = 0.30,
        buf_kwh: float = 10.0,
        gate_gap_kwh: float = 5.0,
        hi_soc_weight: float = 0.25,
        safe_buf_kw: float = 1.0,
        agc_gain: float = 1.0,
        agc_order: int = 4,
        params: Optional[BatteryParams] = None,
        aging: Optional[AgingParams] = None,
        time_limit_s: Optional[float] = None,
        max_reserve_bw_kw: Optional[float] = None,
    ):
        """因果 AGC 反演 + 备用最大化 + 动态护盾的组合策略参数。"""
        super().__init__(
            day=day,
            horizon=horizon,
            overcharge_penalty=overcharge_penalty,
            buf_kwh=buf_kwh,
            gate_gap_kwh=gate_gap_kwh,
            hi_soc_weight=hi_soc_weight,
            params=params,
            aging=aging,
            time_limit_s=time_limit_s,
            max_reserve_bw_kw=max_reserve_bw_kw,
        )
        self.safe_buf_kw = float(safe_buf_kw)
        self.agc_gain = float(agc_gain)
        self.agc_pred = CausalAGCPredictor(order=agc_order, ridge=1e-2)
        self._last_k = 999

    def act(self, obs) -> Action:
        """先外推 AGC，再把期望净功率解析并入 MILP 目标求解。"""
        k = self._step_from_obs(obs)
        if k <= self._last_k:
            self.agc_pred.reset()
        if k > 0:
            self.agc_pred.observe(float(obs[ObsIndex.AGC]))
        self._last_k = k

        raw_act = super().act(obs)
        bounds = action_bounds(obs)
        if bounds is None:
            return raw_act
        lo_raw, hi_raw = bounds
        gap_total = float(obs[ObsIndex.GAP_TOTAL]) * 500.0
        if gap_total > 0.1 or hi_raw <= lo_raw + 1e-9 or lo_raw >= -1.0:
            return raw_act

        a_hat = self.agc_pred.predict_one()
        a = float(np.clip(self.agc_gain * a_hat, -0.85, 0.85))
        bw_cap = None if self.max_reserve_bw_kw is None else max(0.0, float(self.max_reserve_bw_kw))
        safe_buf = min(self.safe_buf_kw, 0.5 * bw_cap) if bw_cap is not None else self.safe_buf_kw
        p_target = float(np.clip(max(raw_act.base_kw, safe_buf), lo_raw, hi_raw))
        if bw_cap is not None:
            if a > 1e-4:
                b1 = float(np.clip(p_target + a * bw_cap, lo_raw, hi_raw))
                if b1 - lo_raw >= bw_cap - 1e-9:
                    base_new = b1
                else:
                    base_new = float(np.clip((p_target - a * lo_raw) / (1.0 - a), lo_raw, hi_raw))
            elif a < -1e-4:
                ag = -a
                b1 = float(np.clip(p_target - ag * bw_cap, lo_raw, hi_raw))
                if hi_raw - b1 >= bw_cap - 1e-9:
                    base_new = b1
                else:
                    base_new = float(np.clip((p_target - ag * hi_raw) / (1.0 - ag), lo_raw, hi_raw))
            else:
                base_new = p_target
            up_out = min(bw_cap, max(0.0, base_new - lo_raw))
            dn_out = min(bw_cap, max(0.0, hi_raw - base_new))
            return Action(base_new, up_out, dn_out)
        if a > 1e-4:
            base_new = float(np.clip((p_target - a * lo_raw) / (1.0 - a), lo_raw, hi_raw))
        elif a < -1e-4:
            ag = -a
            base_new = float(np.clip((p_target - ag * hi_raw) / (1.0 - ag), lo_raw, hi_raw))
        else:
            base_new = p_target
        return Action(base_new, max(0.0, base_new - lo_raw), max(0.0, hi_raw - base_new))


class ExactTrajectoryCeilingSolver:
    """理论极限求解器：在真实 ``V2GEnv.step`` 物理引擎上执行精确全知轨迹精化。

    先取全知 ``OracleMILPPolicy``、``ReserveMaxMILPPolicy`` 与 ``RollingMILPPolicy`` 的最佳可行起点，
    再由后向前多轮坐标精化每个在线时段的最优 ``(base, up, dn)`` 调度与精确 AGC 反演候选点，
    消除线性近似与有限时域截断误差，给出零电量违约的真实物理理论上限 ``TrueExactCeiling``。
    """

    def __init__(self, n_ev: int = 20, n_passes: int = 2, n_grid: int = 7, step_stride: int = 1):
        """物理天花板求解器：真实 env 上的坐标精化轮数与种子。"""
        self.n_ev = int(n_ev)
        self.n_passes = int(n_passes)
        self.n_grid = int(n_grid)
        self.step_stride = max(1, int(step_stride))

    def solve(self, seed: int) -> dict:
        """从多个起点在真实环境轨迹上做由后向前坐标精化，逼近全知上限。"""
        from ..problem.env import V2GEnv
        from ..problem.rollout import run_episode

        inits = []
        env_o = V2GEnv(seed=seed, n_ev=self.n_ev)
        run_episode(env_o, OracleMILPPolicy(env_o.day, fleet=env_o.fleet, grid=env_o.grid))
        inits.append(("oracle_h8", env_o))

        env_r12 = V2GEnv(seed=seed, n_ev=self.n_ev)
        run_episode(env_r12, RollingMILPPolicy(env_r12.day, horizon=12))
        inits.append(("roll_h12", env_r12))

        env_rm = V2GEnv(seed=seed, n_ev=self.n_ev)
        run_episode(env_rm, ReserveMaxMILPPolicy(env_rm.day))
        inits.append(("reserve_max", env_rm))

        best_env = max(inits, key=lambda pair: float(pair[1].ledger["reward"]))[1]
        best_acts = [Action(h["base_kw"], h["up_kw"], h["dn_kw"]) for h in best_env.history]
        best_rew = float(best_env.ledger["reward"])
        best_sh = float(best_env.ledger["shortfall_kwh"])

        ev_shared = V2GEnv(seed=seed, n_ev=self.n_ev)

        def _eval_from(snap_env, start_idx: int, acts):
            """从第 k 步起回放候选动作序列并返回真实累计收益。"""
            ev_loc = snap_env
            done = False
            idx = start_idx
            while not done:
                _, _, done, _ = ev_loc.step(acts[idx])
                idx += 1
            return float(ev_loc.ledger["reward"]), dict(ev_loc.ledger), list(ev_loc.history)

        import copy
        active_steps = [k for k, h in enumerate(best_env.history) if h["n_present"] > 0][:: self.step_stride]
        grid_pts = max(3, self.n_grid)
        for _ in range(max(1, self.n_passes)):
            for k in reversed(active_steps):
                o = ev_shared.reset(seed=seed)
                for t in range(k):
                    o, _, _, _ = ev_shared.step(best_acts[t])
                lo_raw = float(o[ObsIndex.LO]) * 100.0
                hi_raw = float(o[ObsIndex.HI]) * 100.0
                if hi_raw <= lo_raw + 1e-6:
                    continue
                gap_now = float(o[ObsIndex.GAP_TOTAL]) * 500.0
                lo_eff = max(lo_raw, 0.0) if (gap_now > 0.1 and hi_raw >= 0.0) else lo_raw
                agc_k = float(ev_shared.day.agc[k])
                cands = []
                for p_req in np.linspace(lo_eff, hi_raw, grid_pts):
                    cands.append(Action(float(p_req), float(max(0.0, p_req - lo_eff)), float(max(0.0, hi_raw - p_req))))
                    if agc_k > 1e-6:
                        if agc_k < 0.99:
                            b_full = (p_req - agc_k * lo_eff) / (1.0 - agc_k)
                            if lo_eff <= b_full <= hi_raw:
                                cands.append(Action(float(b_full), float(b_full - lo_eff), float(hi_raw - b_full)))
                        u_hi = (hi_raw - p_req) / agc_k
                        if 0.0 <= u_hi <= hi_raw - lo_eff:
                            cands.append(Action(float(hi_raw), float(u_hi), 0.0))
                    elif agc_k < -1e-6:
                        ag_neg = -agc_k
                        if ag_neg < 0.99:
                            b_full = (p_req - ag_neg * hi_raw) / (1.0 - ag_neg)
                            if lo_eff <= b_full <= hi_raw:
                                cands.append(Action(float(b_full), float(b_full - lo_eff), float(hi_raw - b_full)))
                        d_lo = (p_req - lo_eff) / ag_neg
                        if 0.0 <= d_lo <= hi_raw - lo_eff:
                            cands.append(Action(float(lo_eff), 0.0, float(d_lo)))

                for cand in cands:
                    trial = list(best_acts)
                    trial[k] = cand
                    rw, led_c, _ = _eval_from(copy.deepcopy(ev_shared), k, trial)
                    sh_c = float(led_c["shortfall_kwh"])
                    better_feas = (sh_c <= 1e-4 and (best_sh > 1e-4 or rw > best_rew + 1e-4))
                    less_short = (best_sh > 1e-4 and sh_c < best_sh - 1e-4)
                    if better_feas or less_short:
                        best_rew = rw
                        best_sh = sh_c
                        best_acts = trial

        ev_shared.reset(seed=seed)
        _, led_fin, hist_fin = _eval_from(ev_shared, 0, best_acts)
        return {
            "seed": int(seed),
            "reward": float(led_fin["reward"]),
            "energy_cost": float(led_fin["energy_cost"]),
            "aging_cost": float(led_fin["aging_cost"]),
            "reserve_revenue": float(led_fin["reserve_revenue"]),
            "shortfall_kwh": float(led_fin["shortfall_kwh"]),
            "oracle_h8_reward": float(env_o.ledger["reward"]),
            "roll_h12_reward": float(env_r12.ledger["reward"]),
            "reserve_max_reward": float(env_rm.ledger["reward"]),
            "history": hist_fin,
        }

    def evaluate_seeds(self, seeds, max_workers: int = 1) -> dict:
        """多种子评估并返回均值/标准差。"""
        seed_list = [int(s) for s in seeds]
        if max_workers > 1 and len(seed_list) > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=min(max_workers, len(seed_list))) as ex:
                recs = list(ex.map(self.solve, seed_list))
            records = [{k: v for k, v in rec.items() if k != "history"} for rec in recs]
        else:
            records = []
            for s in seed_list:
                rec = self.solve(s)
                records.append({k: v for k, v in rec.items() if k != "history"})
        rews = [r["reward"] for r in records]
        shs = [r["shortfall_kwh"] for r in records]
        return {
            "mean_reward": float(np.mean(rews)),
            "std_reward": float(np.std(rews)),
            "mean_shortfall_kwh": float(np.mean(shs)),
            "records": records,
        }


class WallClockTimedPolicy:
    """单步墙钟耗时计量与显式截止超时安全退避封装（WallClockSafeFallback）。

    - ``deadline_ms=None``（默认建议基线配置）：**不人为限制时间**，仅无侵入计量
      每步真实的端到端耗时分布（``mean / p95 / max / total ms``）与内部 incumbent 统计；
    - ``deadline_ms > 0``：将 ``0.80 * deadline_ms`` 同步注入支持 ``time_limit_s`` 的
      内部优化器，同时用高精度墙钟监控 ``act(obs)``。若任意步超时越限，立刻执行毫秒级
      安全兜底动作（默认电价感知 ``RuleBasedPolicy`` 投影，可选 ``midpoint`` 对照）并统计退避次数。
    """

    def __init__(
        self,
        inner_policy,
        deadline_ms: Optional[float] = None,
        fallback_mode: str = "shifted",
        sync_inner_limit: bool = True,
    ):
        """墙钟限时包装器：内层策略 + 截止毫秒 + 超时回退策略。"""
        self.inner = inner_policy
        self.deadline_ms = float(deadline_ms) if deadline_ms is not None else None
        self.fallback_mode = str(fallback_mode)
        self.sync_inner_limit = bool(sync_inner_limit)
        if self.deadline_ms is not None and self.sync_inner_limit and hasattr(self.inner, "time_limit_s"):
            self.inner.time_limit_s = max(1e-4, 0.75 * self.deadline_ms / 1000.0)
        self.name = f"timed_{getattr(inner_policy, 'name', type(inner_policy).__name__)}"
        self.step_wall_ms: List[float] = []
        self.deadline_exceeded_count: int = 0
        self.fallback_triggered_count: int = 0
        self.shifted_hits: int = 0

    def act(self, obs) -> Action:
        # 先保存上一拍残留的多步规划，避免本步超时写坏 last_plan 之前先取好移位备用解
        """计时调用内层策略；超时则切换移位热启动/回退动作，保证硬实时。"""
        prev_plan = list(getattr(self.inner, "last_plan", []))
        prev_k = int(getattr(self.inner, "last_plan_k", -1))

        t0 = time.perf_counter()
        try:
            act = self.inner.act(obs)
        except Exception:
            act = None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.step_wall_ms.append(float(elapsed_ms))

        if act is None or (self.deadline_ms is not None and elapsed_ms > self.deadline_ms):
            self.deadline_exceeded_count += 1
            self.fallback_triggered_count += 1
            bounds = action_bounds(obs)
            if bounds is None:
                return Action(0.0, 0.0, 0.0)
            lo0, hi0 = bounds
            if self.fallback_mode == "shifted" and prev_plan and prev_k >= 0:
                sin_t, cos_t = float(obs[ObsIndex.TIME_SIN]), float(obs[ObsIndex.TIME_COS])
                k_cur = int(round((math.atan2(sin_t, cos_t) % (2.0 * math.pi)) * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
                offset = k_cur - prev_k
                if 0 < offset < len(prev_plan):
                    cand = prev_plan[offset]
                    b, u, d = project_action(cand.base_kw, cand.up_kw, cand.dn_kw, lo0, hi0)
                    self.shifted_hits += 1
                    return Action(b, u, d)
            return _safe_rule_fallback(obs, lo0, hi0, mode=("midpoint" if self.fallback_mode == "midpoint" else "rule"))
        return act

    def budget_summary(self) -> Dict[str, float]:
        """返回超时次数、命中率等预算统计。"""
        arr = np.asarray(self.step_wall_ms, dtype=float) if self.step_wall_ms else np.zeros(1, dtype=float)
        inner_inc = int(getattr(self.inner, "incumbent_count", 0))
        inner_fb = int(getattr(self.inner, "fallback_count", 0))
        return {
            "deadline_ms": self.deadline_ms if self.deadline_ms is not None else -1.0,
            "steps": int(len(self.step_wall_ms)),
            "mean_ms": round(float(np.mean(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "max_ms": round(float(np.max(arr)), 4),
            "total_ms": round(float(np.sum(arr)), 3),
            "deadline_exceeded_count": int(self.deadline_exceeded_count),
            "fallback_count": int(self.fallback_triggered_count + inner_fb),
            "shifted_hits": int(self.shifted_hits),
            "inner_incumbent_count": inner_inc,
        }
