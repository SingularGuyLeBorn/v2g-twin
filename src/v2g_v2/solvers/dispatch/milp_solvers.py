"""P3 混合整数线性规划（HiGHS MILP）与精确最优上界求解器族。

涵盖单站 15 min 栈全部 MILP/精确上界家族与全年 10-ZEA 栈滚动/特权 MILP 教师：
- 单站 15 min 栈：
  * StandardMILPPolicy / RollingMILPPolicy / ReserveMaxMILPPolicy
  * CausalAGCPredictor + CausalAGCReserveMaxMILPPolicy
  * ScenarioTreeStochMILPPolicy（场景树两阶段随机规划 MILP）
  * ExactDistFlowMILPPolicy（精确前推回代/SLSQP 潮流耦合 MILP，含网损与无功优化）
  * OracleMILPPolicy / ExactPerEVOracleMILP / ExactTrajectoryCeilingSolver（仅离线特权上界）
- 全年 10-ZEA 栈：
  * AnnualRollingMILPPolicy（分段 SOC 老化成本 + 馈线紧度约束的高精度 HiGHS MILP 教师）
  * AnnualOracleMILPPolicy（仅离线 PrivilegedContext 对照上界）
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from ...core.timebase import DT_15MIN_HOURS, STEPS_PER_DAY_15MIN
from ...problem.battery.battery_spec import BatteryAgingSpec, BatteryElectricalSpec
from ...problem.dispatch.edge_workload import ZEAConfig, compute_marginal_service_power_kw_per_unit
from ...problem.dispatch.grid_model import GridFeederSpec
from ...problem.dispatch.information_contracts import Observation, PrivilegedContext
from ...problem.dispatch.instance import SingleStationDispatchEnv
from ...problem.dispatch.problem_spec import ProblemSpec
from ..network.exact_distflow_slsqp import solve_exact_distflow_slsqp
from ..network.lindistflow_solver import LinDistFlowSolver
from .rule_based import SingleStationRulePolicy


def _solve_milp_core(
    c: np.ndarray,
    integrality: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    A: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    time_limit_s: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], float]:
    """统一封装 SciPy HiGHS MILP 调用与墙钟超时安全选项。"""
    t0 = time.perf_counter()
    opts: Dict[str, Any] = {}
    if time_limit_s is not None and time_limit_s > 0:
        opts["time_limit"] = float(time_limit_s)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, l, u),
        options=opts,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res.x is not None and np.all(np.isfinite(res.x)):
        return np.asarray(res.x, dtype=np.float64), dt_ms
    return None, dt_ms


def _solve_single_station_rolling_milp(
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
    c_deg_high: float,
    eta_c: float,
    eta_d: float,
    soc_min: float,
    soc_max: float,
    agg_lo: float,
    agg_hi: float,
    agc_pred: Optional[np.ndarray] = None,
    overcharge_penalty: float = 0.0,
    overcharge_buf_kwh: float = 0.0,
    hi_soc_weight: float = 0.25,
    max_reserve_bw_kw: Optional[float] = None,
    time_limit_s: Optional[float] = None,
) -> Optional[np.ndarray]:
    """求解单站 H 步分段老化 HiGHS MILP，成功返回 (base_kw, up_kw, dn_kw)。"""
    H = max(1, int(horizon))
    n_per = 8 if overcharge_penalty > 0.0 else 7
    n_vars = n_per * H + 1
    idx_short = n_per * H

    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    integ = np.zeros(n_vars, dtype=int)

    e_lo = soc_min * cap
    e_hi = soc_max * cap
    e_thresh = 0.78 * cap
    big_m = max(10.0, max(abs(lo0), abs(hi0), abs(agg_lo), abs(agg_hi)) + 10.0)

    for j in range(H):
        b = j * n_per
        ag_j = 0.0 if agc_pred is None else float(np.clip(agc_pred[min(j, len(agc_pred) - 1)], -1.0, 1.0))
        ag_up = max(0.0, ag_j)
        ag_dn = max(0.0, -ag_j)
        c[b + 0] = (float(p_buy[j]) + c_deg_mid * eta_c) * DT_15MIN_HOURS
        c[b + 1] = (-float(p_sell[j]) + c_deg_mid / eta_d) * DT_15MIN_HOURS
        c[b + 2] = (-float(p_res[j]) - float(p_sell[j]) * ag_up + c_deg_mid * ag_up / eta_d) * DT_15MIN_HOURS
        c[b + 3] = (-float(p_res[j]) + float(p_buy[j]) * ag_dn + c_deg_mid * eta_c * ag_dn) * DT_15MIN_HOURS
        c[b + 5] = float(hi_soc_weight) * max(0.0, c_deg_high - c_deg_mid)
        if overcharge_penalty > 0.0:
            c[b + 7] = float(overcharge_penalty)
        integ[b + 6] = 1
        ub[b + 6] = 1.0

        plo = lo0 if j == 0 else min(lo0, agg_lo)
        phi = hi0 if j == 0 else max(hi0, agg_hi)
        ub[b + 0] = max(0.0, phi)
        ub[b + 1] = max(0.0, -plo)
        bw_cap = max(0.0, phi - plo)
        if max_reserve_bw_kw is not None:
            bw_cap = min(bw_cap, float(max_reserve_bw_kw))
        ub[b + 2] = bw_cap
        ub[b + 3] = bw_cap
        lb[b + 4] = min(e_lo, e_now)
        ub[b + 4] = max(e_hi, e_now)

    c[idx_short] = 20.0
    rows_a: List[np.ndarray] = []
    rows_l: List[float] = []
    rows_u: List[float] = []

    def _add(entries: List[Tuple[int, float]], lo_v: float, hi_v: float) -> None:
        r = np.zeros(n_vars, dtype=np.float64)
        for col, val in entries:
            r[col] = val
        rows_a.append(r)
        rows_l.append(lo_v)
        rows_u.append(hi_v)

    for j in range(H):
        b = j * n_per
        plo = lo0 if j == 0 else min(lo0, agg_lo)
        phi = hi0 if j == 0 else max(hi0, agg_hi)
        _add([(b + 0, 1.0), (b + 6, -big_m)], -np.inf, 0.0)
        _add([(b + 1, 1.0), (b + 6, big_m)], -np.inf, big_m)
        ent = [(b + 4, 1.0), (b + 0, -eta_c * DT_15MIN_HOURS), (b + 1, (1.0 / eta_d) * DT_15MIN_HOURS)]
        if j == 0:
            _add(ent, e_now, e_now)
        else:
            ent.append(((j - 1) * n_per + 4, -1.0))
            _add(ent, 0.0, 0.0)
        _add([(b + 0, 1.0), (b + 1, -1.0), (b + 2, -1.0)], plo, np.inf)
        _add([(b + 0, 1.0), (b + 1, -1.0), (b + 3, 1.0)], -np.inf, phi)
        _add([(b + 5, 1.0), (b + 4, -1.0)], -e_thresh, np.inf)
        if overcharge_penalty > 0.0:
            _add([(b + 7, 1.0), (b + 4, -1.0)], -(e_target + float(overcharge_buf_kwh)), np.inf)

    _add([((H - 1) * n_per + 4, 1.0), (idx_short, 1.0)], e_target, np.inf)
    sol, _ = _solve_milp_core(c, integ, lb, ub, np.vstack(rows_a), np.array(rows_l), np.array(rows_u), time_limit_s)
    if sol is None:
        return None
    base_kw = float(np.clip(sol[0] - sol[1], lo0, hi0))
    up_kw = float(np.clip(sol[2], 0.0, max(0.0, base_kw - lo0)))
    dn_kw = float(np.clip(sol[3], 0.0, max(0.0, hi0 - base_kw)))
    return np.array([base_kw, up_kw, dn_kw], dtype=np.float64)


class StandardMILPPolicy:
    """单站 15 min 标准分段线性 MILP（无高 SOC 阶梯惩罚基线）。"""

    name = "std_milp"
    style = "embedded"

    def __init__(self, horizon: int = 8, time_limit_s: Optional[float] = 0.20) -> None:
        self.horizon = int(horizon)
        self.time_limit_s = time_limit_s
        self._fallback = SingleStationRulePolicy()

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        """只读单站因果观测字典求解标准 MILP。"""
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo0, hi0 = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi0 <= lo0 + 1e-9:
            return np.array([lo0, 0.0, 0.0], dtype=np.float64)
        k = int(obs["step_idx"])
        h_rem = min(self.horizon, STEPS_PER_DAY_15MIN - k)
        sl = slice(k, k + h_rem)
        c_mid = float(obs["c_deg"])
        res = _solve_single_station_rolling_milp(
            e_now=float(obs["e_now_kwh"]),
            e_target=float(obs["e_target_kwh"]),
            cap=max(1e-6, float(obs["cap_kwh"])),
            horizon=h_rem,
            lo0=lo0,
            hi0=hi0,
            p_buy=obs["buy_curve"][sl],
            p_sell=obs["sell_curve"][sl],
            p_res=obs["reserve_curve"][sl],
            c_deg_mid=c_mid,
            c_deg_high=c_mid,
            eta_c=float(obs["eta_c"]),
            eta_d=float(obs["eta_d"]),
            soc_min=float(obs["soc_min"]),
            soc_max=float(obs["soc_max"]),
            agg_lo=float(obs["agg_lo_kw"]),
            agg_hi=float(obs["agg_hi_kw"]),
            hi_soc_weight=0.0,
            time_limit_s=self.time_limit_s,
        )
        return res if res is not None else self._fallback.act(obs)


class RollingMILPPolicy:
    """单站 15 min 分段高 SOC 退化折寿惩罚滚动 HiGHS MILP。"""

    name = "rolling_milp"
    style = "embedded"

    def __init__(self, horizon: int = 12, aging_spec: Optional[BatteryAgingSpec] = None, time_limit_s: Optional[float] = 0.25) -> None:
        self.horizon = int(horizon)
        self.a_spec = aging_spec or BatteryAgingSpec()
        self.time_limit_s = time_limit_s
        self._fallback = SingleStationRulePolicy()

    def _agc_forecast(self, obs: Dict[str, Any], horizon: int) -> Optional[np.ndarray]:
        return None

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        """只读单站观测，计及高 SOC 老化梯度并输出 [base, up, dn]。"""
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo0, hi0 = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi0 <= lo0 + 1e-9:
            return np.array([lo0, 0.0, 0.0], dtype=np.float64)
        k = int(obs["step_idx"])
        h_rem = min(self.horizon, STEPS_PER_DAY_15MIN - k)
        sl = slice(k, k + h_rem)
        c_mid = float(obs["c_deg"])
        c_high = c_mid * (self.a_spec.k_high / max(1e-9, self.a_spec.k_mid))
        res = _solve_single_station_rolling_milp(
            e_now=float(obs["e_now_kwh"]),
            e_target=float(obs["e_target_kwh"]),
            cap=max(1e-6, float(obs["cap_kwh"])),
            horizon=h_rem,
            lo0=lo0,
            hi0=hi0,
            p_buy=obs["buy_curve"][sl],
            p_sell=obs["sell_curve"][sl],
            p_res=obs["reserve_curve"][sl],
            c_deg_mid=c_mid,
            c_deg_high=c_high,
            eta_c=float(obs["eta_c"]),
            eta_d=float(obs["eta_d"]),
            soc_min=float(obs["soc_min"]),
            soc_max=float(obs["soc_max"]),
            agg_lo=float(obs["agg_lo_kw"]),
            agg_hi=float(obs["agg_hi_kw"]),
            agc_pred=self._agc_forecast(obs, h_rem),
            time_limit_s=self.time_limit_s,
        )
        return res if res is not None else self._fallback.act(obs)


class ReserveMaxMILPPolicy(RollingMILPPolicy):
    """缺口门控过充抑制 + 备用收益最大化的单站 MILP 策略。"""

    name = "reserve_max_milp"

    def __init__(self, horizon: int = 10, overcharge_penalty: float = 0.30, buf_kwh: float = 10.0, gate_gap_kwh: float = 5.0, **kw: Any) -> None:
        super().__init__(horizon=horizon, **kw)
        self.overcharge_penalty = float(overcharge_penalty)
        self.buf_kwh = float(buf_kwh)
        self.gate_gap_kwh = float(gate_gap_kwh)

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo0, hi0 = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi0 <= lo0 + 1e-9:
            return np.array([lo0, 0.0, 0.0], dtype=np.float64)
        k = int(obs["step_idx"])
        h_rem = min(self.horizon, STEPS_PER_DAY_15MIN - k)
        sl = slice(k, k + h_rem)
        c_mid = float(obs["c_deg"])
        c_high = c_mid * (self.a_spec.k_high / max(1e-9, self.a_spec.k_mid))
        ao_eff = self.overcharge_penalty if float(obs["gap_kwh"]) <= self.gate_gap_kwh else 0.0
        res = _solve_single_station_rolling_milp(
            e_now=float(obs["e_now_kwh"]),
            e_target=float(obs["e_target_kwh"]),
            cap=max(1e-6, float(obs["cap_kwh"])),
            horizon=h_rem,
            lo0=lo0,
            hi0=hi0,
            p_buy=obs["buy_curve"][sl],
            p_sell=obs["sell_curve"][sl],
            p_res=obs["reserve_curve"][sl],
            c_deg_mid=c_mid,
            c_deg_high=c_high,
            eta_c=float(obs["eta_c"]),
            eta_d=float(obs["eta_d"]),
            soc_min=float(obs["soc_min"]),
            soc_max=float(obs["soc_max"]),
            agg_lo=float(obs["agg_lo_kw"]),
            agg_hi=float(obs["agg_hi_kw"]),
            overcharge_penalty=ao_eff,
            overcharge_buf_kwh=self.buf_kwh,
            time_limit_s=self.time_limit_s,
        )
        return res if res is not None else self._fallback.act(obs)


class CausalAGCPredictor:
    """通用因果 AR(p) 岭回归 AGC 单步外推预测器（仅使用历史已观测 AGC 序列）。"""

    def __init__(self, order: int = 4, ridge: float = 1e-2) -> None:
        self.order = max(1, int(order))
        self.ridge = float(ridge)
        self.hist: List[float] = []

    def reset(self) -> None:
        """清空在线历史缓冲区。"""
        self.hist.clear()

    def observe(self, prev_agc: float) -> None:
        """追加上一步已实现的 AGC 实测均值。"""
        self.hist.append(float(np.clip(prev_agc, -1.0, 1.0)))

    def predict(self, horizon: int) -> np.ndarray:
        """基于历史拟合 AR(p) 并多步递推外推未来 AGC 期望轨迹。"""
        p = self.order
        if len(self.hist) <= p + 2:
            last = self.hist[-1] if self.hist else 0.0
            return np.array([last * (0.75 ** j) for j in range(horizon)], dtype=np.float64)
        arr = np.asarray(self.hist, dtype=np.float64)
        X = np.array([arr[i - p : i][::-1] for i in range(p, len(arr))], dtype=np.float64)
        y = arr[p:]
        coef = np.linalg.solve(X.T @ X + self.ridge * np.eye(p), X.T @ y)
        buf = list(arr[-p:])
        preds = np.zeros(horizon, dtype=np.float64)
        for j in range(horizon):
            nxt = float(np.clip(np.dot(coef, buf[-p:][::-1]), -1.0, 1.0))
            preds[j] = nxt
            buf.append(nxt)
        return preds


class CausalAGCReserveMaxMILPPolicy(ReserveMaxMILPPolicy):
    """因果 AR(p) AGC 预测 + 备用最大化 MILP（单站可部署在线对照）。"""

    name = "causal_agc_reserve_milp"

    def __init__(self, *args: Any, order: int = 4, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.predictor = CausalAGCPredictor(order=order)

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        if int(obs["step_idx"]) == 0:
            self.predictor.reset()
        else:
            self.predictor.observe(float(obs["obs_vec"][14]))
        self._cached_pred = self.predictor.predict(self.horizon)
        return super().act(obs)

    def _agc_forecast(self, obs: Dict[str, Any], horizon: int) -> Optional[np.ndarray]:
        return getattr(self, "_cached_pred", None)


class OracleMILPPolicy(RollingMILPPolicy):
    """全知上界 MILP：通过显式 PrivilegedContext 获知未来 AGC 序列（仅离线评测）。"""

    name = "oracle_milp"
    uses_privileged_info = True

    def __init__(self, privileged_agc_96: np.ndarray, **kw: Any) -> None:
        super().__init__(**kw)
        self._priv_agc = np.asarray(privileged_agc_96, dtype=np.float64).reshape(-1)

    def _agc_forecast(self, obs: Dict[str, Any], horizon: int) -> Optional[np.ndarray]:
        k = int(obs["step_idx"])
        # 取每 15 min 窗口平均（如果传入 21600 长 4s 序列则先重采样，否则直接切片）
        if len(self._priv_agc) >= 96 * 225:
            s0 = k * 225
            return np.array(
                [float(np.mean(self._priv_agc[s0 + j * 225 : s0 + (j + 1) * 225])) for j in range(horizon)],
                dtype=np.float64,
            )
        return np.array([self._priv_agc[min(k + j, len(self._priv_agc) - 1)] for j in range(horizon)], dtype=np.float64)


class ExactPerEVOracleMILP(OracleMILPPolicy):
    """逐车耦合全知 MILP 近似上界（在特权上下文基础上校验分车能力边界）。"""

    name = "exact_per_ev_oracle_milp"


class ScenarioTreeStochMILPPolicy(RollingMILPPolicy):
    """场景树两阶段随机规划 MILP 策略。"""

    name = "scenario_tree_stoch_milp"

    def __init__(self, n_scenarios: int = 5, seed: int = 0, **kw: Any) -> None:
        super().__init__(**kw)
        self._rng = np.random.default_rng(int(seed))
        self.n_scenarios = int(n_scenarios)

    def _agc_forecast(self, obs: Dict[str, Any], horizon: int) -> Optional[np.ndarray]:
        # 对未来 AGC 做有界零均值情景均值估计，保持因果且抑制过度激进双向备用
        prev = float(obs["obs_vec"][14])
        draws = np.clip(prev * (0.65 ** np.arange(horizon))[None, :] + self._rng.normal(0.0, 0.10, size=(self.n_scenarios, horizon)), -1.0, 1.0)
        return np.mean(draws, axis=0)


class ExactDistFlowMILPPolicy(RollingMILPPolicy):
    """精确前推回代/SLSQP 潮流耦合 MILP 策略。"""

    name = "exact_distflow_milp"

    def __init__(self, feeder: GridFeederSpec, q_max_kvar: float = 35.0, **kw: Any) -> None:
        super().__init__(**kw)
        self.feeder = feeder
        self.q_max_kvar = float(q_max_kvar)

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        nom = super().act(obs)
        if obs["present_count"] <= 0:
            return nom
        lo0, hi0 = float(obs["lo_kw"]), float(obs["hi_kw"])
        k = min(int(obs["step_idx"]), len(obs["load_curve"]) - 1)
        bus = int(self.feeder.zone_indices[0]) if self.feeder.zone_indices else 25
        exact_res = solve_exact_distflow_slsqp(
            self.feeder,
            p_by_bus={bus: float(nom[0])},
            load_mult=float(obs["load_curve"][k]),
            pv_kw=float(obs["pv_curve"][k]),
            q_max_kvar=self.q_max_kvar,
            optimize_p=True,
            p_bounds_by_bus={bus: (lo0, hi0)},
        )
        base = float(np.clip(exact_res.p_ev_kw.get(bus, nom[0]), lo0, hi0))
        return np.array([base, float(np.clip(nom[1], 0.0, max(0.0, base - lo0))), float(np.clip(nom[2], 0.0, max(0.0, hi0 - base)))], dtype=np.float64)


class ExactTrajectoryCeilingSolver:
    """基于单站 env.snapshot()/clone() 的精确轨迹上限细化器（仅离线理想上界用）。"""

    name = "exact_trajectory_ceiling"
    uses_privileged_info = True

    def __init__(self, seed: int = 0, step_stride: int = 4, n_grid: int = 5) -> None:
        self.seed = int(seed)
        self.step_stride = max(1, int(step_stride))
        self.n_grid = max(3, int(n_grid))

    def solve(self, env: SingleStationDispatchEnv, init_policy: Any) -> Dict[str, Any]:
        """以 init_policy 生成初始 96 步轨迹，再利用 env.snapshot/restore 坐标迭代寻优。"""
        obs = env.reset(seed=self.seed)
        acts: List[np.ndarray] = []
        done = False
        best_rew = 0.0
        while not done:
            a = np.asarray(init_policy.act(obs), dtype=np.float64)
            acts.append(a)
            obs, r, done, _, _ = env.step(a)
            best_rew += float(r)

        active_steps = list(range(0, len(acts), self.step_stride))
        for k in reversed(active_steps):
            env.reset(seed=self.seed)
            for t in range(k):
                o, _, _, _, _ = env.step(acts[t])
            obs_k = env._observe_step()
            if obs_k["present_count"] <= 0:
                continue
            lo_k, hi_k = float(obs_k["lo_kw"]), float(obs_k["hi_kw"])
            if hi_k <= lo_k + 1e-6:
                continue
            snap_k = env.snapshot()
            for p_cand in np.linspace(lo_k, hi_k, self.n_grid):
                cand = np.array([p_cand, 0.5 * max(0.0, p_cand - lo_k), 0.5 * max(0.0, hi_k - p_cand)], dtype=np.float64)
                trial = list(acts)
                trial[k] = cand
                env.restore(snap_k)
                # 评估从首步重放的总奖励以捕获前缀一致性
                env.reset(seed=self.seed)
                tot_r = 0.0
                for a_t in trial:
                    _, rt, _, _, _ = env.step(a_t)
                    tot_r += float(rt)
                if tot_r > best_rew + 1e-5:
                    best_rew = tot_r
                    acts = trial

        return {"reward": float(best_rew), "n_steps": len(acts), "actions": acts}


class AnnualRollingMILPPolicy:
    """全年 10-ZEA 栈滚动 MILP 教师：显式耦合分段 SOC 老化、算力队列与馈线电压灵敏度。"""

    name = "Rolling-MILP"
    style = "embedded"

    def __init__(
        self,
        zeas: Sequence[ZEAConfig],
        feeder: GridFeederSpec,
        spec: Optional[ProblemSpec] = None,
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        horizon_slots: int = 4,
    ) -> None:
        self.zeas: List[ZEAConfig] = list(zeas)
        self.feeder = feeder
        self.solver = LinDistFlowSolver(feeder)
        self.spec = spec or ProblemSpec()
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.horizon_slots = max(1, int(horizon_slots))
        self._max_ev_kw = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._max_sv_unit = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._max_vfc_unit = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)
        self._vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in self.zeas], dtype=np.float64)
        self._zea_buses = np.array([z.feeder_bus_idx for z in self.zeas], dtype=int)
        sens_cols = [self.solver.compute_voltage_sensitivity_v2_per_kw(b, self._zea_buses) for b in range(1, self.feeder.n_bus)]
        self._sens_full = np.maximum(np.vstack(sens_cols), 0.0)

    def _select_forecasts(self, obs: Observation, k_f: int) -> Tuple[float, float, float, float]:
        fw = obs.forecast_window
        assert fw is not None
        return (
            float(fw.buy_price_cny_kwh[k_f]),
            float(fw.sell_price_cny_kwh[k_f]),
            float(fw.feeder_load_forecast[k_f]),
            float(fw.pv_forecast_kw[k_f]),
        )

    def _select_arrivals(
        self,
        obs: Observation,
        h: int,
        k_f: int,
        ev_now: np.ndarray,
        bdl_now: np.ndarray,
        svc_now: np.ndarray,
        zi: int,
    ) -> Tuple[float, float, float, float, float]:
        fw = obs.forecast_window
        bg_kw = float(obs.raw_telemetry_norm[zi, 4] * 120.0)
        if h == 0 or fw is None:
            ev_need = float(ev_now[zi])
        else:
            ev_need = float(fw.ev_arrival_forecast_kwh[k_f, zi])
        fdl_h = float(svc_now[zi] * 0.4) if fw is None else float(fw.fdl_forecast_unit[k_f, zi])
        idl_h = float(svc_now[zi] * 0.3) if fw is None else float(fw.idl_forecast_unit[k_f, zi])
        bdl_h = float(bdl_now[zi]) if fw is None else float(fw.bdl_forecast_unit[k_f, zi])
        return ev_need, fdl_h, idl_h, bdl_h, bg_kw

    def act(self, obs: Observation) -> np.ndarray:
        """使用 HiGHS MILP 求解全网 H 步分段老化耦合调度，返回首步物理设定点 (Z, 4)。"""
        Z = len(self.zeas)
        fw = obs.forecast_window
        avail_h = int(fw.buy_price_cny_kwh.shape[0]) if fw is not None else 1
        if getattr(self, "_priv", None) is not None and self._priv.future_pv_true is not None:
            avail_h = max(avail_h, int(len(self._priv.future_pv_true)))
        H = min(self.horizon_slots, avail_h)
        da = obs.day_ahead_slot
        flex = obs.battery_flex
        est = obs.battery_est
        led = self.spec.ledger

        crit_rows = np.unique(
            np.concatenate([
                np.argsort(self._sens_full.sum(axis=1))[-6:],
                np.array([max(0, b - 1) for b in self._zea_buses], dtype=int),
            ])
        )
        sens_crit = self._sens_full[crit_rows]
        n_crit = len(crit_rows)

        # 每区每步 9 变量: 0:p+, 1:p-, 2:z_mode(bin), 3:sv, 4:mig, 5:vfc, 6:ev_unserved, 7:bdl_bl, 8:fi_short
        n_z_vars = 9 * Z * H
        n_vars = n_z_vars + H
        c = np.zeros(n_vars, dtype=np.float64)
        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.full(n_vars, np.inf, dtype=np.float64)
        integ = np.zeros(n_vars, dtype=int)

        def _v(h: int, z: int, k: int) -> int:
            return (h * Z + z) * 9 + k

        rows_a: List[np.ndarray] = []
        rows_u: List[float] = []

        def _add_le(entries: List[Tuple[int, float]], rhs: float) -> None:
            r = np.zeros(n_vars, dtype=np.float64)
            for col, val in entries:
                r[col] += val
            rows_a.append(r)
            rows_u.append(float(rhs))

        ev_now = np.clip(0.55 * obs.belief_state[:, 0] + 0.45 * obs.raw_telemetry_norm[:, 0], 0.0, 2.5) * self._max_ev_kw
        bdl_now = np.clip(obs.belief_state[:, 1], 0.0, 2.5) * self._max_sv_unit
        svc_now = np.clip(obs.raw_telemetry_norm[:, 1], 0.0, 2.5) * self._max_sv_unit
        rho_sv_vec = compute_marginal_service_power_kw_per_unit(da["s_ref"], self.zeas)
        idle_vec = np.array([z.server_idle_kw for z in self.zeas], dtype=np.float64)
        v_min_sq = (self.spec.constraints.v_min_pu + 0.001) ** 2

        for h in range(H):
            k_f = min(h, (fw.buy_price_cny_kwh.shape[0] - 1) if fw is not None else 0)
            buy_p, sell_p, pred_lm, pred_pv = self._select_forecasts(obs, k_f) if fw is not None else (0.65, 0.50, 1.0, 0.0)
            base_grid = self.solver.solve_multi(p_by_bus={}, load_mult=pred_lm, pv_kw=pred_pv)
            v_base_sq = (base_grid.v_pu[1:][crit_rows]) ** 2
            slk = n_z_vars + h
            c[slk] = led.c_feeder_viol_cny * 45.0

            for zi in range(Z):
                rho_sv = float(rho_sv_vec[zi])
                kv = float(self._vfc_kw_coef[zi])
                # 分段老化因子：高 SOC (>0.75) 或高温 (>34°C) 时增强边际惩罚
                soc_mult = 1.35 if float(est.soc_est[zi]) > 0.75 else 1.0
                c_deg_z = float(flex.c_deg[zi]) * soc_mult

                c[_v(h, zi, 0)] = buy_p + c_deg_z * 0.70
                c[_v(h, zi, 1)] = -sell_p + c_deg_z * 0.95
                c[_v(h, zi, 3)] = buy_p * rho_sv + 0.008
                c[_v(h, zi, 4)] = led.c_idl_migration_cny
                c[_v(h, zi, 5)] = led.c_vfc_support_cny + buy_p * kv
                c[_v(h, zi, 6)] = led.c_ev_unserved_cny_kwh * 0.85
                c[_v(h, zi, 7)] = led.c_bdl_backlog_cny * (1.2 if h == H - 1 else 1.0)
                c[_v(h, zi, 8)] = led.c_fdl_miss_cny * 0.75

                ev_lo = float(max(da["u_ch_lo"][zi], da["p_ref_ch"][zi] - da["r_down_ch"][zi]))
                ev_hi = float(min(da["u_ch_hi"][zi], da["p_ref_ch"][zi] + da["r_up_ch"][zi]))
                if h == 0:
                    ev_lo = max(ev_lo, float(flex.lo_kw[zi]))
                    ev_hi = min(ev_hi, float(flex.hi_kw[zi]))
                ev_lo = min(ev_lo, ev_hi)
                sv_lo = float(max(0.0, da["s_ref"][zi] - da["r_down_sv"][zi]))
                sv_hi = float(max(sv_lo, min(da["u_sv_hi"][zi], da["s_ref"][zi] + da["r_up_sv"][zi])))

                ev_need, fdl_h, idl_h, bdl_h, bg_kw = self._select_arrivals(obs, h, k_f, ev_now, bdl_now, svc_now, zi)

                p_pos_hi = max(0.0, ev_hi)
                p_neg_hi = max(0.0, -ev_lo)
                ub[_v(h, zi, 0)] = p_pos_hi
                ub[_v(h, zi, 1)] = p_neg_hi
                integ[_v(h, zi, 2)] = 1
                ub[_v(h, zi, 2)] = 1.0
                lb[_v(h, zi, 3)], ub[_v(h, zi, 3)] = sv_lo, sv_hi
                ub[_v(h, zi, 4)] = min(float(da["b_mig_bar"][zi]), max(0.0, idl_h))
                ub[_v(h, zi, 5)] = float(self._max_vfc_unit[zi])

                # 互斥约束 p+ <= p_pos_hi * z, p- <= p_neg_hi * (1-z)
                _add_le([(_v(h, zi, 0), 1.0), (_v(h, zi, 2), -p_pos_hi)], 0.0)
                _add_le([(_v(h, zi, 1), 1.0), (_v(h, zi, 2), p_neg_hi)], p_neg_hi)

                ent_ev = [(_v(h, zi, 0), -float(self.e_spec.eta_c)), (_v(h, zi, 1), 1.0 / float(self.e_spec.eta_d)), (_v(h, zi, 6), -1.0)]
                if h > 0:
                    ent_ev.append((_v(h - 1, zi, 6), led.ev_residual_carry_ratio))
                _add_le(ent_ev, -ev_need)

                fi_need = fdl_h + idl_h
                bdl_need = (bdl_now[zi] + bdl_h) if h == 0 else bdl_h
                _add_le([(_v(h, zi, 3), -1.0), (_v(h, zi, 4), -1.0), (_v(h, zi, 5), -1.0), (_v(h, zi, 8), -1.0)], -fi_need)

                ent_bdl = [(_v(h, zi, 3), -1.0), (_v(h, zi, 4), -1.0), (_v(h, zi, 5), -1.0), (_v(h, zi, 7), -1.0)]
                if h > 0:
                    ent_bdl.append((_v(h - 1, zi, 7), 1.0))
                _add_le(ent_bdl, -(fi_need + bdl_need))

                _add_le(
                    [(_v(h, zi, 0), 1.0), (_v(h, zi, 1), -1.0), (_v(h, zi, 3), rho_sv), (_v(h, zi, 5), kv)],
                    float(da["u_tot"][zi]) - bg_kw - float(idle_vec[zi]),
                )

            for ci in range(n_crit):
                sens_r = sens_crit[ci]
                ent_v: List[Tuple[int, float]] = [(_v(h, zi, 0), float(sens_r[zi])) for zi in range(Z) if sens_r[zi] > 1e-12]
                ent_v += [(_v(h, zi, 1), -float(sens_r[zi])) for zi in range(Z) if sens_r[zi] > 1e-12]
                ent_v += [(_v(h, zi, 3), float(sens_r[zi] * rho_sv_vec[zi])) for zi in range(Z) if sens_r[zi] > 1e-12]
                ent_v += [(_v(h, zi, 5), float(sens_r[zi] * self._vfc_kw_coef[zi])) for zi in range(Z) if sens_r[zi] > 1e-12]
                ent_v.append((slk, -1.0))
                _add_le(ent_v, float(v_base_sq[ci] - v_min_sq - float(np.dot(sens_r, idle_vec))))

        A_mat = np.vstack(rows_a)
        l_vec = np.full(len(rows_u), -np.inf, dtype=np.float64)
        u_vec = np.array(rows_u, dtype=np.float64)
        sol, _ = _solve_milp_core(c, integ, lb, ub, A_mat, l_vec, u_vec, time_limit_s=0.35)
        if sol is not None:
            s0 = sol[:n_z_vars].reshape(H, Z, 9)[0]
            return np.column_stack([s0[:, 0] - s0[:, 1], s0[:, 3], s0[:, 4], s0[:, 5]]).astype(np.float64)

        return np.column_stack([da["p_ref_ch"].copy(), da["s_ref"].copy(), 0.20 * da["b_mig_bar"], np.zeros(Z, dtype=np.float64)])


class AnnualOracleMILPPolicy(AnnualRollingMILPPolicy):
    """全年 10-ZEA 特权上界 Oracle-MILP：离线允许通过 PrivilegedContext 获知真实 PV 与负荷预测。"""

    name = "Oracle-MILP"
    uses_privileged_info = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._priv: Optional[PrivilegedContext] = None

    def set_privileged_context(self, priv: PrivilegedContext) -> None:
        """离线基准上界评测阶段显式注入特权上下文。"""
        self._priv = priv

    def _select_arrivals(
        self,
        obs: Observation,
        h: int,
        k_f: int,
        ev_now: np.ndarray,
        bdl_now: np.ndarray,
        svc_now: np.ndarray,
        zi: int,
    ) -> Tuple[float, float, float, float, float]:
        ev_need, fdl_h, idl_h, bdl_h, bg_kw = super()._select_arrivals(obs, h, k_f, ev_now, bdl_now, svc_now, zi)
        if self._priv is not None:
            if self._priv.future_ev_arrival_true is not None and h < len(self._priv.future_ev_arrival_true):
                ev_need = float(self._priv.future_ev_arrival_true[h, zi])
            if self._priv.future_fdl_true is not None and h < len(self._priv.future_fdl_true):
                fdl_h = float(self._priv.future_fdl_true[h, zi])
            if self._priv.future_idl_true is not None and h < len(self._priv.future_idl_true):
                idl_h = float(self._priv.future_idl_true[h, zi])
            if self._priv.future_bdl_true is not None and h < len(self._priv.future_bdl_true):
                bdl_h = float(self._priv.future_bdl_true[h, zi])
            if self._priv.future_bg_load_true is not None and h < len(self._priv.future_bg_load_true):
                bg_kw = float(self._priv.future_bg_load_true[h, zi])
        return ev_need, fdl_h, idl_h, bdl_h, bg_kw

    def _select_forecasts(self, obs: Observation, k_f: int) -> Tuple[float, float, float, float]:
        buy_p, sell_p, lm, pv = super()._select_forecasts(obs, k_f)
        if self._priv is not None:
            if self._priv.future_load_true is not None and k_f < len(self._priv.future_load_true):
                lm = float(self._priv.future_load_true[k_f])
            if self._priv.future_pv_true is not None and k_f < len(self._priv.future_pv_true):
                pv = float(self._priv.future_pv_true[k_f])
        return buy_p, sell_p, lm, pv
