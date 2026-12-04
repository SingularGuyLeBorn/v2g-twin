"""P2 可达集柔性计算求解器（逐车后向可达集 + 聚合车队 FlexSolver）。

输入契约：消费 P1 观测器输出的 BatteryStateSohEstimate。
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from ...core.timebase import DT_15MIN_HOURS
from ...problem.battery.battery_contracts import BatteryStateSohEstimate
from ...problem.battery.battery_spec import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryThermalSpec,
    EVBatteryUnitSpec,
)
from ...problem.battery.cycle_and_calendar_aging import marginal_degradation_price_cny_kwh
from ...problem.battery.electro_thermal_dynamics import (
    compute_stored_energy_kwh,
    compute_target_energy_kwh,
)
from ...problem.dispatch.edge_workload import ZEAConfig
from ...problem.flexibility.flex_contracts import EVFlexBox, FlexBox, InfeasibleFlexibilityError
from ...problem.flexibility.flex_definition import FlexSpec, compute_conformal_safe_soh


def _max_charge_energy(
    n_steps: int,
    p_start: float,
    p_max: float,
    ramp: float,
    eta_c: float,
    dt_hours: float,
) -> float:
    total = 0.0
    for i in range(1, n_steps + 1):
        p = min(p_max, max(0.0, p_start + i * ramp))
        total += eta_c * p * dt_hours
    return total


def _reachable(
    p: float,
    e_now: float,
    e_target: float,
    n_steps: int,
    p_max: float,
    ramp: float,
    eta_c: float,
    eta_d: float,
    dt_hours: float,
    tol_kwh: float,
) -> bool:
    e_next = e_now + dt_hours * (eta_c * max(p, 0.0) - max(-p, 0.0) / eta_d)
    return e_next + _max_charge_energy(n_steps - 1, p, p_max, ramp, eta_c, dt_hours) >= e_target - tol_kwh


def _min_charge_power(
    e_now: float,
    e_target: float,
    n_steps: int,
    p_max: float,
    ramp: float,
    eta_c: float,
    eta_d: float,
    dt_hours: float,
    tol_kwh: float,
) -> float:
    if not _reachable(p_max, e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d, dt_hours, tol_kwh):
        raise InfeasibleFlexibilityError("即使本步满充也无法在离站前达到目标")
    if _reachable(-p_max, e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d, dt_hours, tol_kwh):
        return -p_max
    lo, hi = -p_max, p_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _reachable(mid, e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d, dt_hours, tol_kwh):
            hi = mid
        else:
            lo = mid
    return min(p_max, hi + 1e-3)


def _compute_tube_margin_params(
    fs: FlexSpec,
    n_steps: int,
    dynamic_tube: bool,
    tube_window_steps: Optional[int],
    delay_steps: int,
    margin_kwh: Optional[float],
) -> Tuple[int, float, float, float]:
    """统一计算鲁棒管边界的有效时窗 w、缩放比例 tube_scale、时延倍率 delay_mult 与基准裕度 kWh。"""
    delay_k = max(0, int(delay_steps))
    base_w = max(1, fs.tube_window_steps if tube_window_steps is None else int(tube_window_steps))
    w = max(base_w, 3 + delay_k) if delay_k > 0 else base_w
    tube_scale = (0.0 if n_steps > w else float(w + 1 - n_steps) / float(w)) if dynamic_tube else 1.0
    delay_mult = 1.0 + fs.delay_margin_slope * float(delay_k)
    m_kwh = fs.tube_margin_kwh if margin_kwh is None else float(margin_kwh)
    return w, tube_scale, delay_mult, m_kwh


def compute_ev_power_bounds(
    unit: EVBatteryUnitSpec,
    z_hat: float,
    h_est: float,
    p_prev_kw: float,
    step_idx: int,
    electrical_spec: BatteryElectricalSpec,
    flex_spec: Optional[FlexSpec] = None,
    dt_hours: float = DT_15MIN_HOURS,
    p_max_kw: Optional[float] = None,
    soh_margin: float = 0.0,
    robust_tube: bool = False,
    tube_margin_kwh: Optional[float] = None,
    dynamic_tube: bool = False,
    tube_window_steps: Optional[int] = None,
    p_chg_max_kw: Optional[float] = None,
    p_dis_max_kw: Optional[float] = None,
    delay_steps: int = 0,
    act_delay_steps: int = 0,
) -> Tuple[float, float]:
    """计算单辆 EV 本步可行交流侧功率区间 [lo_kw, hi_kw]。"""
    fs = flex_spec or FlexSpec()
    n_steps = int(unit.dep_step) - int(step_idx)
    if n_steps <= 0:
        raise InfeasibleFlexibilityError("车辆已离站")

    h_safe = compute_conformal_safe_soh(h_est, soh_margin, fs)
    e_target = compute_target_energy_kwh(unit, h_est)
    e_min = unit.e_nom_kwh * h_safe * electrical_spec.soc_min
    e_max = unit.e_nom_kwh * h_safe * electrical_spec.soc_max
    e_now = compute_stored_energy_kwh(unit, z_hat, h_est)

    p_max = unit.p_max_kw if p_max_kw is None else float(p_max_kw)
    p_chg_cap = p_max if p_chg_max_kw is None else min(p_max, max(0.0, float(p_chg_max_kw)))
    p_dis_cap = p_max if p_dis_max_kw is None else min(p_max, max(0.0, float(p_dis_max_kw)))
    act_k = max(0, int(act_delay_steps))

    e_req = e_target
    eff_steps = n_steps
    p_hi_now = min(p_chg_cap, p_prev_kw + unit.ramp_kw_per_step)
    if robust_tube:
        def _can_reach(e_goal: float, horizon: int) -> bool:
            return _reachable(
                p_hi_now, e_now, e_goal, horizon, p_chg_cap, unit.ramp_kw_per_step,
                electrical_spec.eta_c, electrical_spec.eta_d, dt_hours, fs.reachability_tol_kwh,
            )

        w, tube_scale, delay_mult, margin_kwh = _compute_tube_margin_params(
            fs, n_steps, dynamic_tube, tube_window_steps, delay_steps, tube_margin_kwh
        )
        n_ctrl_rem = max(1, n_steps - act_k) if act_k > 0 else n_steps
        if n_ctrl_rem < n_steps and _can_reach(e_target, n_ctrl_rem):
            eff_steps = n_ctrl_rem
        if tube_scale > 0.0:
            extra_kwh = max(0.0, margin_kwh) + max(0.0, float(soh_margin)) * unit.e_nom_kwh * fs.soh_margin_energy_frac
            e_cand = min(e_max, e_target + tube_scale * delay_mult * extra_kwh)
            candidates: list[Tuple[float, int]] = []
            if (not dynamic_tube or n_steps <= w) and eff_steps > 2:
                candidates.append((e_cand, eff_steps - 1))
            candidates.extend([(e_cand, eff_steps), (e_cand, n_steps)])
            for goal_e, goal_h in candidates:
                if _can_reach(goal_e, goal_h):
                    e_req, eff_steps = goal_e, goal_h
                    break
            else:
                if not _can_reach(e_req, eff_steps):
                    e_req, eff_steps = e_target, n_steps

    min_p = _min_charge_power(
        e_now, e_req, eff_steps, p_chg_cap, unit.ramp_kw_per_step,
        electrical_spec.eta_c, electrical_spec.eta_d, dt_hours, fs.reachability_tol_kwh,
    )
    lo = max(min_p, p_prev_kw - unit.ramp_kw_per_step, -p_dis_cap)
    hi = min(p_chg_cap, p_prev_kw + unit.ramp_kw_per_step)
    hi = 0.0 if e_now >= e_max else min(hi, (e_max - e_now) / (electrical_spec.eta_c * dt_hours))
    lo = max(lo, -(e_now - e_min) * electrical_spec.eta_d / dt_hours) if e_now > e_min else max(lo, 0.0)
    if lo > hi + 1e-4:
        raise InfeasibleFlexibilityError("功率上下界冲突")
    return float(lo), float(hi)


def compute_ev_flex_box(
    unit: EVBatteryUnitSpec,
    z_hat: float,
    h_est: float,
    p_prev_kw: float,
    step_idx: int,
    electrical_spec: BatteryElectricalSpec,
    aging_spec: BatteryAgingSpec,
    flex_spec: Optional[FlexSpec] = None,
    dt_hours: float = DT_15MIN_HOURS,
    temp_c: float = 25.0,
    p_max_kw: Optional[float] = None,
    soh_margin: float = 0.0,
    robust_tube: bool = False,
    tube_margin_kwh: Optional[float] = None,
    dynamic_tube: bool = False,
    tube_window_steps: Optional[int] = None,
    p_chg_max_kw: Optional[float] = None,
    p_dis_max_kw: Optional[float] = None,
    delay_steps: int = 0,
    act_delay_steps: int = 0,
    c_deg_mult: float = 1.0,
) -> EVFlexBox:
    """构造单辆 EV 柔性盒；不可达时返回 feasible=False。"""
    fs = flex_spec or FlexSpec()
    c_deg = marginal_degradation_price_cny_kwh(z_hat, aging_spec, temp_c) * max(0.5, float(c_deg_mult))
    e_now = compute_stored_energy_kwh(unit, z_hat, h_est)
    gap = compute_target_energy_kwh(unit, h_est) - e_now
    margin_kwh = fs.tube_margin_kwh if tube_margin_kwh is None else float(tube_margin_kwh)
    win_steps = fs.tube_window_steps if tube_window_steps is None else int(tube_window_steps)
    if robust_tube:
        n_steps = int(unit.dep_step) - int(step_idx)
        _, tube_scale, delay_mult, margin_kwh = _compute_tube_margin_params(
            fs, n_steps, dynamic_tube, win_steps, delay_steps, margin_kwh
        )
        gap = max(gap, (compute_target_energy_kwh(unit, h_est) + tube_scale * delay_mult * margin_kwh) - e_now)
    try:
        lo, hi = compute_ev_power_bounds(
            unit, z_hat, h_est, p_prev_kw, step_idx, electrical_spec, fs, dt_hours=dt_hours,
            p_max_kw=p_max_kw, soh_margin=soh_margin, robust_tube=robust_tube,
            tube_margin_kwh=margin_kwh, dynamic_tube=dynamic_tube, tube_window_steps=win_steps,
            p_chg_max_kw=p_chg_max_kw, p_dis_max_kw=p_dis_max_kw,
            delay_steps=delay_steps, act_delay_steps=act_delay_steps,
        )
    except InfeasibleFlexibilityError:
        return EVFlexBox(unit.index, unit.bus, 0.0, 0.0, c_deg, e_now, gap, feasible=False)
    return EVFlexBox(unit.index, unit.bus, lo, hi, c_deg, e_now, gap, feasible=True)


class AggregateFleetFlexSolver:
    """聚合车队（ZEA）P2 柔性计算求解器（实现 FlexSolver 协议）。

    只消费 BatteryStateSohEstimate，输出数组形式的 FlexBox (Z,)。
    """

    def __init__(
        self,
        zeas: Sequence[ZEAConfig],
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        thermal_spec: Optional[BatteryThermalSpec] = None,
        aging_spec: Optional[BatteryAgingSpec] = None,
        flex_spec: Optional[FlexSpec] = None,
        allow_v2g: bool = True,
        use_health_twin: bool = True,
        cell_spread_v: float = 0.0,
        cell_spread_ref_v: float = 0.030,
        cell_spread_derate_slope: float = 2.5,
        cell_spread_derate_floor: float = 0.70,
        p_min_charge_kw: float = 0.0,
        wake_fail_prob: float = 0.0,
        calendar_aware_cdeg_weight: float = 0.0,
    ) -> None:
        self.zeas = list(zeas)
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.t_spec = thermal_spec or BatteryThermalSpec()
        self.a_spec = aging_spec or BatteryAgingSpec()
        self.f_spec = flex_spec or FlexSpec()
        self.allow_v2g = bool(allow_v2g)
        self.use_health_twin = bool(use_health_twin)
        self.max_ev_charge_kw = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self.max_ev_v2g_kw = np.array([z.max_ev_v2g_kw for z in self.zeas], dtype=np.float64)
        self.equiv_ev_count = np.array([z.equiv_ev_fleet_size for z in self.zeas], dtype=np.float64)
        self.cell_spread_ref_v = float(cell_spread_ref_v)
        self.cell_spread_derate_slope = float(cell_spread_derate_slope)
        self.cell_spread_derate_floor = float(cell_spread_derate_floor)
        self.cell_spread_v = np.zeros(len(self.zeas), dtype=np.float64)
        self.set_cell_spread_v(cell_spread_v)
        self.p_min_charge_kw = max(0.0, float(p_min_charge_kw))
        self.wake_fail_prob = float(np.clip(wake_fail_prob, 0.0, 0.80))
        self.calendar_aware_cdeg_weight = max(0.0, float(calendar_aware_cdeg_weight))

    def set_protocol_constraints(
        self,
        *,
        p_min_charge_kw: Optional[float] = None,
        wake_fail_prob: Optional[float] = None,
        calendar_aware_cdeg_weight: Optional[float] = None,
    ) -> None:
        """动态更新 IEC 61851 最小充电功率、暂停唤醒失效率与高 SOC 日历老化修正权重。"""
        if p_min_charge_kw is not None:
            self.p_min_charge_kw = max(0.0, float(p_min_charge_kw))
        if wake_fail_prob is not None:
            self.wake_fail_prob = float(np.clip(wake_fail_prob, 0.0, 0.80))
        if calendar_aware_cdeg_weight is not None:
            self.calendar_aware_cdeg_weight = max(0.0, float(calendar_aware_cdeg_weight))

    def set_cell_spread_v(self, cell_spread_v: float | np.ndarray) -> None:
        """更新各区 96 芯实车电芯电压极差（V），用于刻画木桶效应功率降额。"""
        arr = np.asarray(cell_spread_v, dtype=np.float64)
        if arr.ndim == 0:
            self.cell_spread_v = np.full(len(self.zeas), max(0.0, float(arr)), dtype=np.float64)
        else:
            if arr.shape != (len(self.zeas),):
                raise ValueError(f"cell_spread_v 形状应为 ({len(self.zeas)},)，当前为 {arr.shape}")
            self.cell_spread_v = np.maximum(0.0, arr.copy())

    def compute(self, estimate: BatteryStateSohEstimate, spec: object = None) -> FlexBox:
        """将 P1 电池状态/SOH 估计翻译为电网与调度可用的聚合功率盒 FlexBox (Z,)。"""
        allow_v2g = self.allow_v2g
        use_health = self.use_health_twin
        if spec is not None and hasattr(spec, "constraints"):
            allow_v2g = bool(spec.constraints.allow_v2g)
            use_health = bool(spec.constraints.use_health_twin)

        if not use_health:
            ev_hi = self.max_ev_charge_kw.copy()
            ev_lo = -self.max_ev_v2g_kw.copy() if allow_v2g else np.zeros_like(ev_hi)
            c_deg = np.full(len(self.zeas), 0.25, dtype=np.float64)
            return FlexBox(
                lo_kw=ev_lo, hi_kw=ev_hi, c_deg=c_deg,
                gap_kwh=np.zeros_like(ev_hi), feasible=np.ones(len(self.zeas), dtype=bool),
            )

        # 利用共形不确定度做保守 SOH 收缩
        soh_safe = np.maximum(self.f_spec.soh_safe_floor, estimate.soh_est - estimate.soh_uncertainty)
        soh_factor = np.clip(self.f_spec.agg_soh_derate_base + self.f_spec.agg_soh_derate_slope * soh_safe,
                             self.f_spec.agg_soh_derate_floor, 1.0)
        hot_derate = np.clip(
            1.0 - self.t_spec.agg_hot_derate_slope * np.maximum(estimate.temp_est_c - self.t_spec.agg_hot_derate_start_c, 0.0),
            self.t_spec.agg_hot_derate_floor, 1.0,
        )
        cold_derate = np.clip(
            1.0 - self.t_spec.agg_cold_derate_slope * np.maximum(self.t_spec.agg_cold_derate_start_c - estimate.temp_est_c, 0.0),
            self.t_spec.agg_cold_derate_floor, 1.0,
        )
        imbalance_derate = np.clip(
            1.0 - self.cell_spread_derate_slope * np.maximum(self.cell_spread_v - self.cell_spread_ref_v, 0.0),
            self.cell_spread_derate_floor, 1.0,
        )
        total_derate = soh_factor * hot_derate * cold_derate * imbalance_derate

        fleet_cap_kwh = (
            self.equiv_ev_count
            * self.a_spec.agg_pack_energy_kwh
            * soh_safe
            * self.a_spec.agg_active_to_total_fleet_mult
        )
        ev_hi = np.minimum(
            self.max_ev_charge_kw * total_derate,
            np.maximum(0.92 - estimate.soc_est, 0.02) * fleet_cap_kwh,
        )
        ev_lo = (
            -np.minimum(
                self.max_ev_v2g_kw * total_derate,
                np.maximum(estimate.soc_est - 0.22, 0.0) * fleet_cap_kwh,
            )
            if allow_v2g
            else np.zeros_like(ev_hi)
        )
        # Nature Communications 2024 改进：考虑充电暂停唤醒失效率与 IEC 61851 最小 6A 门槛
        if self.wake_fail_prob > 0.0:
            wake_retention = float(np.clip(1.0 - self.wake_fail_prob, 0.20, 1.0))
            ev_hi = ev_hi * wake_retention
            ev_lo = ev_lo * wake_retention

        gap_kwh = np.maximum(0.75 - estimate.soc_est, 0.0) * fleet_cap_kwh
        if self.p_min_charge_kw > 0.0:
            active_frac = np.clip(gap_kwh / np.maximum(fleet_cap_kwh * 0.25, 1.0), 0.0, 0.60)
            p_min_floor = np.minimum(ev_hi * 0.65, self.equiv_ev_count * active_frac * self.p_min_charge_kw)
            if not allow_v2g:
                ev_lo = np.maximum(ev_lo, p_min_floor)
            else:
                ev_hi = np.maximum(ev_hi, p_min_floor)

        ev_lo = np.minimum(ev_lo, ev_hi)
        # Nature Energy 2025 改进：高 SOC 停放日历老化释放红利（降低高 SOC 区间等效边际放电折寿成本）
        c_deg_eff = np.asarray(estimate.marginal_aging_cny_kwh, dtype=np.float64).copy()
        if self.calendar_aware_cdeg_weight > 0.0:
            cal_credit = (
                np.asarray(estimate.calendar_rate_pct_h, dtype=np.float64)
                * self.calendar_aware_cdeg_weight
                * 100.0
                * np.maximum(estimate.soc_est - 0.60, 0.0)
            )
            c_deg_eff = np.maximum(0.02, c_deg_eff - cal_credit)

        return FlexBox(
            lo_kw=ev_lo,
            hi_kw=ev_hi,
            c_deg=c_deg_eff,
            gap_kwh=gap_kwh,
            feasible=(ev_hi >= ev_lo - 1e-6),
        )
