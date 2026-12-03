"""两级硬安全护盾：Stage 1 解析包络/电池投影 + Stage 2 馈线电压灵敏度 HiGHS 缓解 LP。

实现 core.protocols.Projection 协议，通过依赖注入接入 P3 环境实例（instance.py）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog

from ...core.protocols import ProjectionResult
from ...problem.dispatch.edge_workload import (
    ZEAConfig,
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
)
from ...problem.dispatch.grid_model import GridFeederSpec, GridResult
from ...problem.flexibility.flex_contracts import FlexBox
from ..network.lindistflow_solver import LinDistFlowSolver


def project_action_joint_reserve(
    base_kw: float,
    up_kw: float,
    dn_kw: float,
    lo_kw: float,
    hi_kw: float,
    max_up_kw: Optional[float] = None,
    max_dn_kw: Optional[float] = None,
) -> Tuple[float, float, float]:
    """单站 15 min 栈精确最小二乘投影到功率–备用联合可行集 (base, up, dn)。"""
    lo, hi = float(lo_kw), float(hi_kw)
    if hi < lo - 1e-9:
        raise ValueError("控制区间上界小于下界")
    if hi < lo:
        hi = lo
    b0 = float(base_kw)
    u0 = max(0.0, float(up_kw))
    d0 = max(0.0, float(dn_kw))
    if max_up_kw is not None:
        u0 = min(u0, max(0.0, float(max_up_kw)))
    if max_dn_kw is not None:
        d0 = min(d0, max(0.0, float(max_dn_kw)))

    def _eval(b: float) -> Tuple[float, float, float, float]:
        b = min(max(b, lo), hi)
        u = min(u0, max(0.0, b - lo))
        d = min(d0, max(0.0, hi - b))
        return (b - b0) ** 2 + (u - u0) ** 2 + (d - d0) ** 2, b, u, d

    candidates = (
        lo, hi, min(max(b0, lo), hi), min(max(lo + u0, lo), hi), min(max(hi - d0, lo), hi),
        0.5 * (b0 + lo + u0), 0.5 * (b0 + hi - d0), (b0 + lo + u0 + hi - d0) / 3.0,
    )
    _, base, up, dn = min((_eval(b) for b in candidates), key=lambda x: x[0])
    return float(base), float(up), float(dn)


def project_zea_setpoints_to_envelope(
    raw_ev_charge_kw: np.ndarray,
    raw_service_unit: np.ndarray,
    raw_idl_mig_unit: np.ndarray,
    raw_vfc_unit: np.ndarray,
    day_ahead_slot: Dict[str, np.ndarray],
    zonal_bg_load_kw: np.ndarray,
    zeas: List[ZEAConfig],
    twin_ev_lower_kw: Optional[np.ndarray] = None,
    twin_ev_upper_kw: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stage 1 硬安全层：将候选设定点解析投影到 日前备用走廊 ∩ 电池物理边界 ∩ 共享接入上限。"""
    ref_ev, ref_sv = day_ahead_slot["p_ref_ch"], day_ahead_slot["s_ref"]
    res_dn_ev, res_up_ev = day_ahead_slot["r_down_ch"], day_ahead_slot["r_up_ch"]
    res_dn_sv, res_up_sv = day_ahead_slot["r_down_sv"], day_ahead_slot["r_up_sv"]
    bound_ev_lo, bound_ev_hi = day_ahead_slot["u_ch_lo"], day_ahead_slot["u_ch_hi"]
    bound_sv_hi = day_ahead_slot["u_sv_hi"]
    shared_limit = day_ahead_slot["u_tot"]
    mig_budget = day_ahead_slot["b_mig_bar"]

    vfc_cap = np.array([z.max_vfc_support_unit for z in zeas], dtype=np.float64)
    vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in zeas], dtype=np.float64)

    ev_lo = np.maximum(bound_ev_lo, ref_ev - res_dn_ev)
    ev_hi = np.minimum(bound_ev_hi, ref_ev + res_up_ev)
    if twin_ev_lower_kw is not None:
        ev_lo = np.maximum(ev_lo, twin_ev_lower_kw)
    if twin_ev_upper_kw is not None:
        ev_hi = np.minimum(ev_hi, twin_ev_upper_kw)
    ev_lo = np.minimum(ev_lo, ev_hi)

    sv_lo = np.maximum(0.0, ref_sv - res_dn_sv)
    sv_hi = np.minimum(bound_sv_hi, ref_sv + res_up_sv)
    sv_lo = np.minimum(sv_lo, sv_hi)

    safe_ev_kw = np.clip(raw_ev_charge_kw, ev_lo, ev_hi)
    safe_sv_unit = np.clip(raw_service_unit, sv_lo, sv_hi)
    safe_mig_unit = np.clip(raw_idl_mig_unit, 0.0, mig_budget)
    safe_vfc_unit = np.clip(raw_vfc_unit, 0.0, vfc_cap)

    server_kw = compute_service_power_kw(safe_sv_unit, zeas)
    vfc_kw = vfc_kw_coef * safe_vfc_unit
    overload_kw = (safe_ev_kw + server_kw + vfc_kw + zonal_bg_load_kw) - shared_limit
    if np.any(overload_kw > 1e-6):
        ev_shave_cap = np.maximum(safe_ev_kw - ev_lo, 0.0)
        shave_ev = np.minimum(np.maximum(overload_kw, 0.0), ev_shave_cap)
        safe_ev_kw = safe_ev_kw - shave_ev
        overload_kw = overload_kw - shave_ev

        shave_vfc_kw = np.minimum(np.maximum(overload_kw, 0.0), np.maximum(vfc_kw, 0.0))
        safe_vfc_unit = np.maximum(safe_vfc_unit - shave_vfc_kw / np.maximum(vfc_kw_coef, 1e-6), 0.0)
        overload_kw = overload_kw - shave_vfc_kw

        if np.any(overload_kw > 1e-6):
            rho_sv = np.maximum(compute_marginal_service_power_kw_per_unit(safe_sv_unit, zeas), 1e-4)
            sv_shave_cap = np.maximum(safe_sv_unit - sv_lo, 0.0)
            shave_sv = np.minimum(np.maximum(overload_kw, 0.0) / rho_sv, sv_shave_cap)
            safe_sv_unit = safe_sv_unit - shave_sv

    return safe_ev_kw, safe_sv_unit, safe_mig_unit, safe_vfc_unit


def solve_feeder_relief_allocation_lp(
    required_relief_kw: float,
    ev_down_reserve_kw: np.ndarray,
    sv_down_reserve_unit: np.ndarray,
    marginal_sv_kw_per_unit: np.ndarray,
    ev_relief_unit_cost: np.ndarray,
    sv_relief_unit_cost: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stage 2 馈线缓解分配线性规划（调用 SciPy HiGHS 求解最小成本下调削峰）。"""
    n_zones = len(ev_down_reserve_kw)
    if required_relief_kw <= 1e-6:
        return np.zeros(n_zones, dtype=np.float64), np.zeros(n_zones, dtype=np.float64)

    max_deliverable_kw = float(
        np.sum(ev_down_reserve_kw) + np.sum(marginal_sv_kw_per_unit * sv_down_reserve_unit)
    )
    if max_deliverable_kw <= 1e-6:
        return np.zeros(n_zones, dtype=np.float64), np.zeros(n_zones, dtype=np.float64)

    target_kw = min(float(required_relief_kw), max_deliverable_kw * 0.9999)
    cost_vec = np.concatenate([ev_relief_unit_cost, sv_relief_unit_cost])
    ineq_mat = -np.concatenate([np.ones(n_zones), marginal_sv_kw_per_unit])[None, :]
    ineq_rhs = np.array([-target_kw], dtype=np.float64)
    var_bounds = [(0.0, float(max(0.0, u))) for u in ev_down_reserve_kw] + [
        (0.0, float(max(0.0, u))) for u in sv_down_reserve_unit
    ]
    sol = linprog(c=cost_vec, A_ub=ineq_mat, b_ub=ineq_rhs, bounds=var_bounds, method="highs")
    if sol.success and sol.x is not None:
        return sol.x[:n_zones].copy(), sol.x[n_zones:].copy()

    scale_ratio = min(1.0, target_kw / max(max_deliverable_kw, 1e-6))
    return ev_down_reserve_kw * scale_ratio, sv_down_reserve_unit * scale_ratio


@dataclass
class TwoStageZEASafetyShield:
    """实现 Projection 协议的 10-ZEA 两级硬安全护盾，供 instance.py 依赖注入。"""

    zeas: List[ZEAConfig]
    feeder: GridFeederSpec
    v_min_pu: float = 0.940
    max_branch_loading: float = 1.00
    c_dev_ev_cny_kwh: float = 0.22
    c_dev_sv_cny_unit: float = 0.018
    ac_voltage_margin_pu: float = 0.0

    def __post_init__(self) -> None:
        self._solver = LinDistFlowSolver(self.feeder)
        self._vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in self.zeas], dtype=np.float64)
        self._zea_buses = np.array([z.feeder_bus_idx for z in self.zeas], dtype=int)

    def project(self, a_raw: np.ndarray, flex: FlexBox, grid: Dict[str, Any]) -> ProjectionResult:
        """将 (Z, 4) 原始动作 [ev_kw, sv_unit, mig_unit, vfc_unit] 投影到安全可行域。"""
        raw = np.asarray(a_raw, dtype=np.float64).reshape(len(self.zeas), 4)
        da_slot = grid["day_ahead_slot"]
        bg_load_kw = grid["zonal_bg_load_kw"]
        load_mult = float(grid["load_mult"])
        pv_kw = float(grid["pv_kw"])
        fdl_arr = grid["fdl_arrival_unit"]

        ev_kw, sv_unit, mig_unit, vfc_unit = project_zea_setpoints_to_envelope(
            raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3],
            da_slot, bg_load_kw, self.zeas,
            twin_ev_lower_kw=flex.lo_kw, twin_ev_upper_kw=flex.hi_kw,
        )
        s1_trig = bool(np.linalg.norm(np.column_stack([ev_kw, sv_unit, mig_unit, vfc_unit]) - raw) > 1e-6)

        sv_kw = compute_service_power_kw(sv_unit, self.zeas)
        vfc_kw = self._vfc_kw_coef * vfc_unit
        ctrl_inj_kw = ev_kw + sv_kw + vfc_kw
        bus_inj_map = {z.feeder_bus_idx: float(ctrl_inj_kw[i]) for i, z in enumerate(self.zeas)}
        grid_res: GridResult = self._solver.solve_multi(p_by_bus=bus_inj_map, load_mult=load_mult, pv_kw=pv_kw)

        v_min_eff = float(self.v_min_pu) + float(self.ac_voltage_margin_pu)
        s2_trig = False
        if grid_res.v_min < v_min_eff or grid_res.max_loading > self.max_branch_loading:
            s2_trig = True
            n_zones = len(self.zeas)
            for iter_idx in range(8):
                v_viol = max(0.0, v_min_eff - grid_res.v_min)
                l_viol = max(0.0, grid_res.max_loading - self.max_branch_loading)
                if v_viol <= 1e-6 and l_viol <= 1e-6:
                    break
                if iter_idx < 3:
                    ch_floor = np.maximum(
                        np.maximum(da_slot["u_ch_lo"], da_slot["p_ref_ch"] - da_slot["r_down_ch"]),
                        flex.lo_kw,
                    )
                    sv_floor = np.maximum(0.0, da_slot["s_ref"] - da_slot["r_down_sv"])
                else:
                    ch_floor = flex.lo_kw.copy()
                    sv_floor = (
                        np.zeros(n_zones, dtype=np.float64)
                        if iter_idx >= 6
                        else np.minimum(sv_unit, fdl_arr * 1.02)
                    )

                ev_down_avail = np.maximum(ev_kw - ch_floor, 0.0)
                sv_down_avail = np.maximum(sv_unit - sv_floor, 0.0)
                rho_sv = compute_marginal_service_power_kw_per_unit(sv_unit, self.zeas)
                if v_viol > 1e-6:
                    worst_bus = int(np.argmin(grid_res.v_pu))
                    sens_v2_per_kw = self._solver.compute_voltage_sensitivity_v2_per_kw(worst_bus, self._zea_buses)
                    dv2_needed = max(0.0, (v_min_eff + 5e-4) ** 2 - float(grid_res.v_pu[worst_bus]) ** 2)
                    sens_norm = sens_v2_per_kw / float(np.max(sens_v2_per_kw))
                    req_eff_kw = dv2_needed / float(np.max(sens_v2_per_kw)) + 25.0
                    c_ev_rel = (
                        np.full(n_zones, self.c_dev_ev_cny_kwh + 0.30) + np.maximum(0.25 - flex.c_deg, 0.0)
                    ) / np.maximum(sens_norm, 0.05)
                    c_sv_rel = np.full(n_zones, self.c_dev_sv_cny_unit + 0.12) / np.maximum(sens_norm, 0.05)
                    xi_ev_w, xi_sv_w = solve_feeder_relief_allocation_lp(
                        req_eff_kw, ev_down_avail * sens_norm, sv_down_avail * sens_norm, rho_sv, c_ev_rel, c_sv_rel
                    )
                    xi_ev = np.minimum(xi_ev_w / np.maximum(sens_norm, 1e-6), ev_down_avail)
                    xi_sv = np.minimum(xi_sv_w / np.maximum(sens_norm, 1e-6), sv_down_avail)
                else:
                    xi_ev, xi_sv = solve_feeder_relief_allocation_lp(
                        l_viol * 4800.0 + 60.0, ev_down_avail, sv_down_avail, rho_sv,
                        np.full(n_zones, self.c_dev_ev_cny_kwh + 0.30),
                        np.full(n_zones, self.c_dev_sv_cny_unit + 0.12),
                    )
                ev_kw = ev_kw - xi_ev
                sv_unit = sv_unit - xi_sv
                sv_kw = compute_service_power_kw(sv_unit, self.zeas)
                ctrl_inj_kw = ev_kw + sv_kw + vfc_kw
                bus_inj_map = {z.feeder_bus_idx: float(ctrl_inj_kw[i]) for i, z in enumerate(self.zeas)}
                grid_res = self._solver.solve_multi(p_by_bus=bus_inj_map, load_mult=load_mult, pv_kw=pv_kw)

        a_exec = np.column_stack([ev_kw, sv_unit, mig_unit, vfc_unit])
        inv_norm = float(np.linalg.norm(a_exec - raw))
        return ProjectionResult(
            a_exec=a_exec,
            intervention_norm=inv_norm,
            triggered=(s1_trig or s2_trig),
            stage1_triggered=s1_trig,
            stage2_triggered=s2_trig,
        )
