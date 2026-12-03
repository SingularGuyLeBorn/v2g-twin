"""两级硬安全投影、电压灵敏度馈线缓解 LP 与因果卡尔曼信念滤波器。

本模块严格属于“问题定义与安全原语层”，不依赖任何控制器或求解器策略，
供物理闭环环境与全部上层/下层算法统一调用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog

from .zea_workload import (
    ZEAConfig,
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
)


@dataclass
class KalmanBeliefFilterParams:
    """区域 4 维稀疏状态空间卡尔曼滤波器噪声与自回归系数。"""

    ev_res_decay: float = 0.85        # 充电残余压力自回归系数
    bdl_queue_decay: float = 0.90     # BDL 队列自回归系数
    idl_pressure_decay: float = 0.45  # 可迁移 IDL 压力衰减系数
    headroom_decay: float = 0.80      # 区域本地裕度平滑系数
    process_noise_var: float = 0.015  # 过程噪声方差 Q
    obs_noise_var: float = 0.025      # 量测噪声方差 R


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
    """Stage 1 硬安全层：将候选设定点解析投影到“日前备用走廊 ∩ 电池物理边界 ∩ 共享接入上限”。"""
    ref_ev = day_ahead_slot["p_ref_ch"]
    ref_sv = day_ahead_slot["s_ref"]
    res_dn_ev = day_ahead_slot["r_down_ch"]
    res_up_ev = day_ahead_slot["r_up_ch"]
    res_dn_sv = day_ahead_slot["r_down_sv"]
    res_up_sv = day_ahead_slot["r_up_sv"]
    bound_ev_lo = day_ahead_slot["u_ch_lo"]
    bound_ev_hi = day_ahead_slot["u_ch_hi"]
    bound_sv_hi = day_ahead_slot["u_sv_hi"]
    shared_limit = day_ahead_slot["u_tot"]
    mig_budget = day_ahead_slot["b_mig_bar"]

    vfc_cap = np.array([z.max_vfc_support_unit for z in zeas], dtype=float)
    vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in zeas], dtype=float)

    # 1. 与日前备用走廊和电池数字孪生热/SOC 边界取交集
    ev_lo = np.maximum(bound_ev_lo, ref_ev - res_dn_ev)
    ev_hi = np.minimum(bound_ev_hi, ref_ev + res_up_ev)
    if twin_ev_lower_kw is not None:
        ev_lo = np.maximum(ev_lo, twin_ev_lower_kw)
    if twin_ev_upper_kw is not None:
        ev_hi = np.minimum(ev_hi, twin_ev_upper_kw)
    ev_lo = np.minimum(ev_lo, ev_hi)  # 防止极端高温降额导致空区间

    sv_lo = np.maximum(0.0, ref_sv - res_dn_sv)
    sv_hi = np.minimum(bound_sv_hi, ref_sv + res_up_sv)
    sv_lo = np.minimum(sv_lo, sv_hi)

    safe_ev_kw = np.clip(raw_ev_charge_kw, ev_lo, ev_hi)
    safe_sv_unit = np.clip(raw_service_unit, sv_lo, sv_hi)
    safe_mig_unit = np.clip(raw_idl_mig_unit, 0.0, mig_budget)
    safe_vfc_unit = np.clip(raw_vfc_unit, 0.0, vfc_cap)

    # 2. 强制满足共享区域配变接入上限：P_ev + g_z(S) + kappa_vfc * x_vfc + P_bg <= U_tot
    server_kw = compute_service_power_kw(safe_sv_unit, zeas)
    vfc_kw = vfc_kw_coef * safe_vfc_unit
    overload_kw = (safe_ev_kw + server_kw + vfc_kw + zonal_bg_load_kw) - shared_limit
    if np.any(overload_kw > 1e-6):
        # 优先削减可控 EV 充电功率
        ev_shave_cap = np.maximum(safe_ev_kw - ev_lo, 0.0)
        shave_ev = np.minimum(np.maximum(overload_kw, 0.0), ev_shave_cap)
        safe_ev_kw = safe_ev_kw - shave_ev
        overload_kw = overload_kw - shave_ev

        # 其次削减辅助 VFC 算力
        shave_vfc_kw = np.minimum(np.maximum(overload_kw, 0.0), np.maximum(vfc_kw, 0.0))
        safe_vfc_unit = np.maximum(safe_vfc_unit - shave_vfc_kw / np.maximum(vfc_kw_coef, 1e-6), 0.0)
        overload_kw = overload_kw - shave_vfc_kw

        # 最后按边际功耗系数 rho_sv 削减本地算力至下界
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
        return np.zeros(n_zones, dtype=float), np.zeros(n_zones, dtype=float)

    max_deliverable_kw = float(
        np.sum(ev_down_reserve_kw) + np.sum(marginal_sv_kw_per_unit * sv_down_reserve_unit)
    )
    if max_deliverable_kw <= 1e-6:
        return np.zeros(n_zones, dtype=float), np.zeros(n_zones, dtype=float)

    target_kw = min(float(required_relief_kw), max_deliverable_kw * 0.9999)
    cost_vec = np.concatenate([ev_relief_unit_cost, sv_relief_unit_cost])
    ineq_mat = -np.concatenate([np.ones(n_zones), marginal_sv_kw_per_unit])[None, :]
    ineq_rhs = np.array([-target_kw], dtype=float)
    var_bounds = [(0.0, float(max(0.0, u))) for u in ev_down_reserve_kw] + [
        (0.0, float(max(0.0, u))) for u in sv_down_reserve_unit
    ]
    sol = linprog(c=cost_vec, A_ub=ineq_mat, b_ub=ineq_rhs, bounds=var_bounds, method="highs")
    if sol.success and sol.x is not None:
        return sol.x[:n_zones].copy(), sol.x[n_zones:].copy()

    # 若数值容差触发求解异常，退化为按可用裕度等比例分配
    scale_ratio = min(1.0, target_kw / max(max_deliverable_kw, 1e-6))
    return ev_down_reserve_kw * scale_ratio, sv_down_reserve_unit * scale_ratio


class ZEAKalmanBeliefFilter:
    """区域 4 维因果卡尔曼信念滤波器：从 5 维含噪聚合量测递推估计潜在运行状态。

    归一化潜状态 x_hat = [充电残余压力, BDL 积压, 可迁移 IDL 压力, 本地接入裕度]。
    """

    def __init__(self, zeas: List[ZEAConfig], params: Optional[KalmanBeliefFilterParams] = None):
        self.zeas = zeas
        self.n_zones = len(zeas)
        self.filter_params = params or KalmanBeliefFilterParams()
        self.reset()

    def reset(self):
        """日初重置各区状态估计均值与协方差矩阵。"""
        self.belief_state = np.zeros((self.n_zones, 4), dtype=float)
        self.belief_state[:, 3] = 0.5
        self.belief_cov = np.tile(np.eye(4, dtype=float)[None, :, :] * 0.05, (self.n_zones, 1, 1))
        self.state_mat_a = np.diag([
            self.filter_params.ev_res_decay,
            self.filter_params.bdl_queue_decay,
            self.filter_params.idl_pressure_decay,
            self.filter_params.headroom_decay,
        ])
        self.obs_mat_c = np.array([
            [0.85, 0.00, 0.00,  0.00],
            [0.00, 0.55, 0.45,  0.00],
            [0.00, 1.00, 0.00,  0.00],
            [0.45, 0.25, 0.15, -0.35],
            [0.00, 0.00, 0.00,  0.90],
        ], dtype=float)
        self.proc_cov_q = np.eye(4, dtype=float) * self.filter_params.process_noise_var
        self.obs_cov_r = np.eye(5, dtype=float) * self.filter_params.obs_noise_var

    def update_belief(
        self, noisy_obs_norm: np.ndarray, prev_action_norm: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """执行单拍因果卡尔曼预测-更新递推，返回全区归一化信念状态 (Z, 4)。"""
        eye4 = np.eye(4, dtype=float)
        for z in range(self.n_zones):
            x_pred = self.state_mat_a @ self.belief_state[z]
            if prev_action_norm is not None:
                u_prev = prev_action_norm[z]  # [p_ev/P_max, s/S_max, mig/S_max, vfc/S_max]
                x_pred[0] = np.clip(x_pred[0] - 0.55 * u_prev[0], 0.0, 2.5)
                x_pred[1] = np.clip(x_pred[1] - 0.45 * u_prev[1] - 0.35 * u_prev[3], 0.0, 2.5)
                x_pred[2] = np.clip(x_pred[2] - 0.40 * u_prev[1] - 0.65 * u_prev[2] - 0.35 * u_prev[3], 0.0, 2.0)
                x_pred[3] = np.clip(x_pred[3] - 0.25 * u_prev[0] - 0.20 * u_prev[1] - 0.10 * u_prev[3] + 0.20, 0.0, 1.5)
            cov_pred = self.state_mat_a @ self.belief_cov[z] @ self.state_mat_a.T + self.proc_cov_q
            innov_cov = self.obs_mat_c @ cov_pred @ self.obs_mat_c.T + self.obs_cov_r
            kalman_gain = cov_pred @ self.obs_mat_c.T @ np.linalg.inv(innov_cov)
            innovation = noisy_obs_norm[z] - self.obs_mat_c @ x_pred
            self.belief_state[z] = np.clip(x_pred + kalman_gain @ innovation, 0.0, 3.0)
            self.belief_cov[z] = (eye4 - kalman_gain @ self.obs_mat_c) @ cov_pred
        return self.belief_state.copy()
