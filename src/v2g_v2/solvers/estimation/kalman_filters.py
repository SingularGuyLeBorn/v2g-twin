"""P1 卡尔曼族求解器：EKF（1RC）、Dual-EKF（2RC+迟滞，状态与参数联合估计）、区域信念滤波器。

全部使用 Joseph 形式协方差更新保持正定。ECM 前向预测直接复用 problem 层的物理模型函数，
保证模型公式单一来源。滤波器消费外部量测（u_meas、p_ac）完成在线状态递推。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ...core.timebase import DT_15MIN_HOURS
from ...core.units import SECONDS_PER_HOUR
from ...problem.battery.battery_spec import BatteryElectricalSpec, EVBatteryUnitSpec
from ...problem.battery.electro_thermal_dynamics import (
    compute_rc1_decay,
    compute_rc2_decay,
    predict_ecm_1rc,
    predict_ecm_2rc_hysteresis,
)


@dataclass
class KalmanTwinState:
    """车端滤波器状态与协方差（同时支持 EKF 与 Dual-EKF）。"""

    z_hat: float                       # SOC 估计
    v_rc1_hat: float = 0.0             # 一阶极化电压估计（V）
    cov: np.ndarray = field(default_factory=lambda: np.eye(2) * 1e-3)  # EKF 2x2 协方差
    v_rc2_hat: float = 0.0             # 二阶扩散电压估计（V）
    s_hys_hat: float = 0.0             # 迟滞状态估计
    r0_hat_ohm: float = 0.05           # 参数滤波器的欧姆内阻估计（Ω）
    h_cap_hat: float = 0.95            # 参数滤波器的有效容量（SOH）估计
    cov3: np.ndarray = field(default_factory=lambda: np.diag([1e-4, 1e-2, 1e-2]))   # 2RC 状态 3x3 协方差
    theta_cov: np.ndarray = field(default_factory=lambda: np.diag([2e-4, 2e-4]))    # 参数 2x2 协方差


@dataclass(frozen=True)
class KalmanNoiseSpec:
    """卡尔曼噪声与物理域截断参数（均为滤波器调参，属 压力测试假设/工程整定）。"""

    r_var_v2: float = 0.25                              # 端电压量测噪声方差（V²）[文献典型值: 对应 sigma_v=0.5 V]
    ekf_q_diag: tuple = (1e-8, 1e-4)                    # EKF 过程噪声对角 [工程整定]
    dual_q_state_diag: tuple = (2e-7, 1e-4, 2e-4)       # Dual-EKF 状态过程噪声对角 [工程整定]
    dual_q_theta_diag: tuple = (1.2e-5, 5e-7)           # Dual-EKF 参数过程噪声对角 [工程整定]
    theta_extra_r_var: float = 0.25                     # 参数滤波器额外量测方差 [工程整定]
    h_eff_blend_cap: float = 0.85                       # 有效容量先验融合：自身权重 [工程整定]
    h_pull_cap: float = 0.92                            # 参数更新后向先验回拉：自身权重 [工程整定]
    h_min: float = 0.50                                 # SOH 物理下限 [压力测试假设]
    r0_min_ohm: float = 0.02                            # R0 估计下限 [压力测试假设]
    r0_max_ohm: float = 0.35                            # R0 估计上限 [压力测试假设]
    init_z_sigma: float = 0.01                          # 初始 SOC 估计误差标准差 [压力测试假设]
    init_cov_ekf: tuple = (1e-4, 1e-2)
    init_cov3: tuple = (1e-4, 1e-2, 1e-2)
    init_theta_cov: tuple = (6e-4, 2e-4)


def initial_kalman_twin_state(
    unit: EVBatteryUnitSpec,
    rng: object,
    electrical_spec: Optional[BatteryElectricalSpec] = None,
    noise: Optional[KalmanNoiseSpec] = None,
) -> KalmanTwinState:
    """初始化带小误差的滤波器状态（RNG 消耗序列与 v1 一致）。"""
    e = electrical_spec or BatteryElectricalSpec()
    n = noise or KalmanNoiseSpec()
    z_hat = float(np.clip(unit.z0 + rng.normal(0.0, n.init_z_sigma), 0.0, 1.0))
    return KalmanTwinState(
        z_hat=z_hat,
        v_rc1_hat=0.0,
        cov=np.diag(list(n.init_cov_ekf)),
        r0_hat_ohm=float(np.clip(e.r0_ohm, n.r0_min_ohm, 0.30)),
        h_cap_hat=float(unit.h0),
        cov3=np.diag(list(n.init_cov3)),
        theta_cov=np.diag(list(n.init_theta_cov)),
    )


def ekf_step(
    unit: EVBatteryUnitSpec,
    twin: KalmanTwinState,
    p_ac_kw: float,
    h_est: float,
    u_meas_v: float,
    electrical_spec: BatteryElectricalSpec,
    noise: Optional[KalmanNoiseSpec] = None,
    dt_hours: float = DT_15MIN_HOURS,
) -> KalmanTwinState:
    """一步 EKF（1RC），状态 x=[z, v_rc1]，量测为端电压。"""
    n = noise or KalmanNoiseSpec()
    r_var = n.r_var_v2
    a = compute_rc1_decay(electrical_spec, dt_hours)
    z_pred, v_pred, u_pred, _, _, _ = predict_ecm_1rc(
        unit.e_nom_kwh, twin.z_hat, twin.v_rc1_hat, p_ac_kw, h_est, electrical_spec, dt_hours
    )
    f_mat = np.array([[1.0, 0.0], [0.0, a]])
    h_mat = np.array([[electrical_spec.docv_dz, -1.0]])
    w_cov = np.diag(list(n.ekf_q_diag))
    p_pred = f_mat @ twin.cov @ f_mat.T + w_cov
    s_mat = h_mat @ p_pred @ h_mat.T + r_var
    k_gain = p_pred @ h_mat.T / s_mat
    x_new = np.array([z_pred, v_pred]) + (k_gain * (u_meas_v - u_pred)).ravel()
    eye = np.eye(2)
    kh = k_gain @ h_mat
    p_new = (eye - kh) @ p_pred @ (eye - kh).T + k_gain * r_var * k_gain.T
    return KalmanTwinState(
        z_hat=float(np.clip(x_new[0], 0.0, 1.0)), v_rc1_hat=float(x_new[1]), cov=p_new,
        v_rc2_hat=twin.v_rc2_hat, s_hys_hat=twin.s_hys_hat,
        r0_hat_ohm=twin.r0_hat_ohm, h_cap_hat=twin.h_cap_hat,
        cov3=twin.cov3, theta_cov=twin.theta_cov,
    )


def dual_ekf_step(
    unit: EVBatteryUnitSpec,
    twin: KalmanTwinState,
    p_ac_kw: float,
    h_prior: float,
    u_meas_v: float,
    electrical_spec: BatteryElectricalSpec,
    noise: Optional[KalmanNoiseSpec] = None,
    t_core_est_c: float = 25.0,
    dt_hours: float = DT_15MIN_HOURS,
) -> KalmanTwinState:
    """Dual-EKF（Plett 2004/2005）：状态 [z, v_rc1, v_rc2] 与参数 [r0, h_cap] 联合估计。"""
    n = noise or KalmanNoiseSpec()
    r_var = n.r_var_v2
    h_eff = float(np.clip(
        n.h_eff_blend_cap * twin.h_cap_hat + (1.0 - n.h_eff_blend_cap) * float(h_prior), n.h_min, 1.0))
    (z_pred, v1_pred, v2_pred, s_next, u_pred, _, delta_e, i_a, r0_used, rp1_eff, rp2_eff) = \
        predict_ecm_2rc_hysteresis(
            unit.e_nom_kwh, twin.z_hat, twin.v_rc1_hat, twin.v_rc2_hat, twin.s_hys_hat,
            p_ac_kw, h_eff, t_core_est_c, electrical_spec, dt_hours,
            r0_override_ohm=twin.r0_hat_ohm,
        )
    a1 = compute_rc1_decay(electrical_spec, dt_hours, rp1_eff)
    a2 = compute_rc2_decay(electrical_spec, dt_hours, rp2_eff)

    # 1) 状态滤波器
    f_x = np.diag([1.0, a1, a2])
    h_x = np.array([[electrical_spec.docv_dz, -1.0, -1.0]])
    q_x = np.diag(list(n.dual_q_state_diag))
    p_x_pred = f_x @ twin.cov3 @ f_x.T + q_x
    s_x = float((h_x @ p_x_pred @ h_x.T + r_var)[0, 0])
    k_x = (p_x_pred @ h_x.T) / max(1e-9, s_x)
    innov = float(u_meas_v - u_pred)
    x_new = np.array([z_pred, v1_pred, v2_pred]) + (k_x * innov).ravel()
    eye3 = np.eye(3)
    kh3 = k_x @ h_x
    p_x_new = (eye3 - kh3) @ p_x_pred @ (eye3 - kh3).T + (k_x @ k_x.T) * r_var

    # 2) 参数滤波器 theta=[r0, h_cap]，解析灵敏度 du/dr0=-I，du/dh 经 OCV 斜率传导
    du_dr0 = -float(i_a)
    du_dh = electrical_spec.docv_dz * (-float(delta_e) / max(1e-6, unit.e_nom_kwh * (h_eff ** 2)))
    h_theta = np.array([[du_dr0, du_dh]])
    q_theta = np.diag(list(n.dual_q_theta_diag))
    p_t_pred = twin.theta_cov + q_theta
    r_theta = float(r_var + n.theta_extra_r_var + (h_x @ p_x_pred @ h_x.T)[0, 0])
    s_t = float((h_theta @ p_t_pred @ h_theta.T + r_theta)[0, 0])
    k_t = (p_t_pred @ h_theta.T) / max(1e-9, s_t)
    theta_new = np.array([r0_used, h_eff]) + (k_t * innov).ravel()
    eye2 = np.eye(2)
    kt_h = k_t @ h_theta
    p_t_new = (eye2 - kt_h) @ p_t_pred @ (eye2 - kt_h).T + (k_t @ k_t.T) * r_theta

    r0_hat_new = float(np.clip(theta_new[0], n.r0_min_ohm, n.r0_max_ohm))
    h_cap_new = float(np.clip(
        n.h_pull_cap * theta_new[1] + (1.0 - n.h_pull_cap) * float(h_prior), n.h_min, 1.0))
    return KalmanTwinState(
        z_hat=float(np.clip(x_new[0], 0.0, 1.0)), v_rc1_hat=float(x_new[1]), cov=twin.cov,
        v_rc2_hat=float(x_new[2]), s_hys_hat=float(s_next),
        r0_hat_ohm=r0_hat_new, h_cap_hat=h_cap_new, cov3=p_x_new, theta_cov=p_t_new,
    )


@dataclass
class KalmanBeliefFilterParams:
    """区域 4 维潜状态卡尔曼信念滤波器的自回归与噪声参数（工程整定）。"""

    ev_res_decay: float = 0.85
    bdl_queue_decay: float = 0.90
    idl_pressure_decay: float = 0.45
    headroom_decay: float = 0.80
    process_noise_var: float = 0.015
    obs_noise_var: float = 0.025
    # 5x4 观测矩阵：由 5 维聚合量测映射到 4 维潜状态 [压力测试假设: 结构系数，需敏感性分析]
    obs_matrix: tuple = (
        (0.85, 0.00, 0.00, 0.00),
        (0.00, 0.55, 0.45, 0.00),
        (0.00, 1.00, 0.00, 0.00),
        (0.45, 0.25, 0.15, -0.35),
        (0.00, 0.00, 0.00, 0.90),
    )
    # 上一拍归一化动作对潜状态的反馈系数 [压力测试假设]
    action_feedback: tuple = (
        (0.55, 0.0, 0.0, 0.0),
        (0.0, 0.45, 0.0, 0.35),
        (0.0, 0.40, 0.65, 0.35),
        (0.25, 0.20, 0.0, 0.10),
    )
    headroom_recovery: float = 0.20


class ZEAKalmanBeliefFilter:
    """区域 4 维因果卡尔曼信念滤波器：由 5 维含噪聚合量测递推估计潜在运行状态。"""

    def __init__(self, n_zones: int, params: Optional[KalmanBeliefFilterParams] = None) -> None:
        self.n_zones = int(n_zones)
        self.filter_params = params or KalmanBeliefFilterParams()
        self.reset()

    def reset(self) -> None:
        p = self.filter_params
        self.belief_state = np.zeros((self.n_zones, 4))
        self.belief_state[:, 3] = 0.5
        self.belief_cov = np.tile(np.eye(4)[None] * 0.05, (self.n_zones, 1, 1))
        self.state_mat_a = np.diag([p.ev_res_decay, p.bdl_queue_decay, p.idl_pressure_decay, p.headroom_decay])
        self.obs_mat_c = np.array(p.obs_matrix, dtype=float)
        self.proc_cov_q = np.eye(4) * p.process_noise_var
        self.obs_cov_r = np.eye(5) * p.obs_noise_var

    def update_belief(self, noisy_obs_norm: np.ndarray, prev_action_norm: Optional[np.ndarray] = None) -> np.ndarray:
        """单拍因果预测-更新，返回 (Z, 4) 信念状态。"""
        eye4 = np.eye(4)
        for z in range(self.n_zones):
            x_pred = self.state_mat_a @ self.belief_state[z]
            if prev_action_norm is not None:
                u = prev_action_norm[z]
                x_pred[0] = np.clip(x_pred[0] - 0.55 * u[0], 0.0, 2.5)
                x_pred[1] = np.clip(x_pred[1] - 0.45 * u[1] - 0.35 * u[3], 0.0, 2.5)
                x_pred[2] = np.clip(x_pred[2] - 0.40 * u[1] - 0.65 * u[2] - 0.35 * u[3], 0.0, 2.0)
                x_pred[3] = np.clip(
                    x_pred[3] - 0.25 * u[0] - 0.20 * u[1] - 0.10 * u[3] + self.filter_params.headroom_recovery,
                    0.0, 1.5)
            cov_pred = self.state_mat_a @ self.belief_cov[z] @ self.state_mat_a.T + self.proc_cov_q
            innov_cov = self.obs_mat_c @ cov_pred @ self.obs_mat_c.T + self.obs_cov_r
            gain = cov_pred @ self.obs_mat_c.T @ np.linalg.inv(innov_cov)
            innovation = noisy_obs_norm[z] - self.obs_mat_c @ x_pred
            self.belief_state[z] = np.clip(x_pred + gain @ innovation, 0.0, 3.0)
            self.belief_cov[z] = (eye4 - gain @ self.obs_mat_c) @ cov_pred
        return self.belief_state.copy()
