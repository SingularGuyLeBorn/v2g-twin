"""电池孪生：ECM 推进、EKF 状态估计与老化记账。

最小闭环只估计 SOC 和极化电压；SOH 由老化模型推进，作为 PINN 观测器的
占位实现。所有函数都是纯函数，状态由调用方保存。

单一来源约定：
- 额定能量只来自 ``ev.e_nom_kwh``；
- 老化价格只由 ``aging_rate`` 产生，其他模块不得重复写 ``V_loss * k_b``。
"""

import math

import numpy as np

from .model import AgingParams, BatteryParams, DT_H, EVSpec, EVState, TwinState


def rc_coeff(params: BatteryParams) -> float:
    """一步 RC 衰减系数 a = exp(-dt / (Rp Cp))，dt 用秒。"""
    return math.exp(-DT_H * 3600.0 / (params.rp_ohm * params.cp_f))


def dc_power(p_ac: float, params: BatteryParams) -> float:
    """交流侧功率换算到电池直流侧，单位 kW。"""
    return params.eta_c * p_ac if p_ac >= 0.0 else p_ac / params.eta_d


def pack_current(p_dc: float, params: BatteryParams) -> float:
    """用额定电压近似电池电流，单位 A。

    符号约定与文档一致：``I > 0`` 表示放电，``I < 0`` 表示充电。
    """
    return -p_dc * 1000.0 / params.v_nom_v


def predict(e_nom_kwh: float, z: float, v_rc: float, p_ac: float, h: float,
            params: BatteryParams):
    """一步 ECM 推进。

    返回 ``(z_next, v_rc_next, u_pred, p_dc, delta_e, i_a)``：
    ``delta_e`` 是电池侧能量变化，充电为正、放电为负，单位 kWh。
    """
    p_dc = dc_power(p_ac, params)
    delta_e = p_dc * DT_H
    q_avail = e_nom_kwh * h
    z_next = z + delta_e / q_avail
    i_a = pack_current(p_dc, params)
    a = rc_coeff(params)
    v_rc_next = a * v_rc + (1.0 - a) * params.rp_ohm * i_a
    u_pred = params.ocv(z_next) - v_rc_next - params.r0_ohm * i_a
    return z_next, v_rc_next, u_pred, p_dc, delta_e, i_a


def aging_bin(z: float) -> str:
    """按 SOC 粗分档；最小闭环只用低/中/高三档。"""
    if z < 0.3:
        return "low"
    if z > 0.7:
        return "high"
    return "mid"


def aging_rate(z: float, aging: AgingParams, temp_c: float = 25.0):
    """返回 ``(a_b, k_b, c_deg)``，单位分别为百分点/h、百分点/kWh、元/kWh。

    这是全项目唯一的老化速率和老化价格公式；示例参数需用电芯试验标定。
    """
    bucket = aging_bin(z)
    if bucket == "low":
        a_b, k_b = aging.a_low, aging.k_low
    elif bucket == "high":
        a_b, k_b = aging.a_high, aging.k_high
    else:
        a_b, k_b = aging.a_mid, aging.k_mid
    f_t = math.exp(aging.temp_coeff_per_c * (temp_c - 25.0))
    a_b *= f_t
    k_b *= f_t
    c_deg = aging.v_loss_yuan_per_pct * k_b
    return a_b, k_b, c_deg


def marginal_aging_price(z: float, aging: AgingParams, temp_c: float = 25.0) -> float:
    """当前 SOC 下每 kWh 电池吞吐的老化价格，元/kWh。"""
    _, _, c_deg = aging_rate(z, aging, temp_c)
    return c_deg


def damage_step(z: float, delta_e_abs: float, aging: AgingParams,
                dt_h: float = DT_H, temp_c: float = 25.0):
    """一步 SOH 损伤（百分点）和对应的老化价格（元/kWh，电池侧）。"""
    a_b, k_b, c_deg = aging_rate(z, aging, temp_c)
    dmg = a_b * dt_h + k_b * abs(delta_e_abs)
    return dmg, c_deg


def initial_states(ev: EVSpec, rng: np.random.RandomState, temp_c: float = 25.0):
    """初始化真实状态和带小误差的估计状态。"""
    state = EVState(z=ev.z0, v_rc=0.0, h=ev.h0, temp_c=temp_c)
    z_hat = float(np.clip(ev.z0 + rng.normal(0.0, 0.01), 0.0, 1.0))
    twin = TwinState(z_hat=z_hat, v_rc_hat=0.0, cov=np.diag([1e-4, 1e-2]))
    return state, twin


def temperature_power_limit(params: BatteryParams, temp_c: float) -> float:
    """温度限功率系数：40 °C 开始线性降额，45 °C 归零。"""
    if temp_c <= params.t_derate_start_c:
        return 1.0
    if temp_c >= params.t_max_c:
        return 0.0
    return float(
        (params.t_max_c - temp_c)
        / (params.t_max_c - params.t_derate_start_c)
    )


def step_true(ev: EVSpec, state: EVState, p_ac: float, params: BatteryParams,
              aging: AgingParams, rng: np.random.RandomState,
              sigma_v: float = 0.5, temp_c: float = 25.0,
              thermal: bool = False, ambient_c: float = None):
    """推进真实电池状态并生成带噪声的端电压量测。

    ``thermal=True`` 时用集总热模型推进电芯温度，并用温度限功率；
    返回 ``(new_state, u_meas, p_dc, delta_e, dmg, c_deg)``。
    """
    z_next, v_rc_next, u_pred, p_dc, delta_e_req, i_a = predict(
        ev.e_nom_kwh, state.z, state.v_rc, p_ac, state.h, params
    )
    t_state = float(getattr(state, "temp_c", temp_c))
    if thermal:
        amb = temp_c if ambient_c is None else ambient_c
        heat_w = i_a * i_a * params.thermal_r_ohm
        cool_w = params.thermal_h_w_per_k * (t_state - amb)
        t_next = t_state + (
            (heat_w - cool_w) * DT_H * 3600.0 / params.thermal_c_j_per_k
        )
        t_next = float(np.clip(t_next, 5.0, 80.0))
        aging_temp = 0.5 * (t_state + t_next)
    else:
        t_next = t_state
        aging_temp = temp_c
    z_clip = float(np.clip(z_next, 0.0, 1.0))
    # 被 SOC 边界裁剪时，记账用实际接纳的能量，而不是请求吞吐。
    delta_e = (z_clip - state.z) * ev.e_nom_kwh * state.h
    dmg, c_deg = damage_step(0.5 * (state.z + z_clip), delta_e, aging,
                             DT_H, aging_temp)
    h_next = max(0.0, state.h - dmg / 100.0)
    u_meas = u_pred + rng.normal(0.0, sigma_v)
    new_state = EVState(
        z=z_clip,
        v_rc=v_rc_next,
        h=h_next,
        damage_pct=state.damage_pct + dmg,
        temp_c=t_next,
    )
    return new_state, u_meas, p_dc, delta_e, dmg, c_deg


def ekf_step(ev: EVSpec, twin: TwinState, p_ac: float, h_est: float,
             u_meas: float, params: BatteryParams,
             r_var: float = 0.25) -> TwinState:
    """一步扩展卡尔曼滤波。

    状态 ``x = [z, v_rc]``；量测是端电压。协方差用 Joseph 形式更新，
    避免数值上失去正定性。
    """
    a = rc_coeff(params)
    z_pred, v_rc_pred, u_pred, _, _, _ = predict(
        ev.e_nom_kwh, twin.z_hat, twin.v_rc_hat, p_ac, h_est, params
    )

    f_mat = np.array([[1.0, 0.0], [0.0, a]])
    h_mat = np.array([[params.docv_dz, -1.0]])
    w_cov = np.diag([1e-8, 1e-4])

    p_pred = f_mat @ twin.cov @ f_mat.T + w_cov
    s_mat = h_mat @ p_pred @ h_mat.T + r_var
    k_gain = p_pred @ h_mat.T / s_mat
    x_pred = np.array([z_pred, v_rc_pred])
    x_new = x_pred + (k_gain * (u_meas - u_pred)).ravel()

    eye = np.eye(2)
    kh = k_gain @ h_mat
    p_new = (eye - kh) @ p_pred @ (eye - kh).T + k_gain * r_var * k_gain.T

    return TwinState(
        z_hat=float(x_new[0]),
        v_rc_hat=float(x_new[1]),
        cov=p_new,
        p_prev=p_ac,
    )


def energy_kwh(ev: EVSpec, z: float, h: float) -> float:
    """当前储能，kWh。"""
    return ev.e_nom_kwh * h * z


def target_energy_kwh(ev: EVSpec, h: float) -> float:
    """离站目标储能，kWh。"""
    return ev.e_nom_kwh * h * ev.target
