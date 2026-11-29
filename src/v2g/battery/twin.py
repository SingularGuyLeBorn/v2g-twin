"""电池孪生：ECM 推进、EKF 状态估计与老化记账。

最小闭环只估计 SOC 和极化电压；SOH 由老化模型推进，作为 PINN 观测器的
占位实现。所有函数都是纯函数，状态由调用方保存。

单一来源约定：
- 额定能量只来自 ``ev.e_nom_kwh``；
- 老化价格只由 ``aging_rate`` 产生，其他模块不得重复写 ``V_loss * k_b``。
"""

import math

from typing import Optional

import numpy as np

from ..core.model import AgingParams, BatteryParams, DT_H, EVSpec, EVState, TwinState


def rc_coeff(params: BatteryParams) -> float:
    """一步 RC1 极化衰减系数 a = exp(-dt / (Rp Cp))，dt 用秒。"""
    return math.exp(-DT_H * 3600.0 / (params.rp_ohm * params.cp_f))


def rc2_coeff(params: BatteryParams, rp2_eff: Optional[float] = None) -> float:
    """一步 RC2 慢扩散衰减系数 a2 = exp(-dt / (Rp2 Cp2))，dt 用秒。"""
    rp2 = params.rp2_ohm if rp2_eff is None else float(rp2_eff)
    return math.exp(-DT_H * 3600.0 / max(1e-6, rp2 * params.cp2_f))


def effective_resistances(h: float, t_core_c: float, params: BatteryParams,
                          r_cell_mult: float = 1.0):
    """老化、核心温度与电芯出厂离散度耦合的动态内阻 [Lin 2014; Baumhofer 2014; Carelli & Bessler 2022]。

    随着 SOH ``h`` 下降（SEI 增厚与孔隙堵塞）以及核心温度 ``t_core_c`` 降低，
    欧姆内阻与两支路极化内阻同步增大，并叠加个体离散倍率 ``r_cell_mult``。返回 ``(r0_eff, rp1_eff, rp2_eff)``。
    """
    aging_loss = max(0.0, 1.0 - float(h))
    dtemp = float(np.clip(25.0 - float(t_core_c), -40.0, 40.0))
    t_factor = float(np.clip(math.exp(params.r_temp_beta * dtemp), 0.40, 3.0))
    t_factor_p = float(np.clip(math.exp(0.6 * params.r_temp_beta * dtemp), 0.50, 2.5))
    rm = max(0.5, float(r_cell_mult))
    r0_eff = params.r0_ohm * rm * (1.0 + params.r_age_alpha * aging_loss) * t_factor
    rp1_eff = params.rp_ohm * rm * (1.0 + 0.5 * params.r_age_alpha * aging_loss) * t_factor_p
    rp2_eff = params.rp2_ohm * rm * (1.0 + 0.8 * params.r_age_alpha * aging_loss) * t_factor
    return float(r0_eff), float(rp1_eff), float(rp2_eff)


def voltage_power_limit(z_hat: float, r0_eff: float, v_rc_tot: float,
                        v_hys: float, p_max_kw: float, params: BatteryParams):
    """由动态内阻与端电压安全窗 [u_min_v, u_max_v] 推导非对称充/放电功率上限。"""
    ocv = params.ocv(z_hat) + float(v_hys) - float(v_rc_tot)
    r0 = max(1e-4, float(r0_eff))
    i_chg_max = max(0.0, (params.u_max_v - ocv) / r0)
    i_dis_max = max(0.0, (ocv - params.u_min_v) / r0)
    p_chg_max = min(float(p_max_kw), (params.v_nom_v * i_chg_max) / (1000.0 * params.eta_c))
    p_dis_max = min(float(p_max_kw), (params.eta_d * params.v_nom_v * i_dis_max) / 1000.0)
    return float(max(0.0, p_chg_max)), float(max(0.0, p_dis_max))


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
    """一步 1RC ECM 推进。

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


def predict_dynamic(e_nom_kwh: float, z: float, v_rc1: float, v_rc2: float,
                    s_hys: float, p_ac: float, h: float, t_core_c: float,
                    params: BatteryParams, r0_override: Optional[float] = None,
                    r_cell_mult: float = 1.0):
    """一步 B5 2RC + 单状态 OCV 迟滞 + 老化/温变耦合动态 ECM 推进 [Plett 2004]。

    返回 ``(z_next, v_rc1_next, v_rc2_next, s_hys_next, u_pred, p_dc, delta_e, i_a, r0_eff, rp1_eff, rp2_eff)``。
    """
    p_dc = dc_power(p_ac, params)
    delta_e = p_dc * DT_H
    q_avail = max(1e-6, e_nom_kwh * h)
    z_next = z + delta_e / q_avail
    i_a = pack_current(p_dc, params)
    r0_eff, rp1_eff, rp2_eff = effective_resistances(h, t_core_c, params, r_cell_mult=r_cell_mult)
    if r0_override is not None:
        r0_eff = float(r0_override)
    a1 = math.exp(-DT_H * 3600.0 / max(1e-6, rp1_eff * params.cp_f))
    a2 = rc2_coeff(params, rp2_eff)
    v_rc1_next = a1 * v_rc1 + (1.0 - a1) * rp1_eff * i_a
    v_rc2_next = a2 * v_rc2 + (1.0 - a2) * rp2_eff * i_a

    # Plett (2004) One-State Hysteresis: 充电(i_a < 0)趋向 +1，放电(i_a > 0)趋向 -1
    if abs(i_a) > 1e-3:
        sgn = 1.0 if i_a < 0.0 else -1.0
        ah_step = abs(i_a) * DT_H * 3600.0
        decay = math.exp(-params.hys_kappa * ah_step)
        s_hys_next = float(np.clip(decay * s_hys + (1.0 - decay) * sgn, -1.0, 1.0))
    else:
        s_hys_next = float(s_hys)
    v_hys = params.hys_max_v * s_hys_next
    u_pred = params.ocv(z_next) + v_hys - v_rc1_next - v_rc2_next - r0_eff * i_a
    return (
        z_next, v_rc1_next, v_rc2_next, s_hys_next,
        u_pred, p_dc, delta_e, i_a, r0_eff, rp1_eff, rp2_eff,
    )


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
                dt_h: float = DT_H, temp_c: float = 25.0,
                crate: float = 0.14, dod: float = 0.25,
                nonlinear: bool = False, params: Optional[BatteryParams] = None):
    """一步 SOH 损伤（百分点）和对应的老化价格（元/kWh，电池侧）。

    ``nonlinear=True`` 时启用 倍率（C-rate）与半周期放电深度（DOD）非线性应力因子。
    """
    a_b, k_b, c_deg = aging_rate(z, aging, temp_c)
    if nonlinear:
        p_ref = params or BatteryParams()
        c_factor = (max(float(crate), 0.05) / 0.14) ** p_ref.crate_exp
        d_factor = (max(float(dod), 0.08) / 0.25) ** p_ref.dod_exp
        stress = min(3.0, c_factor * d_factor)
        k_b = k_b * stress
        c_deg = aging.v_loss_yuan_per_pct * k_b
    dmg = a_b * dt_h + k_b * abs(delta_e_abs)
    return dmg, c_deg


def initial_states(ev: EVSpec, rng: np.random.RandomState, temp_c: float = 25.0,
                   params: Optional[BatteryParams] = None):
    """初始化真实状态和带小误差的估计状态（保持基础 RNG 序列兼容）。"""
    p_ref = params or BatteryParams()
    r0_true, _, _ = effective_resistances(ev.h0, temp_c, p_ref)
    sei_init = 1.0 + max(0.0, 1.0 - ev.h0) * 1.5
    state = EVState(
        z=ev.z0, v_rc=0.0, h=ev.h0, temp_c=temp_c, t_core_c=temp_c, dod_acc=0.0,
        v_rc2=0.0, s_hys=0.0, r0_eff=r0_true, latent_dmg_pct=0.0, sei_rel=sei_init,
    )
    z_hat = float(np.clip(ev.z0 + rng.normal(0.0, 0.01), 0.0, 1.0))
    twin = TwinState(
        z_hat=z_hat, v_rc_hat=0.0, cov=np.diag([1e-4, 1e-2]),
        v_rc2_hat=0.0, s_hys_hat=0.0, r0_hat=float(np.clip(p_ref.r0_ohm, 0.02, 0.30)),
        h_cap_hat=float(ev.h0),
        cov3=np.diag([1e-4, 1e-2, 1e-2]), theta_cov=np.diag([6e-4, 2e-4]),
    )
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
              thermal: bool = False, ambient_c: Optional[float] = None,
              two_node_thermal: bool = False,
              nonlinear_aging: bool = False,
              dynamic_ecm: bool = False,
              latent_aging: bool = False):
    """推进真实电池状态并生成带噪声的端电压量测。

    - ``thermal=True`` 时启用单节点或双节点（Core–Surface，``two_node_thermal=True``）热模型；
    - ``nonlinear_aging=True`` 时启用 C-rate / 半周期 DOD 非线性应力因子；
    - ``dynamic_ecm=True`` 时启用 B5 2RC 扩散弛豫 + OCV 单状态迟滞 + 老化/温变耦合内阻；
    - ``latent_aging=True`` 时启用 B5 潜伏析锂/SEI 孔隙反馈与剥离延迟释放池；
    - 返回 ``(new_state, u_meas, p_dc, delta_e, dmg, c_deg)``。
    """
    # 读取个体离散倍率（Baumhofer 离散度注入；getattr 兜底兼容旧状态对象）
    t_surf = float(getattr(state, "temp_c", temp_c))
    t_core = float(getattr(state, "t_core_c", t_surf))
    k_mult = float(getattr(state, "k_aging_mult", 1.0))
    lat_mult = float(getattr(state, "latent_mult", 1.0))
    r_mult = float(getattr(state, "r_cell_mult", 1.0))
    ea_mult = float(getattr(state, "ea_temp_mult", 1.0))
    proc_cv = float(getattr(state, "aging_noise_cv", 0.0))
    if dynamic_ecm:
        (
            z_next, v_rc_next, v_rc2_next, s_hys_next,
            u_pred, p_dc, _, i_a, r0_eff, rp1_eff, rp2_eff,
        ) = predict_dynamic(
            ev.e_nom_kwh, state.z, state.v_rc,
            float(getattr(state, "v_rc2", 0.0)),
            float(getattr(state, "s_hys", 0.0)),
            p_ac, state.h, t_core, params, r_cell_mult=r_mult,
        )
        r_heat = max(params.thermal_r_ohm * r_mult, r0_eff + rp1_eff + rp2_eff)
    else:
        z_next, v_rc_next, u_pred, p_dc, _, i_a = predict(
            ev.e_nom_kwh, state.z, state.v_rc, p_ac, state.h, params
        )
        v_rc2_next = float(getattr(state, "v_rc2", 0.0))
        s_hys_next = float(getattr(state, "s_hys", 0.0))
        r0_eff = params.r0_ohm
        r_heat = params.thermal_r_ohm

    # --- 热模型：I²R 产热 → 核心/表面/环境三级传热 ---
    if thermal:
        amb = temp_c if ambient_c is None else ambient_c
        heat_w = i_a * i_a * r_heat
        dt_s = DT_H * 3600.0
        if two_node_thermal:
            # 用 15 步（每步 60s）显式子步积分避免 15min 步长下小热容数值振荡
            n_sub = 15
            sub_dt = dt_s / n_sub
            tc, ts = t_core, t_surf
            for _ in range(n_sub):
                q_cs = (tc - ts) / max(1e-6, params.r_core_surf_k_per_w)
                cool_w = params.thermal_h_w_per_k * (ts - amb)
                tc = float(np.clip(tc + ((heat_w - q_cs) * sub_dt / params.c_core_j_per_k), 5.0, 85.0))
                ts = float(np.clip(ts + ((q_cs - cool_w) * sub_dt / params.c_surf_j_per_k), 5.0, 80.0))
            t_core_next = tc
            t_next = ts
            aging_temp = 0.5 * (t_core + t_core_next)
        else:
            cool_w = params.thermal_h_w_per_k * (t_surf - amb)
            t_next = float(np.clip(
                t_surf + ((heat_w - cool_w) * dt_s / params.thermal_c_j_per_k),
                5.0, 80.0,
            ))
            t_core_next = t_next
            aging_temp = 0.5 * (t_surf + t_next)
    else:
        t_next = t_surf
        t_core_next = t_core
        aging_temp = temp_c
    # --- 损伤记账：SOC 越界裁剪后，按"实际接纳的能量"而非请求值计损 ---
    z_clip = float(np.clip(z_next, 0.0, 1.0))
    delta_e = (z_clip - state.z) * ev.e_nom_kwh * state.h
    dz_abs = abs(z_clip - state.z)
    dod_acc_next = float(getattr(state, "dod_acc", 0.0)) + dz_abs
    crate = abs(p_dc) / max(1e-6, ev.e_nom_kwh * state.h)
    z_mid = 0.5 * (state.z + z_clip)
    aging_eff = aging if abs(ea_mult - 1.0) < 1e-12 else AgingParams(
        a_low=aging.a_low, a_mid=aging.a_mid, a_high=aging.a_high,
        k_low=aging.k_low, k_mid=aging.k_mid, k_high=aging.k_high,
        v_loss_yuan_per_pct=aging.v_loss_yuan_per_pct,
        temp_coeff_per_c=aging.temp_coeff_per_c * ea_mult,
    )
    dmg_raw, c_deg = damage_step(
        z_mid,
        delta_e,
        aging_eff,
        DT_H,
        aging_temp,
        crate=crate,
        dod=max(0.08, min(0.85, dod_acc_next)),
        nonlinear=nonlinear_aging,
        params=params,
    )
    # 个体老化倍率与微步过程噪声（对数正态，均值保持无偏）
    if abs(k_mult - 1.0) > 1e-12:
        dmg_raw *= k_mult
        c_deg *= k_mult
    if proc_cv > 0.0:
        proc_mult = float(np.clip(
            math.exp(-0.5 * (proc_cv ** 2) + rng.normal(0.0, proc_cv)),
            0.45, 1.90,
        ))
        dmg_raw *= proc_mult
    sei_rel_cur = float(getattr(state, "sei_rel", 1.0))
    latent_cur = float(getattr(state, "latent_dmg_pct", 0.0))
    # --- 潜伏析锂池：应力先入池，静置期按 tau_lat 逐渐显化为永久损失 ---
    # 物理依据：快充/高 SOC/低温析出的锂并非全部立即失活，部分在后续
    # 静置中才剥离暴露（Yang 2018; Ko 2019），因此静置损伤显著高于无延迟模型。
    if latent_aging:
        sei_mult = 1.0 + params.sei_pore_feedback * max(0.0, sei_rel_cur - 1.0)
        dmg_eff = dmg_raw * sei_mult
        c_deg = c_deg * sei_mult
        # 应力门控：高荷电充电、大倍率、过冷/过热都会提高入池比例
        stress_gate = 0.0
        if delta_e > 0.0:
            stress_gate += 0.60 * max(0.0, (z_mid - 0.55) / 0.35)
            stress_gate += 0.50 * max(0.0, (crate - 0.12) / 0.25)
        stress_gate += 0.40 * max(0.0, (15.0 - aging_temp) / 15.0)
        stress_gate += 0.30 * max(0.0, (aging_temp - 35.0) / 15.0)
        f_lat = min(0.78, params.latent_frac * lat_mult * min(1.8, 0.40 + stress_gate))
        dmg_imm = (1.0 - f_lat) * dmg_eff          # 立即显化部分
        latent_pool = latent_cur + f_lat * dmg_eff  # 入池部分
        rel_coeff = 1.0 - math.exp(-DT_H / max(1e-3, params.latent_tau_h))
        dmg_rel = rel_coeff * latent_pool           # 本步从池中显化的部分
        latent_next = max(0.0, latent_pool - dmg_rel)
        dmg = dmg_imm + dmg_rel
        sei_rel_next = sei_rel_cur + 0.15 * dmg
    else:
        dmg = dmg_raw
        latent_next = latent_cur
        sei_rel_next = sei_rel_cur

    h_next = max(0.0, state.h - dmg / 100.0)
    u_meas = u_pred + rng.normal(0.0, sigma_v)
    new_state = EVState(
        z=z_clip,
        v_rc=v_rc_next,
        h=h_next,
        damage_pct=state.damage_pct + dmg,
        temp_c=t_next,
        t_core_c=t_core_next,
        dod_acc=dod_acc_next,
        v_rc2=v_rc2_next,
        s_hys=s_hys_next,
        r0_eff=r0_eff,
        latent_dmg_pct=latent_next,
        sei_rel=sei_rel_next,
        k_aging_mult=k_mult,
        latent_mult=lat_mult,
        r_cell_mult=r_mult,
        ea_temp_mult=ea_mult,
        aging_noise_cv=proc_cv,
    )
    return new_state, u_meas, p_dc, delta_e, dmg, c_deg


def ekf_step(ev: EVSpec, twin: TwinState, p_ac: float, h_est: float,
             u_meas: float, params: BatteryParams,
             r_var: float = 0.25) -> TwinState:
    """一步扩展卡尔曼滤波（1RC 基线）。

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
        v_rc2_hat=float(getattr(twin, "v_rc2_hat", 0.0)),
        s_hys_hat=float(getattr(twin, "s_hys_hat", 0.0)),
        r0_hat=float(getattr(twin, "r0_hat", params.r0_ohm)),
        h_cap_hat=float(getattr(twin, "h_cap_hat", 0.95)),
        cov3=getattr(twin, "cov3", np.diag([1e-4, 1e-2, 1e-2])),
        theta_cov=getattr(twin, "theta_cov", np.diag([6e-4, 2e-4])),
    )


def dual_ekf_step(ev: EVSpec, twin: TwinState, p_ac: float, h_prior: float,
                  u_meas: float, params: BatteryParams,
                  r_var: float = 0.25, t_core_est: float = 25.0) -> TwinState:
    """B5 双扩展卡尔曼滤波 Dual-EKF（状态 [z, v_rc1, v_rc2] + 参数 [r0, h_cap] 共估计）[Plett 2004/2005]。"""
    h_cap_cur = float(getattr(twin, "h_cap_hat", float(h_prior)))
    r0_cur = float(getattr(twin, "r0_hat", params.r0_ohm))
    v_rc2_cur = float(getattr(twin, "v_rc2_hat", 0.0))
    s_hys_cur = float(getattr(twin, "s_hys_hat", 0.0))
    cov3_cur = getattr(twin, "cov3", np.diag([1e-4, 1e-2, 1e-2]))
    theta_cov_cur = getattr(twin, "theta_cov", np.diag([6e-4, 2e-4]))

    h_eff = float(np.clip(0.85 * h_cap_cur + 0.15 * float(h_prior), 0.50, 1.0))
    (
        z_pred, v_rc1_pred, v_rc2_pred, s_hys_next,
        u_pred, _, delta_e, i_a, r0_used, rp1_eff, rp2_eff,
    ) = predict_dynamic(
        ev.e_nom_kwh, twin.z_hat, twin.v_rc_hat, v_rc2_cur,
        s_hys_cur, p_ac, h_eff, t_core_est, params, r0_override=r0_cur,
    )
    a1 = math.exp(-DT_H * 3600.0 / max(1e-6, rp1_eff * params.cp_f))
    a2 = rc2_coeff(params, rp2_eff)

    # 1) 状态滤波器：x = [z, v_rc1, v_rc2]
    #    量测方程 u = OCV(z) + v_hys - v_rc1 - v_rc2 - R0·I，
    #    对 x 的雅可比为 [dOCV/dz, -1, -1]；协方差用 Joseph 形式保持正定。
    f_x = np.diag([1.0, a1, a2])
    h_x = np.array([[params.docv_dz, -1.0, -1.0]])
    q_x = np.diag([2e-7, 1e-4, 2e-4])
    p_x_pred = f_x @ cov3_cur @ f_x.T + q_x
    s_x = float((h_x @ p_x_pred @ h_x.T + r_var)[0, 0])
    k_x = (p_x_pred @ h_x.T) / max(1e-9, s_x)
    innov = float(u_meas - u_pred)
    x_pred = np.array([z_pred, v_rc1_pred, v_rc2_pred])
    x_new = x_pred + (k_x * innov).ravel()
    eye3 = np.eye(3)
    kh3 = k_x @ h_x
    p_x_new = (eye3 - kh3) @ p_x_pred @ (eye3 - kh3).T + (k_x @ k_x.T) * r_var

    # 2) 参数滤波器：theta = [r0_hat, h_cap_hat]
    #    利用解析灵敏度把同一电压新息分配给参数估计：
    #    ∂u/∂R0 = -I（欧姆压降），∂u/∂h 经 OCV 斜率与容量缩放传导。
    #    这是"盲识别弱电芯"的机理：内阻偏高的电芯会在端电压上留下系统性新息。
    du_dr0 = -float(i_a)
    du_dh = params.docv_dz * (-float(delta_e) / max(1e-6, ev.e_nom_kwh * (h_eff ** 2)))
    h_theta = np.array([[du_dr0, du_dh]])
    q_theta = np.diag([1.2e-5, 5e-7])
    p_t_pred = theta_cov_cur + q_theta
    r_theta = float(r_var + 0.25 + (h_x @ p_x_pred @ h_x.T)[0, 0])
    s_t = float((h_theta @ p_t_pred @ h_theta.T + r_theta)[0, 0])
    k_t = (p_t_pred @ h_theta.T) / max(1e-9, s_t)
    theta_new = np.array([r0_used, h_eff]) + (k_t * innov).ravel()
    eye2 = np.eye(2)
    kt_h = k_t @ h_theta
    p_t_new = (eye2 - kt_h) @ p_t_pred @ (eye2 - kt_h).T + (k_t @ k_t.T) * r_theta

    # 参数物理域截断 + 容量估计向先验小幅回拉（防漂移）
    r0_hat_new = float(np.clip(theta_new[0], 0.02, 0.35))
    h_cap_new = float(np.clip(0.92 * theta_new[1] + 0.08 * float(h_prior), 0.50, 1.0))

    return TwinState(
        z_hat=float(np.clip(x_new[0], 0.0, 1.0)),
        v_rc_hat=float(x_new[1]),
        cov=twin.cov,
        p_prev=p_ac,
        v_rc2_hat=float(x_new[2]),
        s_hys_hat=float(s_hys_next),
        r0_hat=r0_hat_new,
        h_cap_hat=h_cap_new,
        cov3=p_x_new,
        theta_cov=p_t_new,
    )


def energy_kwh(ev: EVSpec, z: float, h: float) -> float:
    """当前储能，kWh。"""
    return ev.e_nom_kwh * h * z


def target_energy_kwh(ev: EVSpec, h: float) -> float:
    """离站目标储能，kWh。"""
    return ev.e_nom_kwh * h * ev.target
