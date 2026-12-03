"""P1 电池电–热–老化耦合动力学状态方程（全仓库单一物理来源）。

同时支持逐车（per_ev: 1RC 或 2RC+OCV 迟滞、等温/单节点/双节点 Core-Surface 15 子步热）
与区域聚合车队（aggregate: 向量化 (Z,) 1h 步长）两档保真度。
本模块输出无噪真实物理量；传感器噪声、延迟与丢包由 sensor_measurement_model 负责。
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional, Tuple

import numpy as np

from ...core.timebase import DT_15MIN_HOURS
from ...core.units import SECONDS_PER_HOUR, SOH_PCT_TO_FRAC, WATTS_PER_KW
from .battery_contracts import BatteryStateTrue, BatteryStepResult
from .battery_spec import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryFidelityConfig,
    BatteryThermalSpec,
    EVBatteryUnitSpec,
)
from .cycle_and_calendar_aging import (
    CalendarAgingLaw,
    apply_latent_plating_delay_pool,
    compute_aggregate_cycle_and_calendar_aging,
    compute_cycle_damage_step,
)


def compute_rc1_decay(
    electrical_spec: BatteryElectricalSpec,
    dt_hours: float = DT_15MIN_HOURS,
    rp1_eff_ohm: Optional[float] = None,
) -> float:
    """计算一阶快极化支路离散衰减系数 a1 = exp(-dt_s / (Rp1 * Cp1))。"""
    rp1 = electrical_spec.rp_ohm if rp1_eff_ohm is None else float(rp1_eff_ohm)
    return math.exp(-float(dt_hours) * SECONDS_PER_HOUR / max(1e-6, rp1 * electrical_spec.cp_f))


def compute_rc2_decay(
    electrical_spec: BatteryElectricalSpec,
    dt_hours: float = DT_15MIN_HOURS,
    rp2_eff_ohm: Optional[float] = None,
) -> float:
    """计算二阶慢扩散支路离散衰减系数 a2 = exp(-dt_s / (Rp2 * Cp2))。"""
    rp2 = electrical_spec.rp2_ohm if rp2_eff_ohm is None else float(rp2_eff_ohm)
    return math.exp(-float(dt_hours) * SECONDS_PER_HOUR / max(1e-6, rp2 * electrical_spec.cp2_f))


def compute_effective_resistances(
    soh: float,
    t_core_c: float,
    electrical_spec: BatteryElectricalSpec,
    r_cell_mult: float = 1.0,
) -> Tuple[float, float, float]:
    """计算老化、核心温度与个体离散度耦合的动态内阻 (r0_eff, rp1_eff, rp2_eff)，单位 Ω。"""
    aging_loss = max(0.0, 1.0 - float(soh))
    dtemp = float(
        np.clip(
            electrical_spec.r_ref_temp_c - float(t_core_c),
            -electrical_spec.r_temp_delta_clip_c,
            electrical_spec.r_temp_delta_clip_c,
        )
    )
    t_factor = float(
        np.clip(
            math.exp(electrical_spec.r_temp_beta * dtemp),
            electrical_spec.r_temp_factor_min,
            electrical_spec.r_temp_factor_max,
        )
    )
    t_factor_p = float(
        np.clip(
            math.exp(electrical_spec.rp1_temp_beta_ratio * electrical_spec.r_temp_beta * dtemp),
            electrical_spec.rp1_temp_factor_min,
            electrical_spec.rp1_temp_factor_max,
        )
    )
    rm = max(electrical_spec.r_cell_mult_min, float(r_cell_mult))
    r0_eff = electrical_spec.r0_ohm * rm * (1.0 + electrical_spec.r_age_alpha * aging_loss) * t_factor
    rp1_eff = (
        electrical_spec.rp_ohm
        * rm
        * (1.0 + electrical_spec.rp1_age_alpha_ratio * electrical_spec.r_age_alpha * aging_loss)
        * t_factor_p
    )
    rp2_eff = (
        electrical_spec.rp2_ohm
        * rm
        * (1.0 + electrical_spec.rp2_age_alpha_ratio * electrical_spec.r_age_alpha * aging_loss)
        * t_factor
    )
    return float(r0_eff), float(rp1_eff), float(rp2_eff)


def compute_voltage_power_limits(
    soc_est: float,
    r0_eff_ohm: float,
    v_rc_tot_v: float,
    v_hys_v: float,
    p_max_kw: float,
    electrical_spec: BatteryElectricalSpec,
) -> Tuple[float, float]:
    """由动态内阻与端电压安全窗 [u_min_v, u_max_v] 推导非对称充/放电交流功率上限（kW）。"""
    ocv_eff = float(electrical_spec.ocv(soc_est)) + float(v_hys_v) - float(v_rc_tot_v)
    r0 = max(1e-4, float(r0_eff_ohm))
    i_chg_max = max(0.0, (electrical_spec.u_max_v - ocv_eff) / r0)
    i_dis_max = max(0.0, (ocv_eff - electrical_spec.u_min_v) / r0)
    p_chg_max = min(
        float(p_max_kw),
        (electrical_spec.v_nom_v * i_chg_max) / (WATTS_PER_KW * electrical_spec.eta_c),
    )
    p_dis_max = min(
        float(p_max_kw),
        (electrical_spec.eta_d * electrical_spec.v_nom_v * i_dis_max) / WATTS_PER_KW,
    )
    return float(max(0.0, p_chg_max)), float(max(0.0, p_dis_max))


def compute_temperature_derate_factor(thermal_spec: BatteryThermalSpec, temp_c: float) -> float:
    """逐车温度限功率系数：低于 t_derate_start_c 返回 1，超过 t_max_c 归零，中间线性降额。"""
    t = float(temp_c)
    if t <= thermal_spec.t_derate_start_c:
        return 1.0
    if t >= thermal_spec.t_max_c:
        return 0.0
    return float(
        (thermal_spec.t_max_c - t) / (thermal_spec.t_max_c - thermal_spec.t_derate_start_c)
    )


def ac_to_dc_power_kw(p_ac_kw: float, electrical_spec: BatteryElectricalSpec) -> float:
    """单车交流侧功率（kW）换算至电池直流侧功率（kW），>0 充电、<0 放电。"""
    p = float(p_ac_kw)
    return electrical_spec.eta_c * p if p >= 0.0 else p / electrical_spec.eta_d


def ac_to_dc_power_kw_array(
    p_ac_kw: np.ndarray,
    eta_charge: np.ndarray,
    eta_discharge: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """向量化交流功率转直流净功率与绝对吞吐功率（kW）。"""
    p = np.asarray(p_ac_kw, dtype=np.float64)
    p_pos = np.maximum(p, 0.0)
    p_neg = np.maximum(-p, 0.0)
    p_dc_net = eta_charge * p_pos - (p_neg / eta_discharge)
    p_dc_abs = eta_charge * p_pos + (p_neg / eta_discharge)
    return p_dc_net, p_dc_abs


def dc_power_to_pack_current_a(p_dc_kw: float, electrical_spec: BatteryElectricalSpec) -> float:
    """电池直流侧功率（kW）按标称电压换算为直流电流（A）：I > 0 放电，I < 0 充电。"""
    return -float(p_dc_kw) * WATTS_PER_KW / electrical_spec.v_nom_v


def predict_ecm_1rc(
    e_nom_kwh: float,
    soc: float,
    v_rc1: float,
    p_ac_kw: float,
    soh: float,
    electrical_spec: BatteryElectricalSpec,
    dt_hours: float = DT_15MIN_HOURS,
) -> Tuple[float, float, float, float, float, float]:
    """一步 1RC Thevenin 等效电路推进。

    返回:
        (z_next, v_rc1_next, u_pred_v, p_dc_kw, delta_e_kwh, i_pack_a)
    """
    p_dc = ac_to_dc_power_kw(p_ac_kw, electrical_spec)
    delta_e = p_dc * float(dt_hours)
    q_avail = float(e_nom_kwh) * float(soh)
    z_next = float(soc) + delta_e / q_avail
    i_a = dc_power_to_pack_current_a(p_dc, electrical_spec)
    a1 = compute_rc1_decay(electrical_spec, dt_hours=dt_hours)
    v_rc1_next = a1 * float(v_rc1) + (1.0 - a1) * electrical_spec.rp_ohm * i_a
    u_pred = float(electrical_spec.ocv(z_next)) - v_rc1_next - electrical_spec.r0_ohm * i_a
    return z_next, v_rc1_next, u_pred, p_dc, delta_e, i_a


def predict_ecm_2rc_hysteresis(
    e_nom_kwh: float,
    soc: float,
    v_rc1: float,
    v_rc2: float,
    s_hys: float,
    p_ac_kw: float,
    soh: float,
    t_core_c: float,
    electrical_spec: BatteryElectricalSpec,
    dt_hours: float = DT_15MIN_HOURS,
    r0_override_ohm: Optional[float] = None,
    r_cell_mult: float = 1.0,
) -> Tuple[float, float, float, float, float, float, float, float, float, float, float]:
    """一步 2RC 扩散弛豫 + Plett (2004) 单状态 OCV 迟滞 + 动态内阻耦合 ECM 推进。

    返回:
        (z_next, v_rc1_next, v_rc2_next, s_hys_next, u_pred_v,
         p_dc_kw, delta_e_kwh, i_pack_a, r0_eff, rp1_eff, rp2_eff)
    """
    p_dc = ac_to_dc_power_kw(p_ac_kw, electrical_spec)
    delta_e = p_dc * float(dt_hours)
    q_avail = max(1e-6, float(e_nom_kwh) * float(soh))
    z_next = float(soc) + delta_e / q_avail
    i_a = dc_power_to_pack_current_a(p_dc, electrical_spec)

    r0_eff, rp1_eff, rp2_eff = compute_effective_resistances(
        soh, t_core_c, electrical_spec, r_cell_mult=r_cell_mult
    )
    if r0_override_ohm is not None:
        r0_eff = float(r0_override_ohm)

    a1 = compute_rc1_decay(electrical_spec, dt_hours=dt_hours, rp1_eff_ohm=rp1_eff)
    a2 = compute_rc2_decay(electrical_spec, dt_hours=dt_hours, rp2_eff_ohm=rp2_eff)
    v_rc1_next = a1 * float(v_rc1) + (1.0 - a1) * rp1_eff * i_a
    v_rc2_next = a2 * float(v_rc2) + (1.0 - a2) * rp2_eff * i_a

    # Plett (2004) 单状态迟滞：充电 (i_a < 0) 趋向 +1，放电 (i_a > 0) 趋向 -1
    if abs(i_a) > electrical_spec.hys_current_deadband_a:
        sgn = 1.0 if i_a < 0.0 else -1.0
        ah_step_as = abs(i_a) * float(dt_hours) * SECONDS_PER_HOUR
        decay = math.exp(-electrical_spec.hys_kappa * ah_step_as)
        s_hys_next = float(np.clip(decay * float(s_hys) + (1.0 - decay) * sgn, -1.0, 1.0))
    else:
        s_hys_next = float(s_hys)

    v_hys = electrical_spec.hys_max_v * s_hys_next
    u_pred = float(electrical_spec.ocv(z_next)) + v_hys - v_rc1_next - v_rc2_next - r0_eff * i_a
    return (
        z_next,
        v_rc1_next,
        v_rc2_next,
        s_hys_next,
        u_pred,
        p_dc,
        delta_e,
        i_a,
        r0_eff,
        rp1_eff,
        rp2_eff,
    )


def step_thermal_lumped_1node(
    t_surf_c: float,
    heat_w: float,
    ambient_c: float,
    thermal_spec: BatteryThermalSpec,
    dt_hours: float = DT_15MIN_HOURS,
) -> Tuple[float, float, float]:
    """单节点集总热模型推进，返回 (t_surf_next_c, t_core_next_c, aging_temp_c)。"""
    dt_s = float(dt_hours) * SECONDS_PER_HOUR
    cool_w = thermal_spec.thermal_h_w_per_k * (float(t_surf_c) - float(ambient_c))
    t_next = float(
        np.clip(
            float(t_surf_c) + ((float(heat_w) - cool_w) * dt_s / thermal_spec.thermal_c_j_per_k),
            thermal_spec.t_surf_min_c,
            thermal_spec.t_surf_max_c,
        )
    )
    aging_temp = 0.5 * (float(t_surf_c) + t_next)
    return t_next, t_next, aging_temp


def step_thermal_core_surface_2node(
    t_core_c: float,
    t_surf_c: float,
    heat_w: float,
    ambient_c: float,
    thermal_spec: BatteryThermalSpec,
    dt_hours: float = DT_15MIN_HOURS,
) -> Tuple[float, float, float]:
    """双节点 Core-Surface 热模型（15 子步显式积分防振荡）。

    返回:
        (t_surf_next_c, t_core_next_c, aging_temp_c)
    """
    dt_s = float(dt_hours) * SECONDS_PER_HOUR
    n_sub = max(1, int(thermal_spec.two_node_substeps))
    sub_dt = dt_s / float(n_sub)
    tc = float(t_core_c)
    ts = float(t_surf_c)
    r_cs = max(1e-6, thermal_spec.r_core_surf_k_per_w)
    for _ in range(n_sub):
        q_cs = (tc - ts) / r_cs
        cool_w = thermal_spec.thermal_h_w_per_k * (ts - float(ambient_c))
        tc = float(
            np.clip(
                tc + ((float(heat_w) - q_cs) * sub_dt / thermal_spec.c_core_j_per_k),
                thermal_spec.t_core_min_c,
                thermal_spec.t_core_max_c,
            )
        )
        ts = float(
            np.clip(
                ts + ((q_cs - cool_w) * sub_dt / thermal_spec.c_surf_j_per_k),
                thermal_spec.t_surf_min_c,
                thermal_spec.t_surf_max_c,
            )
        )
    aging_temp = 0.5 * (float(t_core_c) + tc)
    return ts, tc, aging_temp


def create_initial_battery_state_true(
    unit: EVBatteryUnitSpec,
    temp_c: float = 25.0,
    electrical_spec: Optional[BatteryElectricalSpec] = None,
    aging_spec: Optional[BatteryAgingSpec] = None,
    age_days: float = 365.0,
    k_aging_mult: float = 1.0,
    latent_mult: float = 1.0,
    r_cell_mult: float = 1.0,
    ea_temp_mult: float = 1.0,
    aging_noise_cv: float = 0.0,
) -> BatteryStateTrue:
    """构造单辆 EV 电池包的初始真实隐状态（支持注入 Baumhofer 个体离散倍率）。"""
    e_spec = electrical_spec or BatteryElectricalSpec()
    a_spec = aging_spec or BatteryAgingSpec()
    r0_true, _, _ = compute_effective_resistances(unit.h0, temp_c, e_spec, r_cell_mult=r_cell_mult)
    sei_init = 1.0 + max(0.0, 1.0 - float(unit.h0)) * a_spec.sei_init_loss_slope
    return BatteryStateTrue(
        soc=float(unit.z0),
        v_rc1=0.0,
        soh=float(unit.h0),
        damage_pct=0.0,
        cycle_damage_pct=0.0,
        calendar_damage_pct=0.0,
        t_surf_c=float(temp_c),
        t_core_c=float(temp_c),
        dod_acc=0.0,
        v_rc2=0.0,
        s_hys=0.0,
        r0_eff_ohm=r0_true,
        latent_dmg_pct=0.0,
        sei_rel=sei_init,
        age_days=float(age_days),
        k_aging_mult=float(k_aging_mult),
        latent_mult=float(latent_mult),
        r_cell_mult=float(r_cell_mult),
        ea_temp_mult=float(ea_temp_mult),
        aging_noise_cv=float(aging_noise_cv),
        fidelity="per_ev",
    )


def create_initial_aggregate_battery_state_true(
    n_zones: int,
    init_soh: Optional[np.ndarray] = None,
    init_soc: float = 0.56,
    init_temp_c: float = 22.0,
    age_days: float = 365.0,
    electrical_spec: Optional[BatteryElectricalSpec] = None,
) -> BatteryStateTrue:
    """构造 Z 个聚合区（ZEA）的初始向量化真实电池状态。"""
    e_spec = electrical_spec or BatteryElectricalSpec()
    z = int(n_zones)
    soh_arr = (
        np.asarray(init_soh, dtype=np.float64).copy()
        if init_soh is not None
        else np.linspace(0.982, 0.956, z, dtype=np.float64)
    )
    r0_arr = e_spec.agg_r0_nominal_ohm * (1.0 + e_spec.agg_r0_age_alpha * (1.0 - soh_arr))
    temp_arr = np.full(z, float(init_temp_c), dtype=np.float64)
    zeros = np.zeros(z, dtype=np.float64)
    ones = np.ones(z, dtype=np.float64)
    return BatteryStateTrue(
        soc=np.full(z, float(init_soc), dtype=np.float64),
        v_rc1=zeros.copy(),
        soh=soh_arr,
        damage_pct=zeros.copy(),
        cycle_damage_pct=zeros.copy(),
        calendar_damage_pct=zeros.copy(),
        t_surf_c=temp_arr.copy(),
        t_core_c=temp_arr.copy(),
        dod_acc=zeros.copy(),
        v_rc2=zeros.copy(),
        s_hys=zeros.copy(),
        r0_eff_ohm=r0_arr,
        latent_dmg_pct=zeros.copy(),
        sei_rel=ones.copy(),
        age_days=float(age_days),
        k_aging_mult=ones.copy(),
        latent_mult=ones.copy(),
        r_cell_mult=ones.copy(),
        ea_temp_mult=ones.copy(),
        aging_noise_cv=0.0,
        fidelity="aggregate",
    )


def step_battery_true_per_ev(
    unit: EVBatteryUnitSpec,
    state: BatteryStateTrue,
    p_ac_kw: float,
    electrical_spec: BatteryElectricalSpec,
    thermal_spec: BatteryThermalSpec,
    aging_spec: BatteryAgingSpec,
    fidelity_cfg: BatteryFidelityConfig,
    rng: Optional[object] = None,
    dt_hours: float = DT_15MIN_HOURS,
    temp_c: float = 25.0,
    ambient_c: Optional[float] = None,
    calendar_law: Optional[CalendarAgingLaw] = None,
) -> BatteryStepResult:
    """推进单辆 EV 的真实电池隐状态一步（纯物理推进，不添加端电压量测噪声）。

    推进单车真实电-热-老化物理状态并返回步内物理输出（端电压噪声由 sensor_measurement_model 注入）。
    """
    if state.fidelity != "per_ev":
        raise ValueError(f"step_battery_true_per_ev 仅接受 per_ev 状态，当前为 {state.fidelity}")

    t_surf = float(state.t_surf_c)
    t_core = float(state.t_core_c)
    k_mult = float(state.k_aging_mult)
    lat_mult = float(state.latent_mult)
    r_mult = float(state.r_cell_mult)
    ea_mult = float(state.ea_temp_mult)
    proc_cv = float(state.aging_noise_cv)

    # 1. 等效电路（1RC 或 2RC + OCV 迟滞）
    if fidelity_cfg.ecm_order == "2rc_hys":
        (
            z_next, v_rc1_next, v_rc2_next, s_hys_next,
            u_true, p_dc, _, i_a, r0_eff, rp1_eff, rp2_eff,
        ) = predict_ecm_2rc_hysteresis(
            unit.e_nom_kwh,
            float(state.soc),
            float(state.v_rc1),
            float(state.v_rc2),
            float(state.s_hys),
            p_ac_kw,
            float(state.soh),
            t_core,
            electrical_spec,
            dt_hours=dt_hours,
            r_cell_mult=r_mult,
        )
        r_heat = max(thermal_spec.thermal_r_ohm * r_mult, r0_eff + rp1_eff + rp2_eff)
    else:
        z_next, v_rc1_next, u_true, p_dc, _, i_a = predict_ecm_1rc(
            unit.e_nom_kwh,
            float(state.soc),
            float(state.v_rc1),
            p_ac_kw,
            float(state.soh),
            electrical_spec,
            dt_hours=dt_hours,
        )
        v_rc2_next = float(state.v_rc2)
        s_hys_next = float(state.s_hys)
        r0_eff = electrical_spec.r0_ohm
        r_heat = thermal_spec.thermal_r_ohm

    # 2. 热模型（等温 / 集总单节点 / 双节点 Core-Surface 15 子步）
    amb = float(temp_c) if ambient_c is None else float(ambient_c)
    if fidelity_cfg.thermal_mode == "core_surface_2node":
        heat_w = i_a * i_a * r_heat
        t_surf_next, t_core_next, aging_temp = step_thermal_core_surface_2node(
            t_core, t_surf, heat_w, amb, thermal_spec, dt_hours=dt_hours
        )
    elif fidelity_cfg.thermal_mode == "lumped_1node":
        heat_w = i_a * i_a * r_heat
        t_surf_next, t_core_next, aging_temp = step_thermal_lumped_1node(
            t_surf, heat_w, amb, thermal_spec, dt_hours=dt_hours
        )
    else:
        t_surf_next = t_surf
        t_core_next = t_core
        aging_temp = float(temp_c)

    # 3. 能量裁剪与循环/日历老化记账
    z_clip = float(np.clip(z_next, 0.0, 1.0))
    delta_e = (z_clip - float(state.soc)) * unit.e_nom_kwh * float(state.soh)
    dz_abs = abs(z_clip - float(state.soc))
    dod_acc_next = float(state.dod_acc) + dz_abs
    crate = abs(p_dc) / max(1e-6, unit.e_nom_kwh * float(state.soh))
    z_mid = 0.5 * (float(state.soc) + z_clip)

    aging_eff = (
        aging_spec
        if abs(ea_mult - 1.0) < 1e-12
        else replace(aging_spec, temp_coeff_per_c=aging_spec.temp_coeff_per_c * ea_mult)
    )
    cal_override: Optional[float] = None
    if fidelity_cfg.use_calendar_arrhenius and calendar_law is not None:
        cal_override = calendar_law.rate_pct_per_hour(z_mid, aging_temp, state.age_days)

    dmg_raw, cyc_raw, cal_raw, c_deg = compute_cycle_damage_step(
        z_mid,
        delta_e,
        aging_eff,
        dt_hours=dt_hours,
        temp_c=aging_temp,
        crate=crate,
        dod=max(aging_spec.dod_min, min(aging_spec.dod_max_for_step, dod_acc_next)),
        nonlinear=fidelity_cfg.nonlinear_aging,
        calendar_rate_override_pct_h=cal_override,
    )

    if abs(k_mult - 1.0) > 1e-12:
        dmg_raw *= k_mult
        cyc_raw *= k_mult
        cal_raw *= k_mult
        c_deg *= k_mult

    if proc_cv > 0.0:
        if rng is None:
            raise ValueError("启用 aging_noise_cv > 0 时必须传入随机数生成器 rng")
        proc_mult = float(
            np.clip(
                math.exp(-0.5 * (proc_cv ** 2) + float(rng.normal(0.0, proc_cv))),
                aging_spec.proc_noise_mult_min,
                aging_spec.proc_noise_mult_max,
            )
        )
        dmg_raw *= proc_mult
        cyc_raw *= proc_mult
        cal_raw *= proc_mult

    # 4. 潜伏析锂延迟池与 SEI 孔隙正反馈
    sei_rel_cur = float(state.sei_rel)
    latent_cur = float(state.latent_dmg_pct)
    if fidelity_cfg.latent_plating_aging:
        dmg, c_deg, latent_next, sei_rel_next = apply_latent_plating_delay_pool(
            dmg_raw,
            c_deg,
            delta_e,
            z_mid,
            crate,
            aging_temp,
            latent_cur,
            sei_rel_cur,
            aging_spec,
            dt_hours=dt_hours,
            latent_mult=lat_mult,
        )
        # 按原始循环/日历占比拆分显化后的总损伤用于账本归因
        raw_sum = max(1e-18, cyc_raw + cal_raw)
        cyc_dmg = dmg * (cyc_raw / raw_sum)
        cal_dmg = dmg * (cal_raw / raw_sum)
    else:
        dmg = dmg_raw
        cyc_dmg = cyc_raw
        cal_dmg = cal_raw
        latent_next = latent_cur
        sei_rel_next = sei_rel_cur

    soh_next = max(0.0, float(state.soh) - dmg * SOH_PCT_TO_FRAC)
    next_state = BatteryStateTrue(
        soc=z_clip,
        v_rc1=v_rc1_next,
        soh=soh_next,
        damage_pct=float(state.damage_pct) + dmg,
        cycle_damage_pct=float(state.cycle_damage_pct) + cyc_dmg,
        calendar_damage_pct=float(state.calendar_damage_pct) + cal_dmg,
        t_surf_c=t_surf_next,
        t_core_c=t_core_next,
        dod_acc=dod_acc_next,
        v_rc2=v_rc2_next,
        s_hys=s_hys_next,
        r0_eff_ohm=r0_eff,
        latent_dmg_pct=latent_next,
        sei_rel=sei_rel_next,
        age_days=float(state.age_days) + float(dt_hours) / 24.0,
        k_aging_mult=k_mult,
        latent_mult=lat_mult,
        r_cell_mult=r_mult,
        ea_temp_mult=ea_mult,
        aging_noise_cv=proc_cv,
        fidelity="per_ev",
    )
    return BatteryStepResult(
        next_state=next_state,
        u_true_v=float(u_true),
        i_true_a=float(i_a),
        p_dc_kw=float(p_dc),
        delta_e_kwh=float(delta_e),
        damage_pct=float(dmg),
        cycle_damage_pct=float(cyc_dmg),
        calendar_damage_pct=float(cal_dmg),
        marginal_c_deg_cny_kwh=float(c_deg),
    )


def step_battery_true_aggregate(
    state: BatteryStateTrue,
    p_ac_kw: np.ndarray,
    ev_arrival_energy_kwh: np.ndarray,
    equiv_ev_count: np.ndarray,
    eta_charge: np.ndarray,
    eta_discharge: np.ndarray,
    ambient_temp_c: float,
    electrical_spec: BatteryElectricalSpec,
    thermal_spec: BatteryThermalSpec,
    aging_spec: BatteryAgingSpec,
    calendar_law: CalendarAgingLaw,
    dt_hours: float = 1.0,
    arrival_soc_drain_ratio: float = 0.94,
) -> BatteryStepResult:
    """推进 Z 个聚合区（ZEA）的向量化真实电池状态一步（全年 365 天栈单一物理源）。

    arrival_soc_drain_ratio: 新到站/离站轮换带来的 SOC 净流出折算比例（原 0.94 常量显式参数化）。
    """
    if state.fidelity != "aggregate":
        raise ValueError(f"step_battery_true_aggregate 仅接受 aggregate 状态，当前为 {state.fidelity}")

    soc_cur = np.asarray(state.soc, dtype=np.float64)
    soh_cur = np.asarray(state.soh, dtype=np.float64)
    temp_cur = np.asarray(state.t_surf_c, dtype=np.float64)
    ev_cnt = np.maximum(np.asarray(equiv_ev_count, dtype=np.float64), 1.0)
    ev_arr = np.asarray(ev_arrival_energy_kwh, dtype=np.float64)

    p_dc_net, p_dc_abs = ac_to_dc_power_kw_array(p_ac_kw, eta_charge, eta_discharge)
    dc_net_kwh = p_dc_net * float(dt_hours)
    dc_abs_kwh = p_dc_abs * float(dt_hours)

    fleet_cap_kwh = np.maximum(
        ev_cnt * aging_spec.agg_pack_energy_kwh * soh_cur * aging_spec.agg_active_to_total_fleet_mult,
        1.0,
    )
    soc_next = np.clip(
        soc_cur + (dc_net_kwh - float(arrival_soc_drain_ratio) * ev_arr) / fleet_cap_kwh,
        electrical_spec.soc_min,
        electrical_spec.soc_max,
    )
    delta_e_actual = (soc_next - soc_cur) * fleet_cap_kwh

    # 等效单包电流（A，>0 放电，<0 充电）与无噪端电压
    i_pack_signed_a = -(p_dc_net / ev_cnt) * WATTS_PER_KW / electrical_spec.agg_v_nom_v
    i_pack_abs_a = (dc_abs_kwh / ev_cnt) * WATTS_PER_KW / electrical_spec.agg_v_nom_v

    r0_next = (
        electrical_spec.agg_r0_nominal_ohm
        * (1.0 + electrical_spec.agg_r0_age_alpha * (1.0 - soh_cur))
        * np.exp(electrical_spec.agg_r0_cold_beta * np.maximum(electrical_spec.agg_r0_cold_ref_c - temp_cur, 0.0))
    )
    joule_rise = (
        thermal_spec.agg_joule_rise_coeff
        * (i_pack_abs_a ** 2)
        * r0_next
        * thermal_spec.agg_joule_pack_scale
    )
    temp_next = (
        thermal_spec.agg_temp_inertia_weight * temp_cur
        + thermal_spec.agg_temp_ambient_weight * (float(ambient_temp_c) + thermal_spec.agg_ambient_offset_c)
        + joule_rise
    )
    u_true_v = np.asarray(electrical_spec.ocv(soc_next), dtype=np.float64) - r0_next * i_pack_signed_a

    # 真实循环退化（XJTU 标定）+ 真实日历退化（Stanford Arrhenius 标定）
    d_cyc_pct, d_cal_pct, c_deg = compute_aggregate_cycle_and_calendar_aging(
        soc_next,
        temp_next,
        r0_next,
        dc_abs_kwh,
        ev_cnt,
        state.age_days,
        dt_hours,
        electrical_spec,
        aging_spec,
        calendar_law,
    )
    d_tot_pct = d_cyc_pct + d_cal_pct
    soh_next = np.maximum(aging_spec.agg_soh_floor, soh_cur - d_tot_pct * SOH_PCT_TO_FRAC)

    next_state = BatteryStateTrue(
        soc=soc_next,
        v_rc1=np.asarray(state.v_rc1, dtype=np.float64).copy(),
        soh=soh_next,
        damage_pct=np.asarray(state.damage_pct, dtype=np.float64) + d_tot_pct,
        cycle_damage_pct=np.asarray(state.cycle_damage_pct, dtype=np.float64) + d_cyc_pct,
        calendar_damage_pct=np.asarray(state.calendar_damage_pct, dtype=np.float64) + d_cal_pct,
        t_surf_c=temp_next,
        t_core_c=temp_next.copy(),
        dod_acc=np.asarray(state.dod_acc, dtype=np.float64) + np.abs(soc_next - soc_cur),
        v_rc2=np.asarray(state.v_rc2, dtype=np.float64).copy(),
        s_hys=np.asarray(state.s_hys, dtype=np.float64).copy(),
        r0_eff_ohm=r0_next,
        latent_dmg_pct=np.asarray(state.latent_dmg_pct, dtype=np.float64).copy(),
        sei_rel=np.asarray(state.sei_rel, dtype=np.float64).copy(),
        age_days=float(state.age_days),  # 跨日递增由外层时钟在日末推进
        k_aging_mult=np.asarray(state.k_aging_mult, dtype=np.float64).copy(),
        latent_mult=np.asarray(state.latent_mult, dtype=np.float64).copy(),
        r_cell_mult=np.asarray(state.r_cell_mult, dtype=np.float64).copy(),
        ea_temp_mult=np.asarray(state.ea_temp_mult, dtype=np.float64).copy(),
        aging_noise_cv=float(state.aging_noise_cv),
        fidelity="aggregate",
    )
    return BatteryStepResult(
        next_state=next_state,
        u_true_v=u_true_v,
        i_true_a=i_pack_signed_a,
        p_dc_kw=p_dc_net,
        delta_e_kwh=delta_e_actual,
        damage_pct=d_tot_pct,
        cycle_damage_pct=d_cyc_pct,
        calendar_damage_pct=d_cal_pct,
        marginal_c_deg_cny_kwh=c_deg,
    )


def compute_stored_energy_kwh(unit: EVBatteryUnitSpec, soc: float, soh: float) -> float:
    """单车当前可用储能（kWh）：e_nom * soh * soc。"""
    return float(unit.e_nom_kwh) * float(soh) * float(soc)


def compute_target_energy_kwh(unit: EVBatteryUnitSpec, soh: float) -> float:
    """单车离站目标储能（kWh）：e_nom * soh * target。"""
    return float(unit.e_nom_kwh) * float(soh) * float(unit.target)
