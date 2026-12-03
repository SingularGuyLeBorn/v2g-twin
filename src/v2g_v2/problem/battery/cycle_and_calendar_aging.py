"""P1 循环老化、非线性应力、潜伏析锂池与状态依赖日历老化定律（单一来源）。

全仓库所有老化速率与边际折寿单价 c_deg 均由本模块统一提供：
- XJTU 24 颗 NMC 实测电芯标定的 SOC 三档循环老化；
- C-rate / 半周期 DOD 幂律非线性应力因子；
- 潜伏析锂/SEI 孔隙正反馈延迟释放池（Yang et al. 2018; Ko et al. 2019）；
- Stanford Joule 232 芯多化学体系（NMC/LFP/NCA/LCO）Arrhenius + 幂律日历老化；
- 聚合车队（ZEA 向量化）循环+日历退化与边际折寿价。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ...core.paths import resolve_data_file
from ...core.timebase import DT_15MIN_HOURS
from ...core.units import (
    GAS_CONSTANT_J_PER_MOL_K,
    HOURS_PER_DAY,
    REF_TEMP_25C_K,
    ZERO_CELSIUS_K,
)
from .battery_spec import BatteryAgingSpec, BatteryElectricalSpec


def classify_soc_aging_bin(soc: float, aging_spec: Optional[BatteryAgingSpec] = None) -> str:
    """按 SOC 划分为低/中/高三个老化档位。"""
    spec = aging_spec or BatteryAgingSpec()
    if soc < spec.soc_bin_low_upper:
        return "low"
    if soc > spec.soc_bin_high_lower:
        return "high"
    return "mid"


def compute_binned_aging_rate(
    soc: float,
    aging_spec: BatteryAgingSpec,
    temp_c: float = 25.0,
) -> Tuple[float, float, float]:
    """计算当前 SOC 与温度下的分档老化速率与边际折寿价。

    返回:
        (a_b_pct_per_h, k_b_pct_per_kwh, c_deg_cny_per_kwh)
    """
    bucket = classify_soc_aging_bin(soc, aging_spec)
    if bucket == "low":
        a_b, k_b = aging_spec.a_low, aging_spec.k_low
    elif bucket == "high":
        a_b, k_b = aging_spec.a_high, aging_spec.k_high
    else:
        a_b, k_b = aging_spec.a_mid, aging_spec.k_mid

    temp_factor = math.exp(aging_spec.temp_coeff_per_c * (float(temp_c) - aging_spec.temp_ref_c))
    a_b *= temp_factor
    k_b *= temp_factor
    c_deg = aging_spec.v_loss_cny_per_pct * k_b
    return float(a_b), float(k_b), float(c_deg)


def marginal_degradation_price_cny_kwh(
    soc: float,
    aging_spec: BatteryAgingSpec,
    temp_c: float = 25.0,
) -> float:
    """当前 SOC 与温度下每 kWh 电池直流侧吞吐的边际折寿单价（CNY/kWh）。"""
    _, _, c_deg = compute_binned_aging_rate(soc, aging_spec, temp_c)
    return c_deg


def compute_cycle_damage_step(
    soc: float,
    delta_e_kwh: float,
    aging_spec: BatteryAgingSpec,
    dt_hours: float = DT_15MIN_HOURS,
    temp_c: float = 25.0,
    crate: float = 0.14,
    dod: float = 0.25,
    nonlinear: bool = False,
    calendar_rate_override_pct_h: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """计算单步原始 SOH 损伤（百分点）及对应边际老化价格（CNY/kWh）。

    返回:
        (total_dmg_pct, cycle_dmg_pct, calendar_dmg_pct, c_deg_cny_per_kwh)
    """
    a_b, k_b, c_deg = compute_binned_aging_rate(soc, aging_spec, temp_c)
    if calendar_rate_override_pct_h is not None:
        a_b = max(0.0, float(calendar_rate_override_pct_h))
    if nonlinear:
        c_factor = (max(float(crate), aging_spec.crate_min_c) / aging_spec.crate_ref_c) ** aging_spec.crate_exp
        d_factor = (max(float(dod), aging_spec.dod_min) / aging_spec.dod_ref) ** aging_spec.dod_exp
        stress = min(aging_spec.nonlinear_stress_max, c_factor * d_factor)
        k_b = k_b * stress
        c_deg = aging_spec.v_loss_cny_per_pct * k_b

    cal_dmg = a_b * float(dt_hours)
    cyc_dmg = k_b * abs(float(delta_e_kwh))
    total_dmg = cal_dmg + cyc_dmg
    return float(total_dmg), float(cyc_dmg), float(cal_dmg), float(c_deg)


def apply_latent_plating_delay_pool(
    dmg_raw_pct: float,
    c_deg_cny_kwh: float,
    delta_e_kwh: float,
    z_mid: float,
    crate: float,
    aging_temp_c: float,
    latent_cur_pct: float,
    sei_rel_cur: float,
    aging_spec: BatteryAgingSpec,
    dt_hours: float = DT_15MIN_HOURS,
    latent_mult: float = 1.0,
) -> Tuple[float, float, float, float]:
    """潜伏析锂池与 SEI 孔隙堵塞正反馈（Yang 2018; Ko 2019）。

    快充、高 SOC 或低温下产生的部分锂析出损伤先进入潜伏池，在后续静置期间
    按时间常数 latent_tau_h 持续剥离显化为永久容量损失。

    返回:
        (dmg_manifested_pct, c_deg_eff_cny_kwh, latent_next_pct, sei_rel_next)
    """
    sei_mult = 1.0 + aging_spec.sei_pore_feedback * max(0.0, float(sei_rel_cur) - 1.0)
    dmg_eff = float(dmg_raw_pct) * sei_mult
    c_deg_eff = float(c_deg_cny_kwh) * sei_mult

    # 应力门控：高荷电充电、大倍率充电、低温与高温均提高入池比例
    stress_gate = 0.0
    if delta_e_kwh > 0.0:
        stress_gate += aging_spec.latent_chg_soc_weight * max(
            0.0, (float(z_mid) - aging_spec.latent_chg_soc_thresh) / aging_spec.latent_chg_soc_span
        )
        stress_gate += aging_spec.latent_chg_crate_weight * max(
            0.0, (float(crate) - aging_spec.latent_chg_crate_thresh) / aging_spec.latent_chg_crate_span
        )
    stress_gate += aging_spec.latent_cold_weight * max(
        0.0, (aging_spec.latent_cold_thresh_c - float(aging_temp_c)) / aging_spec.latent_cold_span_c
    )
    stress_gate += aging_spec.latent_hot_weight * max(
        0.0, (float(aging_temp_c) - aging_spec.latent_hot_thresh_c) / aging_spec.latent_hot_span_c
    )

    f_lat = min(
        aging_spec.latent_frac_cap,
        aging_spec.latent_frac * float(latent_mult) * min(
            aging_spec.latent_gate_max, aging_spec.latent_gate_base + stress_gate
        ),
    )
    dmg_imm = (1.0 - f_lat) * dmg_eff
    latent_pool = float(latent_cur_pct) + f_lat * dmg_eff
    rel_coeff = 1.0 - math.exp(-float(dt_hours) / max(1e-3, aging_spec.latent_tau_h))
    dmg_rel = rel_coeff * latent_pool
    latent_next = max(0.0, latent_pool - dmg_rel)
    dmg_total = dmg_imm + dmg_rel
    sei_rel_next = float(sei_rel_cur) + aging_spec.sei_growth_per_dmg_pct * dmg_total
    return float(dmg_total), float(c_deg_eff), float(latent_next), float(sei_rel_next)


class CalendarAgingLaw:
    """Stanford Joule 232 芯多化学体系状态依赖日历老化定律（纯 Python/NumPy）。

    累计损失公式（单位：SOH 百分点）：
        L(t, T, SOC) = A25 * exp(-Ea/R * (1/T_K - 1/298.15)) * (SOC)^beta * t^alpha
    解析时间导数 dL/dt 给出瞬时日历退化率（百分点/天），除以 24 得百分点/h。
    """

    def __init__(
        self,
        chemistry: str = "NMC",
        age_days: float = 365.0,
        fit_path: Optional[str | Path] = None,
        subgroup: Optional[str] = None,
        params_override: Optional[dict] = None,
    ) -> None:
        self.chemistry = str(chemistry)
        self.subgroup = subgroup
        self.age_days = max(1.0, float(age_days))

        if params_override is not None:
            p = params_override
            self.source_group = subgroup or self.chemistry
        else:
            resolved = (
                Path(fit_path)
                if fit_path is not None
                else resolve_data_file("calendar_aging_fit.json")
            )
            with open(resolved, encoding="utf-8") as f:
                data = json.load(f)
            by_chem = data.get("by_chemistry", {})
            by_sub = data.get("by_subgroup", {})
            if subgroup and subgroup in by_sub:
                p = by_sub[subgroup]["params"]
                self.source_group = subgroup
            elif self.chemistry in by_chem:
                p = by_chem[self.chemistry]["params"]
                self.source_group = self.chemistry
            else:
                p = data["overall"]["params"]
                self.source_group = "overall"

        self.a25: float = float(p["A25"])            # 25°C 基准速率系数 [实测拟合: Stanford Joule]
        self.ea: float = float(p["Ea_j_per_mol"])    # 表观活化能（J/mol）[实测拟合: Stanford Joule]
        self.alpha: float = float(p["alpha"])        # 日历时间幂指数 [实测拟合: Stanford Joule]
        self.beta: float = float(p["beta"])          # SOC 幂指数 [实测拟合: Stanford Joule]

    def cumulative_loss_pct(
        self,
        soc: float,
        temp_c: float,
        age_days: Optional[float] = None,
    ) -> float:
        """累计日历容量损失（SOH 百分点）。"""
        t = self.age_days if age_days is None else max(1e-6, float(age_days))
        tk = float(temp_c) + ZERO_CELSIUS_K
        z = min(max(float(soc), 0.05), 1.0)
        return (
            self.a25
            * math.exp(-self.ea / GAS_CONSTANT_J_PER_MOL_K * (1.0 / tk - 1.0 / REF_TEMP_25C_K))
            * (z ** self.beta)
            * (t ** self.alpha)
        )

    def rate_pct_per_day(
        self,
        soc: float,
        temp_c: float,
        age_days: Optional[float] = None,
    ) -> float:
        """瞬时日历老化速率 dL/dt（百分点/天）。"""
        t = self.age_days if age_days is None else max(1e-6, float(age_days))
        tk = float(temp_c) + ZERO_CELSIUS_K
        z = min(max(float(soc), 0.05), 1.0)
        return (
            self.a25
            * math.exp(-self.ea / GAS_CONSTANT_J_PER_MOL_K * (1.0 / tk - 1.0 / REF_TEMP_25C_K))
            * (z ** self.beta)
            * self.alpha
            * (t ** (self.alpha - 1.0))
        )

    def rate_pct_per_hour(
        self,
        soc: float,
        temp_c: float,
        age_days: Optional[float] = None,
    ) -> float:
        """瞬时日历老化速率（百分点/h），与分档循环老化 a_b 同单位。"""
        return self.rate_pct_per_day(soc, temp_c, age_days) / HOURS_PER_DAY

    def rate_pct_per_hour_array(
        self,
        soc: np.ndarray,
        temp_c: np.ndarray,
        age_days: Optional[float] = None,
    ) -> np.ndarray:
        """向量化瞬时日历老化速率（百分点/h），供聚合车队与热力图使用。"""
        t = self.age_days if age_days is None else max(1e-6, float(age_days))
        soc_arr = np.clip(np.asarray(soc, dtype=np.float64), 0.05, 1.0)
        tk_arr = np.asarray(temp_c, dtype=np.float64) + ZERO_CELSIUS_K
        arrh = np.exp(-self.ea / GAS_CONSTANT_J_PER_MOL_K * (1.0 / tk_arr - 1.0 / REF_TEMP_25C_K))
        rate_day = self.a25 * arrh * (soc_arr ** self.beta) * self.alpha * (t ** (self.alpha - 1.0))
        return rate_day / HOURS_PER_DAY


def compute_aggregate_marginal_degradation_price(
    fleet_soc: np.ndarray,
    cell_temp_c: np.ndarray,
    r0_ohm: np.ndarray,
    electrical_spec: BatteryElectricalSpec,
    aging_spec: BatteryAgingSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算聚合车队（Z,）有效循环老化斜率 k_eff 与边际折寿单价 c_deg（CNY/kWh）。

    所有系数统一来自 Spec 规格对象。
    返回:
        (k_eff_pct_per_kwh, c_deg_cny_per_kwh)
    """
    soc_arr = np.asarray(fleet_soc, dtype=np.float64)
    temp_arr = np.asarray(cell_temp_c, dtype=np.float64)
    r0_arr = np.asarray(r0_ohm, dtype=np.float64)

    soc_bin_mult = np.where(
        soc_arr > aging_spec.agg_soc_high_thresh,
        aging_spec.agg_soc_high_mult,
        np.where(soc_arr < aging_spec.agg_soc_low_thresh, aging_spec.agg_soc_low_mult, 1.0),
    )
    temp_stress = np.exp(
        aging_spec.agg_hot_coeff_per_c * np.maximum(temp_arr - aging_spec.temp_ref_c, 0.0)
        + aging_spec.agg_cold_coeff_per_c * np.maximum(aging_spec.agg_cold_ref_c - temp_arr, 0.0)
    )
    r0_stress = np.clip(
        r0_arr / max(1e-6, electrical_spec.agg_r0_nominal_ohm),
        aging_spec.agg_r0_stress_min,
        aging_spec.agg_r0_stress_max,
    )
    k_eff = aging_spec.k_mid * aging_spec.urban_crate_scale * soc_bin_mult * temp_stress * r0_stress
    c_deg = aging_spec.agg_v_loss_cny_per_pct * k_eff
    return k_eff, c_deg


def compute_aggregate_cycle_and_calendar_aging(
    fleet_soc: np.ndarray,
    cell_temp_c: np.ndarray,
    r0_true_ohm: np.ndarray,
    dc_abs_kwh: np.ndarray,
    equiv_ev_count: np.ndarray,
    age_days: float,
    dt_hours: float,
    electrical_spec: BatteryElectricalSpec,
    aging_spec: BatteryAgingSpec,
    calendar_law: CalendarAgingLaw,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算聚合车队（Z,）单步循环与日历 SOH 退化量（百分点）及边际折寿价。

    返回:
        (d_soh_cycle_pct, d_soh_cal_pct, c_deg_cny_per_kwh)
    """
    k_true, c_deg = compute_aggregate_marginal_degradation_price(
        fleet_soc, cell_temp_c, r0_true_ohm, electrical_spec, aging_spec
    )
    total_fleet_packs = np.maximum(
        np.asarray(equiv_ev_count, dtype=np.float64) * aging_spec.agg_active_to_total_fleet_mult,
        1.0,
    )
    d_soh_cycle_pct = k_true * (np.asarray(dc_abs_kwh, dtype=np.float64) / total_fleet_packs)
    cal_rate_h = calendar_law.rate_pct_per_hour_array(fleet_soc, cell_temp_c, age_days=age_days)
    d_soh_cal_pct = cal_rate_h * float(dt_hours) * aging_spec.calendar_park_duty_factor
    return d_soh_cycle_pct, d_soh_cal_pct, c_deg
