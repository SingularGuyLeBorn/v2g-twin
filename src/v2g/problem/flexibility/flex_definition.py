"""P2 柔性计算数学规则定义（可达集裕度、共形保守收缩、电热降额）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from ..battery.battery_spec import EVBatteryUnitSpec


@dataclass(frozen=True)
class FlexSpec:
    """P2 柔性计算规格参数（全部显式命名与标注依据）。"""

    soh_safe_floor: float = 0.50              # 有效容量下界保护 [压力测试假设]
    soh_margin_energy_frac: float = 0.25      # Conformal 不确定度折算到离站缓冲的额定能量系数 [压力测试假设]
    tube_margin_kwh: float = 0.35             # EKF/AGC 鲁棒管默认能量裕度（kWh）[工程整定]
    tube_window_steps: int = 5                # 时变管收紧窗口步数 [工程整定]
    delay_margin_slope: float = 0.50          # 通信/执行延迟每步放大的缓冲倍率 [压力测试假设]
    reachability_tol_kwh: float = 1e-4        # 可达性数值积分容差（0.1 Wh）[数值整定]
    # 聚合车队 SOH 与温度降额系数（与 BatteryThermalSpec 口径一致）
    agg_soh_derate_base: float = 0.55         # SOH 降额截距 [压力测试假设]
    agg_soh_derate_slope: float = 0.45        # SOH 降额斜率 [压力测试假设]
    agg_soh_derate_floor: float = 0.65        # SOH 降额下限 [压力测试假设]
    da_hot_start_c: float = 32.0              # 日前预测高温降额起点（°C）[文献典型值]
    da_hot_slope: float = 0.022               # 日前预测高温降额斜率（1/°C）[压力测试假设]
    da_cold_start_c: float = 11.0             # 日前预测低温降额起点（°C）[文献典型值]
    da_cold_slope: float = 0.015              # 日前预测低温降额斜率（1/°C）[压力测试假设]
    da_temp_derate_floor: float = 0.72        # 日前预测温度降额下限 [压力测试假设]


def is_ev_present(unit: EVBatteryUnitSpec, step_idx: int) -> bool:
    """车辆在站区间为 [arr_step, dep_step)，最后可调度步为 dep_step - 1。"""
    return int(unit.arr_step) <= int(step_idx) < int(unit.dep_step)


def compute_conformal_safe_soh(
    soh_est: float,
    soh_uncertainty: float,
    flex_spec: FlexSpec | None = None,
) -> float:
    """利用共形半宽对 SOH 点估计做保守下修，用于可用容量上下限保护。"""
    spec = flex_spec or FlexSpec()
    return max(spec.soh_safe_floor, float(soh_est) - max(0.0, float(soh_uncertainty)))


def compute_health_thermal_derating_factors(
    soh_est: np.ndarray,
    ambient_temp_c: Union[float, np.ndarray],
    use_health_twin: bool = True,
    flex_spec: FlexSpec | None = None,
) -> np.ndarray:
    """计算聚合车队（T, Z）或（Z,）日前/日内健康-温度综合功率降额系数。"""
    spec = flex_spec or FlexSpec()
    soh_arr = np.asarray(soh_est, dtype=np.float64)
    temp_arr = np.asarray(ambient_temp_c, dtype=np.float64)
    if temp_arr.ndim == 0:
        if not use_health_twin:
            return np.ones_like(soh_arr)
        soh_factor = np.clip(spec.agg_soh_derate_base + spec.agg_soh_derate_slope * soh_arr, spec.agg_soh_derate_floor, 1.0)
        hot_ex = np.maximum(float(temp_arr) - spec.da_hot_start_c, 0.0)
        cold_ex = np.maximum(spec.da_cold_start_c - float(temp_arr), 0.0)
        temp_factor = float(np.clip(1.0 - spec.da_hot_slope * hot_ex - spec.da_cold_slope * cold_ex, spec.da_temp_derate_floor, 1.0))
        return soh_factor * temp_factor

    n_t, n_z = temp_arr.shape[0], soh_arr.shape[0]
    if not use_health_twin:
        return np.ones((n_t, n_z), dtype=np.float64)
    soh_factor = np.clip(spec.agg_soh_derate_base + spec.agg_soh_derate_slope * soh_arr[None, :], spec.agg_soh_derate_floor, 1.0)
    hot_ex = np.maximum(temp_arr[:, None] - spec.da_hot_start_c, 0.0)
    cold_ex = np.maximum(spec.da_cold_start_c - temp_arr[:, None], 0.0)
    temp_factor = np.clip(1.0 - spec.da_hot_slope * hot_ex - spec.da_cold_slope * cold_ex, spec.da_temp_derate_floor, 1.0)
    return soh_factor * temp_factor
