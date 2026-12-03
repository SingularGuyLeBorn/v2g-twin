"""全项目统一物理常数与单位换算约定。

核心单位规范：
- 能量: kWh；功率: kW；时间: h（热/RC 微分方程内部显式转为 s）；
- 电压: V；电流: A（I > 0 表示放电，I < 0 表示充电）；
- 交流侧功率: p_ac > 0 表示从电网取电（充电），p_ac < 0 表示向电网馈电（V2G 放电）；
- SOC: 无量纲分数 [0, 1]，定义在当前可用容量 e_nom_kwh * soh 上；
- SOH: 无量纲分数（1.0 = 全新）；老化损伤 damage_pct 用百分点（0.95 -> 0.94 记 1.0 pct）。
"""

from __future__ import annotations

GAS_CONSTANT_J_PER_MOL_K: float = 8.314   # 摩尔气体常数 R（J/(mol·K)）[CODATA 标准物理常数]
ZERO_CELSIUS_K: float = 273.15            # 0 °C 对应的绝对温度（K）[SI 定义]
REF_TEMP_25C_K: float = 298.15            # 参考温度 25 °C（K），Arrhenius 基准温度 [SI 定义]
SECONDS_PER_HOUR: float = 3600.0          # 每小时秒数 [SI 定义]
HOURS_PER_DAY: float = 24.0               # 每日小时数 [SI 定义]
WATTS_PER_KW: float = 1000.0              # 每千瓦瓦数 [SI 定义]
SOH_PCT_TO_FRAC: float = 0.01             # SOH 百分点转小数倍率
SOH_FRAC_TO_PCT: float = 100.0            # SOH 小数转百分点倍率


def celsius_to_kelvin(temp_c: float) -> float:
    """摄氏温度（°C）转开尔文温度（K）。"""
    return float(temp_c) + ZERO_CELSIUS_K


def kw_to_watts(power_kw: float) -> float:
    """功率 kW 转 W。"""
    return float(power_kw) * WATTS_PER_KW


def soh_pct_to_frac(damage_pct: float) -> float:
    """SOH 损伤百分点（例如 1.0 表示 1%）转为小数（0.01）。"""
    return float(damage_pct) * SOH_PCT_TO_FRAC


def soh_frac_to_pct(delta_soh_frac: float) -> float:
    """SOH 小数变化量（例如 0.01）转为百分点（1.0）。"""
    return float(delta_soh_frac) * SOH_FRAC_TO_PCT
