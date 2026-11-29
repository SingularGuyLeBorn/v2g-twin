"""B3：状态依赖的日历老化模型（由 Stanford Joule 数据标定）。

读取 ``data/calendar_aging_fit.json`` 中按化学体系（或型号/温区细分）拟合的
Arrhenius + 幂律参数：
    L(t, T, SOC) = A25 * exp(-Ea/R * (1/T_K - 1/298.15)) * (SOC)^beta * t^alpha
求时间导数得到当前日龄 ``age_days``、``SOC`` 与温度 ``temp_c`` 下的日历损失率
``dL/dt``（百分点/天），换算成小时率 ``百分点/h = (dL/dt) / 24``，
可直接替代 ``AgingParams`` 的常数占位项 ``a_b``。
"""

import json
import math
from pathlib import Path
from typing import Optional
from ..core.paths import DATA_DIR

R_GAS = 8.314      # 气体常数（J/(mol·K)），Arrhenius 项用
T_REF = 298.15     # 参考温度 25 °C（K）；拟合参数 A25 即该温度下的速率基准


class CalendarAgingModel:
    """状态依赖日历老化速率模型（纯 Python/math，无 torch 依赖）。"""

    def __init__(self, chemistry: str = "NMC", age_days: float = 365.0,
                 fit_path: Optional[Path] = None,
                 subgroup: Optional[str] = None):
        if fit_path is None:
            fit_path = (
                DATA_DIR / "calendar_aging_fit.json"
            )
        with open(fit_path, encoding="utf-8") as f:
            data = json.load(f)

        self.chemistry = str(chemistry)
        self.age_days = max(1.0, float(age_days))

        by_chem = data.get("by_chemistry", {})
        by_sub = data.get("by_subgroup", {})
        if subgroup and subgroup in by_sub:
            p = by_sub[subgroup]["params"]
        elif self.chemistry in by_chem:
            p = by_chem[self.chemistry]["params"]
        else:
            p = data["overall"]["params"]

        self.a25 = float(p["A25"])        # 25 °C 基准速率系数
        self.ea = float(p["Ea_j_per_mol"])  # 表观活化能（J/mol）：温度加速的强弱
        self.alpha = float(p["alpha"])    # 时间幂指数（<1，老化随日历时间减速）
        self.beta = float(p["beta"])      # SOC 幂指数（>0，高荷电加速日历老化）

    def cumulative_loss_pct(self, soc: float, temp_c: float,
                            age_days: Optional[float] = None) -> float:
        """累计日历容量损失（百分点）。"""
        t = self.age_days if age_days is None else max(1e-6, float(age_days))
        tk = float(temp_c) + 273.15
        z = min(max(float(soc), 0.05), 1.0)
        return (
            self.a25
            * math.exp(-self.ea / R_GAS * (1.0 / tk - 1.0 / T_REF))
            * (z ** self.beta)
            * (t ** self.alpha)
        )

    def rate_pct_per_day(self, soc: float, temp_c: float,
                         age_days: Optional[float] = None) -> float:
        """瞬时日历老化速率 dL/dt，单位 百分点/天。"""
        t = self.age_days if age_days is None else max(1.0, float(age_days))
        tk = float(temp_c) + 273.15
        z = min(max(float(soc), 0.05), 1.0)
        # dL/dt = A25 · exp(-Ea/R·(1/T - 1/T_ref)) · SOC^β · α·t^(α-1)
        return (
            self.a25
            * math.exp(-self.ea / R_GAS * (1.0 / tk - 1.0 / T_REF))
            * (z ** self.beta)
            * self.alpha
            * (t ** (self.alpha - 1.0))
        )

    def rate_pct_per_hour(self, soc: float, temp_c: float,
                          age_days: Optional[float] = None) -> float:
        """换算为 百分点/h，与 ``v2g/twin.py`` 的 ``a_b`` 单位一致。"""
        return self.rate_pct_per_day(soc, temp_c, age_days) / 24.0
