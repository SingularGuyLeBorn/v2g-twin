"""P3 电力市场结算规则定义（单阶段结算、日前-实时偏差清算、AGC 备用激活）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class TwoStageMarketSpec:
    """日前-实时两阶段电力市场参数定义。"""

    rt_buy_premium: float = 1.20     # 实时增购电价相对日前溢价倍率 [市场规则]
    rt_sell_discount: float = 0.80   # 实时富余回售折价倍率 [市场规则]
    imbalance_fee_cny_kwh: float = 0.05  # 偏差惩罚附加费（CNY/kWh）[市场规则]


def activate_agc_reserve(
    base_kw: float,
    up_kw: float,
    dn_kw: float,
    agc_signal: float,
) -> Tuple[float, float, float]:
    """按归一化 AGC 信号（-1..1）激活备用，返回 (实际请求功率 kW, 上调量 kW, 下调量 kW)。"""
    agc = float(agc_signal)
    if agc >= 0.0:
        up = agc * float(up_kw)
        return float(base_kw) - up, up, 0.0
    dn = (-agc) * float(dn_kw)
    return float(base_kw) + dn, 0.0, dn


def settle_two_stage_energy(
    p_da_kw: np.ndarray,
    p_rt_kw: np.ndarray,
    price_da_cny_kwh: np.ndarray,
    dt_hours: float = 0.25,
    spec: TwoStageMarketSpec | None = None,
) -> float:
    """计算两阶段能量购售电与偏差结算总成本（CNY）。"""
    m = spec or TwoStageMarketSpec()
    e_da = np.asarray(p_da_kw, dtype=np.float64) * float(dt_hours)
    e_rt = np.asarray(p_rt_kw, dtype=np.float64) * float(dt_hours)
    p = np.asarray(price_da_cny_kwh, dtype=np.float64)
    delta = e_rt - e_da
    cost_da = float(np.sum(e_da * p))
    cost_rt = float(
        np.sum(
            np.where(
                delta >= 0.0,
                delta * (p * m.rt_buy_premium + m.imbalance_fee_cny_kwh),
                delta * (p * m.rt_sell_discount - m.imbalance_fee_cny_kwh),
            )
        )
    )
    return cost_da + cost_rt
