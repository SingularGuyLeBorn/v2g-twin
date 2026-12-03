"""P3 信息结构与因果观测契约（分离真值与在线策略可用观测）。

设计原则：
1. Observation 携带显式整数时钟 ClockTick（day_idx, slot_idx, step_idx）；
2. ForecastWindow 仅包含因果历史预测（例如 7 日滑动平均光伏预测）；
3. 在线策略 act(obs) 消费 Observation；特权真值封装于 PrivilegedContext，专供离线训练期教师使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from ...core.timebase import ClockTick
from ..battery.battery_contracts import BatteryStateSohEstimate, BatteryStateTrue
from ..flexibility.flex_contracts import FlexBox, ServiceFlexBox


@dataclass(frozen=True)
class ForecastWindow:
    """因果未来视野预测窗口（含 7 日滑动平均光伏预测）。"""

    ev_arrival_forecast_kwh: np.ndarray      # (H, Z) EV 到达预测（注：来自 annual_365d_zea.npz 合成代理）
    fdl_forecast_unit: np.ndarray            # (H, Z) FDL 算力到达预测
    bdl_forecast_unit: np.ndarray            # (H, Z) BDL 算力到达预测
    idl_forecast_unit: np.ndarray            # (H, Z) IDL 算力到达预测
    feeder_load_forecast: np.ndarray         # (H,) 馈线常规负荷倍率预测
    pv_forecast_kw: np.ndarray               # (H,) 严格因果前 7 日同时段滑动光伏出力预测（kW）
    buy_price_cny_kwh: np.ndarray            # (H,) 当日已公布的 TOU 购电价（CNY/kWh）
    sell_price_cny_kwh: np.ndarray           # (H,) 当日已公布的 V2G 售电价（CNY/kWh）
    ambient_temp_c: np.ndarray               # (H,) 当日气象气温（CNY/°C）


@dataclass(frozen=True)
class GridObservation:
    """上一拍已观测到的馈线安全遥测摘要。"""

    prev_v_min_pu: float      # 上一拍全网最低节点电压（p.u.）
    prev_v_max_pu: float      # 上一拍全网最高节点电压（p.u.）
    prev_max_loading: float   # 上一拍全网最高支路负载率


@dataclass(frozen=True)
class Observation:
    """策略在决策时刻允许看到的完整因果观测包。"""

    clock: ClockTick                                 # 显式整数离散时钟（day_idx, slot_idx, step_idx）
    global_vec: np.ndarray                           # (10*Z + 12,) 集中式观测向量
    per_zone_mat: np.ndarray                         # (Z, 18) 分布式单区局部观测矩阵
    battery_est: BatteryStateSohEstimate             # 来自 P1 观测器的电池状态/SOH 估计
    battery_flex: FlexBox                            # 来自 P2 柔性求解器的电池物理功率盒
    service_flex: ServiceFlexBox                     # 边缘算力柔性盒
    grid_obs: GridObservation                        # 配电网遥测摘要
    day_ahead_slot: Dict[str, np.ndarray]            # 当前时段的日前基线包络字典
    belief_state: np.ndarray                         # (Z, 4) 卡尔曼信念状态
    raw_telemetry_norm: np.ndarray                   # (Z, 5) 含噪归一化遥测
    forecast_window: Optional[ForecastWindow] = None # 可选因果前瞻预测窗（MPC 用）


@dataclass(frozen=True)
class DispatchAction:
    """策略输出的物理设定点动作（P3 优化变量空间）。"""

    ev_kw: np.ndarray           # (Z,) EV 充放电交流功率设定点（kW，负=V2G 放电）
    service_unit: np.ndarray    # (Z,) 本地边缘算力处理速率设定点（unit/h）
    idl_mig_unit: np.ndarray    # (Z,) 跨区 IDL 迁移速率设定点（unit/h）
    vfc_unit: np.ndarray        # (Z,) 临时辅助雾计算 VFC 速率设定点（unit/h）


@dataclass(frozen=True)
class PrivilegedContext:
    """训练期特权上下文（专供 Oracle / OPD 教师在离线训练阶段使用）。"""

    battery_true: BatteryStateTrue                   # 内部真实电池状态
    future_ev_arrival_true: Optional[np.ndarray] = None
    future_pv_true: Optional[np.ndarray] = None
    future_load_true: Optional[np.ndarray] = None
    future_fdl_true: Optional[np.ndarray] = None
    future_bdl_true: Optional[np.ndarray] = None
    future_idl_true: Optional[np.ndarray] = None
    future_bg_load_true: Optional[np.ndarray] = None
