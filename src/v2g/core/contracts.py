"""B / T / G 三层统一接口契约与合并配置。

严格遵守架构分层：本模块只依赖标准库与 ``v2g.model``，不反向依赖
``twin`` / ``traffic`` / ``env`` / 策略模块。所有层间数据传递与合并实验
统一使用这里的数据契约。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from .model import Action, EVSpec


@dataclass(frozen=True)
class BatterySohEstimate:
    """B 层（电池侧）标准输出：SOH 观测、不确定度与边际老化信息。"""

    soh_est: float
    uncertainty: float
    marginal_aging_yuan_per_kwh: float
    calendar_rate_pct_per_h: float
    method: str = "B1"
    chemistry: str = "NMC"


@dataclass(frozen=True)
class TrafficRequest:
    """T 层（交通侧）标准输入：电价信号、站位节点与车队规模。"""

    n_ev: int = 20
    seed: int = 0
    zone_buses: Tuple[int, ...] = (18,)
    price_buy: Tuple[float, ...] = ()
    base_price_buy: Tuple[float, ...] = ()
    bus_prices: Dict[int, float] = field(default_factory=dict)
    station_capacities: Dict[int, int] = field(default_factory=dict)


@dataclass
class TrafficResponse:
    """T 层（交通侧）标准输出：车队行程 + 交通独立指标。

    ``fleet`` 可直接送入 ``V2GEnv``，实现交通侧对电网调度的无缝供给。
    """

    layer: str
    fleet: List[EVSpec]
    participation_rate: float
    mean_arrival_step: float
    mean_dwell_steps: float
    mean_wait_min: float
    max_queue_len: float
    road_density_veh_per_km: float
    congestion_index: float
    bus_shares: Dict[int, float] = field(default_factory=dict)
    arrival_hist: List[int] = field(default_factory=list)


@dataclass(frozen=True)
class GridDispatchSummary:
    """G 层（电网/调度侧）标准输出：经济、寿命、安全与服务指标。"""

    battery_layer: str
    traffic_layer: str
    grid_layer: str
    policy_name: str
    reward: float
    energy_cost: float
    aging_cost: float
    reserve_revenue: float
    shortfall_kwh: float
    violation_penalty: float
    v_min: float
    v_max: float
    max_loading: float
    mean_soh_loss_pct: float


@dataclass(frozen=True)
class MergeConfig:
    """D 层（合并阶段）标准实验配置。"""

    battery_layer: str = "B1"       # B0 / B1 / B2 / B4
    calendar_aging: bool = False    # B3 状态依赖日历老化开关
    chemistry: str = "NMC"          # B3 化学体系: LFP / NMC / LCO / NCA
    traffic_layer: str = "T0"       # T0 / T1 / T2 / T3
    grid_layer: str = "G0"          # G0 / G1 / G2 / G3
    policy_name: str = "mpc"        # rule / mpc / stochastic / sac / ppo / td3 / ddpg / qrdqn / hrl
    seed: int = 0
    n_ev: int = 20
    zone_buses: Tuple[int, ...] = (18,)
    health_envelope: bool = True
    aging_price: str = "binned"


class BatteryLayerProtocol(Protocol):
    """电池侧模块接口。"""

    def estimate_soh(self, features, cycle: float) -> BatterySohEstimate: ...


class TrafficLayerProtocol(Protocol):
    """交通侧模块接口。"""

    def generate_fleet(self, req: TrafficRequest) -> TrafficResponse: ...


class SchedulerProtocol(Protocol):
    """调度策略统一接口（规则 / MPC / 随机规划 / DRL 共用）。"""

    name: str

    def act(self, obs) -> Action: ...
