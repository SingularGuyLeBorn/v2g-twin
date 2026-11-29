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
    """B 层（电池侧）标准输出：SOH 观测、不确定度与边际老化信息。

    调度层只消费本结构，不关心 SOH 来自 PINN、PG-Mamba 还是简单真值加噪——
    这是"观测器可替换"的接缝。
    """

    soh_est: float                      # 健康度点估计（1.0 = 全新）
    uncertainty: float                  # 估计不确定度（用于 Conformal 保守收缩）
    marginal_aging_yuan_per_kwh: float  # 边际老化单价：多吞吐 1 kWh 折损多少元电池寿命
    calendar_rate_pct_per_h: float      # 日历老化速率（%/h，静置也在掉寿命）
    method: str = "B1"                  # 观测方法标签（B0 单循环 PINN / B1 全量 PINN / B2 序列 Mamba）
    chemistry: str = "NMC"              # 化学体系（决定 Arrhenius 日历老化参数）


@dataclass(frozen=True)
class TrafficRequest:
    """T 层（交通侧）标准输入：电价信号、站位节点与车队规模。"""

    n_ev: int = 20                                          # 车队规模
    seed: int = 0                                           # 随机种子（同种子同车队，保证对照实验公平）
    zone_buses: Tuple[int, ...] = (18,)                     # 充电站挂接的馈线节点
    price_buy: Tuple[float, ...] = ()                       # 现行购电价序列（车主决策依据）
    base_price_buy: Tuple[float, ...] = ()                  # 基准电价（Stackelberg 定价前的原价）
    bus_prices: Dict[int, float] = field(default_factory=dict)      # 分节点电价（T2 站位改派依据）
    station_capacities: Dict[int, int] = field(default_factory=dict)  # 各站桩数上限（排队容量）


@dataclass
class TrafficResponse:
    """T 层（交通侧）标准输出：车队行程 + 交通独立指标。

    ``fleet`` 可直接送入 ``V2GEnv``，实现交通侧对电网调度的无缝供给。
    """

    layer: str                          # 交通层档位标签（T0 静态 / T1 排队 / T2 改派 / T3 在途绕行）
    fleet: List[EVSpec]                 # 生成的车队行程表，可直接注入 V2GEnv
    participation_rate: float           # 车主参与率（电价激励下的弹性响应结果）
    mean_arrival_step: float            # 平均到站时刻（15 min 步）
    mean_dwell_steps: float             # 平均驻留时长（步）
    mean_wait_min: float                # 平均排队等待（分钟，T1+ 排队模型产出）
    max_queue_len: float                # 峰值队列长度
    road_density_veh_per_km: float      # 路网车流密度（CTM 元胞传输模型产出）
    congestion_index: float             # 拥堵指数（密度/临界密度）
    bus_shares: Dict[int, float] = field(default_factory=dict)   # 各节点分流比例
    arrival_hist: List[int] = field(default_factory=list)        # 逐时段到站计数直方图


@dataclass(frozen=True)
class GridDispatchSummary:
    """G 层（电网/调度侧）标准输出：经济、寿命、安全与服务指标。"""

    battery_layer: str      # 使用的电池层档位
    traffic_layer: str      # 使用的交通层档位
    grid_layer: str         # 使用的电网层档位
    policy_name: str        # 调度算法名
    reward: float           # 日总收益（元，负值=净成本；越大越好）
    energy_cost: float      # 购电成本（元）
    aging_cost: float       # 电池老化折旧（元）
    reserve_revenue: float  # 调频备用收入（元）
    shortfall_kwh: float    # 离站电量缺口（kWh，硬指标，理想为 0）
    violation_penalty: float  # 电网越限/违约罚款（元）
    v_min: float            # 馈线最低电压标幺值（安全下限 0.95）
    v_max: float            # 馈线最高电压标幺值（安全上限 1.05）
    max_loading: float      # 支路最大负载率
    mean_soh_loss_pct: float  # 车队平均 SOH 日损失（%）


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
