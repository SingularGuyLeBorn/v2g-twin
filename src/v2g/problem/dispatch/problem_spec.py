"""P3 优化调度问题统一规格（ProblemSpec）：不可变、可序列化、可哈希。

LedgerSpec 与 ConstraintSpec 显式实名定义全部账本单价、分摊系数与安全约束参数，
并逐项注明来源，确保所有算法在统一 ProblemSpec 上公平评测。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import FrozenSet, Literal

from ...core.timebase import TimebaseSpec


@dataclass(frozen=True)
class LedgerSpec:
    """P3 调度真值账本全部单价与分摊系数（CNY）。"""

    v_loss_cny_per_pt: float = 1600.0            # 60 kWh 整包每损失 1 pct SOH 折寿估值 [文献典型值]
    c_dev_ev_cny_kwh: float = 0.22               # EV 功率偏离日前基准惩罚（CNY/kWh）[文献典型值]
    c_dev_sv_cny_unit: float = 0.018             # 本地算力偏离日前基准惩罚（CNY/unit）[工程整定]
    c_bdl_backlog_cny: float = 0.032             # BDL 队列积压持有成本（CNY/unit/h）[工程整定]
    c_idl_migration_cny: float = 0.022           # IDL 跨区迁移成本（CNY/unit）[工程整定]
    c_vfc_support_cny: float = 0.048             # VFC 临时辅助算力调用成本（CNY/unit）[工程整定]
    c_fdl_miss_cny: float = 1.60                 # 关键任务 FDL 丢弃罚金（CNY/unit）[压力测试假设]
    c_idl_miss_cny: float = 0.42                 # 交互任务 IDL 丢弃罚金（CNY/unit）[压力测试假设]
    c_ev_unserved_cny_kwh: float = 2.60          # 未满足 EV 充电需求缺口罚金（CNY/kWh）[压力测试假设]
    c_feeder_viol_cny: float = 420.0             # 配电网越限基准罚金系数（CNY）[压力测试假设]
    feeder_volt_viol_mult: float = 40.0          # 电压越限（p.u.）放大倍率 [工程整定]
    feeder_load_viol_mult: float = 8.0           # 支路热稳越限放大倍率 [工程整定]
    ev_unserved_drop_ratio: float = 0.35         # 当步未满足充电需求流失比例（其余结转）[压力测试假设]
    ev_residual_carry_ratio: float = 0.65        # 当步未满足充电需求结转至下一拍比例（1 - drop）[压力测试假设]
    ev_residual_cap_mult: float = 2.2            # 充电残余压力队列封顶倍率（相对 max_ev_charge_kw）[压力测试假设]
    deg_cost_allocation_factor: float = 0.55     # 车队总老化成本归属于站内调度账本的分摊系数 [压力测试假设]
    # --- 单站 15 min 栈账本单价 ---
    single_station_departure_shortfall_cny_kwh: float = 20.0   # 离站电量缺口违约罚金（CNY/kWh）[压力测试假设]
    single_station_feeder_viol_cny_pu: float = 500.0           # 单站馈线电压/热稳违约罚金 [压力测试假设]
    single_station_clawback_mult: float = 2.0                  # 备用交付不足回扣罚金倍率 [市场规则]


@dataclass(frozen=True)
class ConstraintSpec:
    """P3 物理与安全约束边界陈述（F_batt ∩ F_grid ∩ F_svc）。"""

    v_min_pu: float = 0.940                  # 配电网母线最低允许电压（p.u.）[电网安全红线]
    v_max_pu: float = 1.060                  # 配电网母线最高允许电压（p.u.）[电网安全红线]
    max_branch_loading: float = 1.00         # 支路热稳最大允许负载率（S / S_rate）[电网安全红线]
    allow_v2g: bool = True                   # 是否允许受控 V2G 反向馈电
    use_health_twin: bool = True             # 是否启用电池电热降额与老化价格反馈
    use_safety_shield: bool = True           # 是否在环境内启用两级硬安全护盾
    audit_ac_power_flow: bool = False        # 是否每步执行精确前推回代 AC 潮流事后审计
    legacy_soc_drain: bool = False           # False=仅按实际充放电净能量更新 SOC；True=包含到达能耗直扣模式
    continuous_across_days: bool = True      # True=全状态跨日连续演化；False=午夜重置队列与 SOC


@dataclass(frozen=True)
class ProjectionSpec:
    """内置安全护盾投影语义与 RL 干预惩罚配置（标准内置护盾 MDP 语义）。"""

    rule: Literal["nearest_point", "relief_lp"] = "relief_lp"
    intervention_price_lambda: float = 0.05  # 奖励干预惩罚系数 λ：reward = -cost(a_exec) - λ*||a_raw - a_exec||²


@dataclass(frozen=True)
class DataSplitSpec:
    """全年 365 天训练/测试集切分规格（前 259 天训练，后 106 天独立测试）。"""

    n_train_days: int = 259                  # 前 259 天用于离线/RL 训练
    n_test_days: int = 106                   # 后 106 天严格留出作为未见测试轨
    total_days: int = 365


@dataclass(frozen=True)
class ProblemSpec:
    """P3 优化调度问题完整不可变规格（用于统一基准与公平比较）。"""

    timebase: str = "1h"                                         # "15min" | "1h"
    fidelity: str = "aggregate"                                  # "per_ev" | "aggregate"
    horizon_days: int = 365                                      # 1 | 30 | 365
    n_zones: int = 10                                            # 聚合区数量 Z
    capabilities: FrozenSet[str] = field(
        default_factory=lambda: frozenset({"v2g", "health_feedback", "edge_compute", "feeder_shield"})
    )
    constraints: ConstraintSpec = field(default_factory=ConstraintSpec)
    ledger: LedgerSpec = field(default_factory=LedgerSpec)
    projection: ProjectionSpec = field(default_factory=ProjectionSpec)
    data_split: DataSplitSpec = field(default_factory=DataSplitSpec)
    obs_noise_scale: float = 1.0                                 # ICT 量测噪声倍率
    packet_drop_rate: float = 0.0                                # 云-边通信丢包率
    seed: int = 0

    @property
    def timebase_spec(self) -> TimebaseSpec:
        """返回对应的离散时间基规格对象。"""
        return TimebaseSpec.from_name(self.timebase)

    def to_json(self) -> str:
        """序列化为规范 JSON 字符串（capabilities 排序以保证可复现哈希）。"""
        d = asdict(self)
        d["capabilities"] = sorted(self.capabilities)
        return json.dumps(d, ensure_ascii=False, sort_keys=True, indent=2)


def make_annual_case_spec(
    case: str = "B",
    n_zones: int = 10,
    seed: int = 0,
    obs_noise_scale: float = 1.0,
    packet_drop_rate: float = 0.0,
    audit_ac_power_flow: bool = False,
) -> ProblemSpec:
    """构建标准全年基准 ProblemSpec（Case A–D 显式声明物理能力与信息边界）。

    - Case A: 单向受控充电现状基线（禁用 V2G 馈电与健康反馈）；
    - Case B: 全能力基线（启用 V2G + 电热健康孪生 + 边缘算力 + 两级安全护盾）；
    - Case C: 高通信损伤与量测噪声压力测试（默认 noise=1.8, drop=0.15）；
    - Case D: 高维多区域扩展基准（支持 Z ∈ {4, 6, 8, 10, 15, 20}）。
    """
    key = case.strip().upper()
    if key == "A":
        caps = frozenset({"edge_compute", "feeder_shield"})
        con = ConstraintSpec(
            allow_v2g=False,
            use_health_twin=False,
            use_safety_shield=True,
            audit_ac_power_flow=audit_ac_power_flow,
        )
    elif key in {"B", "C", "D"}:
        caps = frozenset({"v2g", "health_feedback", "edge_compute", "feeder_shield"})
        con = ConstraintSpec(
            allow_v2g=True,
            use_health_twin=True,
            use_safety_shield=True,
            audit_ac_power_flow=audit_ac_power_flow,
        )
        if key == "C":
            obs_noise_scale = max(obs_noise_scale, 1.8)
            packet_drop_rate = max(packet_drop_rate, 0.15)
    else:
        raise ValueError(f"未知 Case 标识: {case}（仅支持 A / B / C / D）")
    return ProblemSpec(
        timebase="1h",
        fidelity="aggregate",
        horizon_days=365,
        n_zones=int(n_zones),
        capabilities=caps,
        constraints=con,
        obs_noise_scale=float(obs_noise_scale),
        packet_drop_rate=float(packet_drop_rate),
        seed=int(seed),
    )
