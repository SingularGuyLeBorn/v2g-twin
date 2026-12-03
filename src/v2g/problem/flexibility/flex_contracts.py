"""P2 柔性计算标准输出契约（P1 电池估计 → P3 电网调度之间的接缝）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


class InfeasibleFlexibilityError(RuntimeError):
    """按当前电池状态与爬坡能力已无法在离站前达到目标 SOC。"""


@dataclass(frozen=True)
class EVFlexBox:
    """单辆 EV 在当前步的可行功率盒与边际老化价（逐车保真度）。"""

    index: int             # 车队内车辆编号
    bus: int               # 挂接的馈线母线编号
    lo_kw: float           # 本步交流功率下界（负值表示允许 V2G 放电）
    hi_kw: float           # 本步交流功率上界（kW）
    c_deg: float           # 当前边际折寿单价（CNY/kWh）
    e_now_kwh: float       # 当前估计可用储能（kWh）
    gap_kwh: float         # 距离站目标的能量缺口（kWh）
    feasible: bool = True  # False 表示已确定无法在离站前达标


@dataclass(frozen=True)
class FlexBox:
    """P2 统一柔性盒契约（数组形式 (M,)，同时支持单站与多区聚合）。"""

    lo_kw: np.ndarray      # (M,) 功率下界（负值表示允许 V2G）
    hi_kw: np.ndarray      # (M,) 功率上界（含热/电压/SOC 降额）
    c_deg: np.ndarray      # (M,) 边际折寿单价（CNY/kWh）
    gap_kwh: np.ndarray    # (M,) 离站/服务缺口（kWh）
    feasible: np.ndarray   # (M,) bool，不可行即告警

    def __post_init__(self) -> None:
        for fname in ("lo_kw", "hi_kw", "c_deg", "gap_kwh"):
            arr = np.asarray(getattr(self, fname), dtype=np.float64).reshape(-1).copy()
            arr.setflags(write=False)
            object.__setattr__(self, fname, arr)
        feas = np.asarray(self.feasible, dtype=bool).reshape(-1).copy()
        feas.setflags(write=False)
        object.__setattr__(self, "feasible", feas)


@dataclass
class AggregatedFlex:
    """单个聚合区的逐车柔性汇总：站级可行功率区间 + Merit-order 分摊顺序。"""

    lo_kw: float              # 站级功率下界（各可行车下界之和）
    hi_kw: float              # 站级功率上界
    boxes: List[EVFlexBox]    # 参与聚合的可行车辆盒
    order: List[int]          # 按边际折寿价 c_deg 升序排列的下标


@dataclass(frozen=True)
class ServiceFlexBox:
    """边缘算力柔性盒（P3 算力-电力耦合约束契约）。"""

    s_lo_unit: np.ndarray              # (Z,) 本地算力处理速率下界（unit/h）
    s_hi_unit: np.ndarray              # (Z,) 本地算力处理速率上界（unit/h）
    mig_hi_unit: np.ndarray            # (Z,) IDL 跨区迁移预算上限（unit/h）
    vfc_hi_unit: np.ndarray            # (Z,) VFC 临时辅助算力上限（unit/h）
    marginal_kw_per_unit: np.ndarray   # (Z,) 边际算力-电力转换系数 dg/dS（kW/unit）


@dataclass
class DayAheadEnvelope:
    """向各 ZEA 发布的 24 小时日前基线包络 u^DA 与基线状态锚点 x_bar^DA。"""

    p_ref_ch: np.ndarray          # (T, Z) EV 充电参考功率（kW）
    s_ref: np.ndarray             # (T, Z) 边缘算力参考速率（unit/h）
    u_ch_lo: np.ndarray           # (T, Z) EV 功率下界（kW）
    u_ch_hi: np.ndarray           # (T, Z) EV 功率上界（kW）
    u_sv_hi: np.ndarray           # (T, Z) 边缘算力上限（unit/h）
    u_tot: np.ndarray             # (T, Z) 共享区域配变接入上限（kW）
    r_down_ch: np.ndarray         # (T, Z) 充电下调备用裕度（kW）
    r_up_ch: np.ndarray           # (T, Z) 充电上调备用裕度（kW）
    r_down_sv: np.ndarray         # (T, Z) 算力下调备用裕度（unit/h）
    r_up_sv: np.ndarray           # (T, Z) 算力上调备用裕度（unit/h）
    b_mig_bar: np.ndarray         # (T, Z) 发布的跨区 IDL 迁移预算（unit/h）
    x_bar_da: np.ndarray          # (T, Z, 4) 归一化日前基线状态锚点
    feeder_feasible_rate: float   # 日前 24 时段馈线可行比例
    offline_time_s: float         # 日前离线求解耗时（s）
    sampled_history_days: tuple = ()  # 实际抽样使用的历史日序号（用于因果审计，必须严格 < day_idx）

    def at_slot(self, slot_idx: int) -> Dict[str, np.ndarray]:
        """提取第 slot_idx 个小时的日前包络字典。"""
        return {
            "p_ref_ch": self.p_ref_ch[slot_idx],
            "s_ref": self.s_ref[slot_idx],
            "u_ch_lo": self.u_ch_lo[slot_idx],
            "u_ch_hi": self.u_ch_hi[slot_idx],
            "u_sv_hi": self.u_sv_hi[slot_idx],
            "u_tot": self.u_tot[slot_idx],
            "r_down_ch": self.r_down_ch[slot_idx],
            "r_up_ch": self.r_up_ch[slot_idx],
            "r_down_sv": self.r_down_sv[slot_idx],
            "r_up_sv": self.r_up_sv[slot_idx],
            "b_mig_bar": self.b_mig_bar[slot_idx],
            "x_bar_da": self.x_bar_da[slot_idx],
        }
