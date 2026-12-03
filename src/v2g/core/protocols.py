"""跨层通用抽象协议（Protocol），打破问题层与求解器层的循环依赖。

按照重构设计文档：
- problem 层仅依赖本模块的 Protocol，不 import 任何 solvers 实现；
- solvers 层实现这些 Protocol；
- runtime 层负责将具体实现注入问题实例并运行闭环。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ProjectionResult:
    """安全护盾投影的标准返回结构。"""

    a_exec: np.ndarray           # 投影后实际执行的合法动作
    intervention_norm: float     # 干预幅度 ||a_raw - a_exec||_2
    triggered: bool              # 本步是否实际触发了裁剪或缓解 LP
    stage1_triggered: bool = False  # Stage 1 解析包络/电池护盾是否触发
    stage2_triggered: bool = False  # Stage 2 馈线电压/支路缓解 LP 是否触发


@runtime_checkable
class Observer(Protocol):
    """P1 电池状态与健康度观测器协议。

    契约约束：estimate() 仅消费外部可见的 BatteryMeasurement，返回 BatteryStateSohEstimate，
    与环境内部的 BatteryStateTrue 保持信息隔离。
    """

    method: str

    def reset(self, context: Any = None) -> None:
        """重置内部滤波器、历史序列窗口与校准器状态。"""
        ...

    def estimate(self, measurement: Any) -> Any:
        """基于当前可观测量测输出 BatteryStateSohEstimate。"""
        ...


@runtime_checkable
class FlexSolver(Protocol):
    """P2 电池柔性计算求解器协议。"""

    def compute(self, estimate: Any, spec: Any) -> Any:
        """将 BatteryStateSohEstimate 翻译为电网可读的 FlexBox。"""
        ...


@runtime_checkable
class Policy(Protocol):
    """P3 调度策略协议（统一内嵌式 embedded 与投影式 projected 两类路线）。"""

    name: str
    style: str  # "embedded"（内嵌约束）或 "projected"（投影式，依赖 env 护盾）

    def act(self, obs: Any) -> np.ndarray:
        """根据因果观测输出原始动作 a_raw。"""
        ...


@runtime_checkable
class Projection(Protocol):
    """环境内置安全护盾协议（通过依赖注入接入 P3 问题实例）。"""

    def project(self, a_raw: np.ndarray, flex: Any, grid: Any) -> ProjectionResult:
        """将候选动作投影到 F_batt ∩ F_grid ∩ F_svc 可行域交集。"""
        ...
