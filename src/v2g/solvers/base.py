"""P3 调度求解器基础抽象、策略注册表与墙钟超时安全回退装饰器。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np

from ..core.protocols import Policy


@dataclass(frozen=True)
class PolicySpecMeta:
    """调度策略元信息：标注路线（embedded / projected）、是否含特权信息与支持栈。"""

    name: str
    family: str
    style: Literal["embedded", "projected"]
    stack: Literal["annual", "single_station", "both"] = "annual"
    uses_privileged_info: bool = False
    description: str = ""


class PolicyRegistry:
    """可注册、可复现的调度策略全局注册表。"""

    def __init__(self) -> None:
        self._factories: Dict[str, Callable[..., Policy]] = {}
        self._meta: Dict[str, PolicySpecMeta] = {}

    def register(self, meta: PolicySpecMeta, factory: Callable[..., Policy]) -> None:
        """注册一个策略构造器及元信息。"""
        self._factories[meta.name] = factory
        self._meta[meta.name] = meta

    def create(self, name: str, **kwargs: Any) -> Policy:
        """按名称实例化策略对象。"""
        if name not in self._factories:
            raise KeyError(f"未注册的调度策略: {name}（可选: {sorted(self._factories)}）")
        return self._factories[name](**kwargs)

    def get_meta(self, name: str) -> PolicySpecMeta:
        """查询策略元信息。"""
        return self._meta[name]

    def list_names(self, stack: Optional[str] = None, include_privileged: bool = True) -> List[str]:
        """按栈与特权过滤返回策略名称列表。"""
        out = []
        for n, m in self._meta.items():
            if stack is not None and m.stack not in (stack, "both"):
                continue
            if not include_privileged and m.uses_privileged_info:
                continue
            out.append(n)
        return sorted(out)


GLOBAL_POLICY_REGISTRY = PolicyRegistry()


class WallClockTimedPolicy:
    """通用墙钟超时回退装饰器：若主求解器超时或异常，则自动切至因果安全回退策略。"""

    def __init__(
        self,
        primary: Policy,
        fallback: Policy,
        timeout_s: float = 0.25,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.timeout_s = float(timeout_s)
        self.name = f"{getattr(primary, 'name', 'primary')}_timed"
        self.style = getattr(primary, "style", "embedded")
        self.timeout_count = 0
        self.call_count = 0

    def act(self, obs: Any) -> np.ndarray:
        """计时调用主策略；若超时或抛出异常则返回回退动作。"""
        self.call_count += 1
        t0 = time.perf_counter()
        try:
            act = self.primary.act(obs)
            if (time.perf_counter() - t0) > self.timeout_s:
                self.timeout_count += 1
                return np.asarray(self.fallback.act(obs), dtype=np.float64)
            return np.asarray(act, dtype=np.float64)
        except Exception:
            self.timeout_count += 1
            return np.asarray(self.fallback.act(obs), dtype=np.float64)
