"""统一离散时间基与显式时钟节拍定义。

所有环境与观测器统一通过 ClockTick 与 TimebaseSpec 显式传递离散时间索引与节拍长度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# 15 分钟细粒度调度时间基（单站逐车栈默认：一天 96 步）
DT_15MIN_HOURS: float = 0.25
STEPS_PER_DAY_15MIN: int = 96

# 1 小时中粒度调度时间基（全年 365 天 10-ZEA 耦合栈默认：一天 24 步）
DT_1H_HOURS: float = 1.0
STEPS_PER_DAY_1H: int = 24


@dataclass(frozen=True)
class TimebaseSpec:
    """离散仿真时间基规格（不可变、可哈希）。"""

    name: str              # 时间基标识："15min" 或 "1h"
    dt_hours: float        # 单步时长（h）
    steps_per_day: int     # 每日步数

    def __post_init__(self) -> None:
        if self.dt_hours <= 0.0:
            raise ValueError(f"dt_hours 必须为正数，当前为 {self.dt_hours}")
        if self.steps_per_day <= 0:
            raise ValueError(f"steps_per_day 必须为正整数，当前为 {self.steps_per_day}")
        expected_day_hours = self.dt_hours * self.steps_per_day
        if abs(expected_day_hours - 24.0) > 1e-6:
            raise ValueError(
                f"时间基不满足一天 24 小时约束: dt_hours={self.dt_hours}, steps_per_day={self.steps_per_day}"
            )

    @property
    def dt_seconds(self) -> float:
        """单步时长（秒）。"""
        return self.dt_hours * 3600.0

    @classmethod
    def from_name(cls, name: str) -> "TimebaseSpec":
        """按标准名称构造时间基规格。"""
        key = name.strip().lower()
        if key == "15min":
            return cls(name="15min", dt_hours=DT_15MIN_HOURS, steps_per_day=STEPS_PER_DAY_15MIN)
        if key == "1h":
            return cls(name="1h", dt_hours=DT_1H_HOURS, steps_per_day=STEPS_PER_DAY_1H)
        raise ValueError(f"不支持的时间基名称: {name}（仅支持 15min 或 1h）")


@dataclass(frozen=True)
class ClockTick:
    """显式离散时钟节拍，随每步观测与量测传递。"""

    day_idx: int           # 当前仿真日序号（0 起始）
    slot_idx: int          # 当日内时段序号（0 .. steps_per_day - 1）
    step_idx: int          # 跨日累计总步序号（day_idx * steps_per_day + slot_idx）
    dt_hours: float        # 本步时长（h）
    steps_per_day: int     # 每日总步数

    @property
    def hour_of_day(self) -> float:
        """当前时刻对应的日内小时数（0.0 .. <24.0）。"""
        return self.slot_idx * self.dt_hours

    @property
    def sin_cos_day_phase(self) -> tuple[float, float]:
        """日周期正余弦相位编码，供神经网络特征使用。"""
        angle = 2.0 * math.pi * self.slot_idx / float(self.steps_per_day)
        return math.sin(angle), math.cos(angle)

    def sin_cos_year_phase(self, days_per_year: int = 365) -> tuple[float, float]:
        """年周期正余弦相位编码，供跨季节模型使用。"""
        angle = 2.0 * math.pi * (self.day_idx % days_per_year) / float(days_per_year)
        return math.sin(angle), math.cos(angle)

    def advance(self) -> "ClockTick":
        """向前推进一个离散步长并返回新节拍。"""
        next_step = self.step_idx + 1
        next_day, next_slot = divmod(next_step, self.steps_per_day)
        return ClockTick(
            day_idx=next_day,
            slot_idx=next_slot,
            step_idx=next_step,
            dt_hours=self.dt_hours,
            steps_per_day=self.steps_per_day,
        )
