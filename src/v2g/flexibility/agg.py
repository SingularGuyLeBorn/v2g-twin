"""聚合器：柔性盒叠加、边际报价与实发功率分摊。

最小闭环用盒近似：各车功率上下界直接相加。它可能高估真实可行域，
因此分区功率还要再过一遍配电网可行区间；完整版本应换成保能量的多面体
内近似。
"""

from dataclasses import dataclass
from typing import List

from .flex import FlexBox


@dataclass
class Aggregated:
    """一个聚合区的柔性汇总：站级可行功率区间 + 车辆分摊顺序。"""

    lo_kw: float          # 站级功率下界（各可行车下界之和）
    hi_kw: float          # 站级功率上界
    boxes: List[FlexBox]  # 参与聚合的可行车辆盒
    order: List[int]      # 按边际老化价 c_deg 从低到高的下标（ Merit-order 分摊顺序）


def aggregate(boxes: List[FlexBox]) -> Aggregated:
    """可行车求和；不可行车不参与。"""
    feasible = [b for b in boxes if b.feasible]
    lo = sum(b.lo_kw for b in feasible)
    hi = sum(b.hi_kw for b in feasible)
    order = sorted(
        range(len(feasible)),
        key=lambda i: (feasible[i].c_deg, feasible[i].index),
    )
    return Aggregated(lo_kw=lo, hi_kw=hi, boxes=feasible, order=order)


def allocate(total_kw: float, agg: Aggregated) -> List[float]:
    """把分区总功率分到各车，优先用边际老化价低的电池。

    每辆车从“最接近零”的可行点出发，再按净需求同向加减。这样 0 kW
    不会分成一辆 +7 kW、一辆 −7 kW 的互充互放。
    """
    if not agg.boxes:
        return []
    target = min(max(total_kw, agg.lo_kw), agg.hi_kw)
    # 起点取每车"最接近零"的可行点（盒子可能整体为负/为正，不能简单取 0）
    p = [min(max(0.0, b.lo_kw), b.hi_kw) for b in agg.boxes]
    base = sum(p)
    remaining = target - base

    # 先满足离站缺口，再按老化价排序；放电时优先动没有缺口的车。
    if remaining >= 0.0:
        priority = sorted(
            agg.order,
            key=lambda i: (agg.boxes[i].gap_kwh <= 0.1,
                           agg.boxes[i].c_deg, agg.boxes[i].index),
        )
    else:
        priority = sorted(
            agg.order,
            key=lambda i: (agg.boxes[i].gap_kwh > 0.1,
                           agg.boxes[i].c_deg, agg.boxes[i].index),
        )

    if remaining >= 0.0:
        for i in priority:
            if remaining <= 1e-12:
                break
            head = agg.boxes[i].hi_kw - p[i]
            add = min(remaining, max(0.0, head))
            p[i] += add
            remaining -= add
        # 兜底：正向优先序未分完时反向再扫一遍（处理浮点边界残留）
        if remaining > 1e-9:
            for i in reversed(priority):
                head = agg.boxes[i].hi_kw - p[i]
                add = min(remaining, max(0.0, head))
                p[i] += add
                remaining -= add
                if remaining <= 1e-9:
                    break
    else:
        remaining = -remaining
        for i in priority:
            if remaining <= 1e-12:
                break
            head = p[i] - agg.boxes[i].lo_kw
            red = min(remaining, max(0.0, head))
            p[i] -= red
            remaining -= red
        if remaining > 1e-9:
            for i in reversed(priority):
                head = p[i] - agg.boxes[i].lo_kw
                red = min(remaining, max(0.0, head))
                p[i] -= red
                remaining -= red
                if remaining <= 1e-9:
                    break
    return p


def headroom(agg: Aggregated, p: List[float]):
    """给定基础功率，返回 ``(up_kw, dn_kw)`` 备用空间。

    向上备用 = 各车减功率余量之和（电网缺电时车队少取电）；
    向下备用 = 各车增功率余量之和（电网消纳过剩时车队多取电）。
    """
    up = sum(max(0.0, p[i] - b.lo_kw) for i, b in enumerate(agg.boxes))
    dn = sum(max(0.0, b.hi_kw - p[i]) for i, b in enumerate(agg.boxes))
    return up, dn


def marginal_price(agg: Aggregated, p: List[float]) -> float:
    """下一 kW 充电对应的边际老化价（元/kWh）。

    即 merit-order 队列里第一个还有充电余量的车的 c_deg——
    站级报价的定价基础。
    """
    for i in agg.order:
        b = agg.boxes[i]
        if b.hi_kw - p[i] > 1e-9:
            return b.c_deg
    return max((b.c_deg for b in agg.boxes), default=0.0)
