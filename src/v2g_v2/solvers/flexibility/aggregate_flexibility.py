"""P2 聚合车队柔性汇总、Merit-order 功率分摊、备用空间与边际报价计算。"""

from __future__ import annotations

from typing import List, Tuple

from ...problem.flexibility.flex_contracts import AggregatedFlex, EVFlexBox


def aggregate_ev_boxes(boxes: List[EVFlexBox]) -> AggregatedFlex:
    """将可行单车柔性盒汇总为站级功率区间与按 c_deg 升序的 Merit-order 序列。"""
    feasible = [b for b in boxes if b.feasible]
    lo = sum(b.lo_kw for b in feasible)
    hi = sum(b.hi_kw for b in feasible)
    order = sorted(range(len(feasible)), key=lambda i: (feasible[i].c_deg, feasible[i].index))
    return AggregatedFlex(lo_kw=lo, hi_kw=hi, boxes=feasible, order=order)


def allocate_zone_power(total_kw: float, agg: AggregatedFlex) -> List[float]:
    """将聚合区总功率分摊至各辆 EV，优先使用边际老化价最低的电池。"""
    if not agg.boxes:
        return []
    target = min(max(float(total_kw), agg.lo_kw), agg.hi_kw)
    p = [min(max(0.0, b.lo_kw), b.hi_kw) for b in agg.boxes]
    remaining = target - sum(p)

    if remaining >= 0.0:
        priority = sorted(agg.order, key=lambda i: (agg.boxes[i].gap_kwh <= 0.1, agg.boxes[i].c_deg, agg.boxes[i].index))
        for i in priority:
            if remaining <= 1e-12:
                break
            add = min(remaining, max(0.0, agg.boxes[i].hi_kw - p[i]))
            p[i] += add
            remaining -= add
        if remaining > 1e-9:
            for i in reversed(priority):
                add = min(remaining, max(0.0, agg.boxes[i].hi_kw - p[i]))
                p[i] += add
                remaining -= add
                if remaining <= 1e-9:
                    break
    else:
        remaining = -remaining
        priority = sorted(agg.order, key=lambda i: (agg.boxes[i].gap_kwh > 0.1, agg.boxes[i].c_deg, agg.boxes[i].index))
        for i in priority:
            if remaining <= 1e-12:
                break
            red = min(remaining, max(0.0, p[i] - agg.boxes[i].lo_kw))
            p[i] -= red
            remaining -= red
        if remaining > 1e-9:
            for i in reversed(priority):
                red = min(remaining, max(0.0, p[i] - agg.boxes[i].lo_kw))
                p[i] -= red
                remaining -= red
                if remaining <= 1e-9:
                    break
    return p


def compute_fleet_headroom(agg: AggregatedFlex, p: List[float]) -> Tuple[float, float]:
    """给定各车基准功率，返回 (up_kw, dn_kw) 聚合备用裕度。"""
    up = sum(max(0.0, p[i] - b.lo_kw) for i, b in enumerate(agg.boxes))
    dn = sum(max(0.0, b.hi_kw - p[i]) for i, b in enumerate(agg.boxes))
    return float(up), float(dn)


def compute_marginal_fleet_price(agg: AggregatedFlex, p: List[float]) -> float:
    """下一 kW 充电对应的边际老化价（CNY/kWh）。"""
    for i in agg.order:
        b = agg.boxes[i]
        if b.hi_kw - p[i] > 1e-9:
            return b.c_deg
    return max((b.c_deg for b in agg.boxes), default=0.0)
