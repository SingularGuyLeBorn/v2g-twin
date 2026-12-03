"""P3 交通侧需求与排队规则定义（T0 静态 / T1 双人群弹性 / T2 BPR 凸近似排队函数）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ...core.timebase import STEPS_PER_DAY_15MIN
from ..battery.battery_spec import DEFAULT_ZONE_BUS, EVBatteryUnitSpec, make_default_ev_fleet


@dataclass(frozen=True)
class TrafficRequest:
    """交通侧输入请求契约。"""

    n_ev: int = 20
    seed: int = 0
    zone_buses: Tuple[int, ...] = (DEFAULT_ZONE_BUS,)
    price_buy: Tuple[float, ...] = ()
    base_price_buy: Tuple[float, ...] = ()
    bus_prices: Dict[int, float] = field(default_factory=dict)
    station_capacities: Dict[int, int] = field(default_factory=dict)


@dataclass
class TrafficResponse:
    """交通侧输出契约（生成可直接送入单站环境的车队规格与交通指标）。"""

    layer: str
    fleet: List[EVBatteryUnitSpec]
    participation_rate: float
    mean_arrival_step: float
    mean_dwell_steps: float
    mean_wait_min: float
    max_queue_len: float
    road_density_veh_per_km: float
    congestion_index: float
    bus_shares: Dict[int, float] = field(default_factory=dict)
    arrival_hist: List[int] = field(default_factory=list)


def bpr_queue_wait_minutes(flow: float, capacity: float) -> Tuple[float, float]:
    """光滑 BPR（Bureau of Public Roads）四次方凸近似排队等待（分钟）与排队长度（辆）。"""
    cap = max(1.0, float(capacity))
    rho = max(0.0, float(flow) / cap)
    base_service_min = 6.0
    wait_min = base_service_min * (0.25 * (rho ** 2) + 1.8 * (rho ** 4))
    if rho >= 0.85:
        wait_min += 12.0 * ((rho - 0.85) / 0.15) ** 2
    q_len = max(0.0, float(flow) - cap) + 0.5 * (rho ** 2) * cap
    return float(wait_min), float(q_len)


def _bus_shares(fleet: Sequence[EVBatteryUnitSpec], zone_buses: Tuple[int, ...]) -> Dict[int, float]:
    n = max(1, len(fleet))
    counts = {int(b): 0 for b in zone_buses}
    for ev in fleet:
        counts[int(ev.bus)] = counts.get(int(ev.bus), 0) + 1
    return {b: round(c / n, 4) for b, c in counts.items()}


def _arrival_hist(fleet: Sequence[EVBatteryUnitSpec]) -> List[int]:
    hist = [0] * STEPS_PER_DAY_15MIN
    for ev in fleet:
        if 0 <= ev.arr_step < STEPS_PER_DAY_15MIN:
            hist[ev.arr_step] += 1
    return hist


def run_t0_static_traffic(req: TrafficRequest) -> TrafficResponse:
    """T0 基线静态到站抽样（无电价/排队反馈）。"""
    buses = tuple(req.zone_buses) or (DEFAULT_ZONE_BUS,)
    fleet = make_default_ev_fleet(n_ev=req.n_ev, seed=req.seed, bus=buses[0])
    if len(buses) > 1:
        fleet = [replace(ev, bus=buses[i % len(buses)]) for i, ev in enumerate(fleet)]
    return TrafficResponse(
        layer="T0",
        fleet=fleet,
        participation_rate=1.0,
        mean_arrival_step=float(np.mean([ev.arr_step for ev in fleet])),
        mean_dwell_steps=float(np.mean([ev.dep_step - ev.arr_step for ev in fleet])),
        mean_wait_min=0.0,
        max_queue_len=0.0,
        road_density_veh_per_km=round(req.n_ev / 3.0, 4),
        congestion_index=0.0,
        bus_shares=_bus_shares(fleet, buses),
        arrival_hist=_arrival_hist(fleet),
    )


def run_t1_elastic_traffic(
    req: TrafficRequest,
    price_elasticity: float = 4.5,
    commuter_ratio: float = 0.65,
) -> TrafficResponse:
    """T1 双人群电价弹性响应（刚性通勤延迟启充 + 弹性社会车移峰）。"""
    buses = tuple(req.zone_buses) or (DEFAULT_ZONE_BUS,)
    base_fleet = make_default_ev_fleet(n_ev=req.n_ev, seed=req.seed, bus=buses[0])
    if len(buses) > 1:
        base_fleet = [replace(ev, bus=buses[i % len(buses)]) for i, ev in enumerate(base_fleet)]
    if not req.price_buy:
        return run_t0_static_traffic(req)

    p_buy = np.asarray(req.price_buy, dtype=np.float64)
    p_base = np.asarray(req.base_price_buy, dtype=np.float64) if req.base_price_buy else np.full_like(p_buy, float(np.mean(p_buy)))
    rng = np.random.RandomState(req.seed + 77)
    kept: List[EVBatteryUnitSpec] = []
    for i, ev in enumerate(base_fleet):
        p_arr = float(p_buy[min(ev.arr_step, len(p_buy) - 1)])
        p_ref = float(p_base[min(ev.arr_step, len(p_base) - 1)])
        prob = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, price_elasticity * (p_arr - p_ref)))))
        if rng.uniform() > max(0.45, prob):
            continue
        is_commuter = (i / max(1, len(base_fleet))) < commuter_ratio
        if is_commuter and p_arr > p_ref:
            delay = min(4, int(round((p_arr - p_ref) * 6.0)))
            ev = replace(ev, arr_step=min(ev.dep_step - 8, ev.arr_step + delay))
        kept.append(ev)
    if not kept:
        kept = base_fleet[:1]
    return TrafficResponse(
        layer="T1",
        fleet=kept,
        participation_rate=len(kept) / max(1.0, float(len(base_fleet))),
        mean_arrival_step=float(np.mean([ev.arr_step for ev in kept])),
        mean_dwell_steps=float(np.mean([ev.dep_step - ev.arr_step for ev in kept])),
        mean_wait_min=0.0,
        max_queue_len=0.0,
        road_density_veh_per_km=round(len(kept) / 3.0, 4),
        congestion_index=0.0,
        bus_shares=_bus_shares(kept, buses),
        arrival_hist=_arrival_hist(kept),
    )
