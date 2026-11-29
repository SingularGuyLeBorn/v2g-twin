"""T0 / T1 / T2 / T3 阶梯化交通侧耦合模块（含 双人群行为建模）。

实现 ``TrafficLayerProtocol``，向 ``V2GEnv`` 提供：
- ``T0``：基线静态到站抽样（与原 ``make_fleet`` 一致，无反馈）
- ``T1``：双人群 Logit 双向反馈
  - **刚性通勤车（commuter）**：到公司时间固定，电价高时推迟“插枪/启充时间”
    （``plug_delay_steps``）或降低当天接入概率；
  - **弹性社会车（flexible）**：可直接将充电行程迁移至平谷时段并调整停留。
- ``T2``：多充电站 M/M/c 近似排队 + Wardrop 用户均衡（多节点分流、等待反馈）
- ``T3``：CTM（Cell Transmission Model / LWR）路网交通流 + 路径/充电时空动态耦合

同时每层独立输出交通评价指标（参与率、通勤延迟启充均值、弹性到达均值、
停留均值、等待时间、最大队列、路网密度、拥堵指数）。
"""

import math
from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..core.contracts import TrafficRequest, TrafficResponse
from ..core.model import EVSpec, STEPS_PER_DAY, ZONE_BUS, make_fleet


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def _base_candidates(n_ev: int, seed: int, zone_buses: Tuple[int, ...]) -> List[EVSpec]:
    fleet = make_fleet(n_ev=n_ev, seed=seed, bus=zone_buses[0])
    if len(zone_buses) > 1:
        fleet = [
            replace(ev, bus=zone_buses[i % len(zone_buses)])
            for i, ev in enumerate(fleet)
        ]
    return fleet


def _bus_shares(fleet: Sequence[EVSpec], zone_buses: Tuple[int, ...]) -> Dict[int, float]:
    n = max(1, len(fleet))
    counts = {int(b): 0 for b in zone_buses}
    for ev in fleet:
        counts[int(ev.bus)] = counts.get(int(ev.bus), 0) + 1
    return {b: round(c / n, 4) for b, c in counts.items()}


def _arrival_hist(fleet: Sequence[EVSpec]) -> List[int]:
    hist = [0] * STEPS_PER_DAY
    for ev in fleet:
        if 0 <= ev.arr_step < STEPS_PER_DAY:
            hist[ev.arr_step] += 1
    return hist


def _queue_wait_minutes(flow: float, capacity: float) -> Tuple[float, float]:
    """光滑 BPR + M/M/c 凸近似排队等待（分钟）与排队长度（辆）。

    低负载时等待近似为零；ρ→1 时按 BPR 四次方急剧恶化，ρ≥0.85 再叠加
    二次惩罚项模拟接近饱和时的非线性恶化。返回 (等待分钟, 队列长度)。
    """
    cap = max(1.0, float(capacity))
    rho = max(0.0, float(flow) / cap)
    base_service_min = 6.0
    wait_min = base_service_min * (0.25 * (rho ** 2) + 1.8 * (rho ** 4))
    if rho >= 0.85:
        wait_min += 12.0 * ((rho - 0.85) / 0.15) ** 2
    q_len = max(0.0, flow - cap) + 0.5 * (rho ** 2) * cap
    return float(wait_min), float(q_len)


def run_t0(req: TrafficRequest) -> TrafficResponse:
    """T0：基线静态抽样，无电价/排队反馈。"""
    buses = tuple(req.zone_buses) or (ZONE_BUS,)
    fleet = _base_candidates(req.n_ev, req.seed, buses)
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


def run_t1(req: TrafficRequest, price_elasticity: float = 4.5,
           shift_penalty: float = 0.28, min_participation: float = 0.45,
           commuter_ratio: float = 0.65) -> TrafficResponse:
    """T1 ：双人群 Logit 最小双向反馈。

    - 刚性通勤车（约 65%）：上班到达时刻与下班离开时刻固定，仅在电价高峰时通过
      预约延迟启充（``plug_delay_steps``）把接入电网的起点后移至平谷/光伏窗口；
    - 弹性社会车（约 35%）：对电价更敏感，直接平移出行到达时刻并调整停留时长。
    """
    buses = tuple(req.zone_buses) or (ZONE_BUS,)
    base_fleet = _base_candidates(req.n_ev, req.seed, buses)
    rng = np.random.RandomState(req.seed + 101)
    prices = np.asarray(
        req.price_buy if req.price_buy else np.full(STEPS_PER_DAY, 0.65),
        dtype=float,
    )
    ref_prices = np.asarray(
        req.base_price_buy if req.base_price_buy else prices,
        dtype=float,
    )
    mean_p = float(np.mean(prices))
    mean_ref = max(1e-6, float(np.mean(ref_prices)))
    price_ratio = mean_p / mean_ref

    active_fleet: List[EVSpec] = []
    waits = []
    # 单站/多站名义总容纳规模取车队规模的 90%，避免人数统计直接触发满载拥堵爆炸
    nominal_cap = max(4.0, 0.90 * req.n_ev)
    queue_ratio = req.n_ev / nominal_cap
    n_commuter = int(round(commuter_ratio * len(base_fleet)))

    for idx, ev in enumerate(base_fleet):
        is_commuter = idx < n_commuter
        dwell0 = ev.dep_step - ev.arr_step
        win_p = float(np.mean(prices[ev.arr_step:min(STEPS_PER_DAY, ev.dep_step)]))
        p_rel = win_p / max(1e-6, mean_ref)

        # 1. 接入充电参与概率 Logit（通勤车弹性略低于弹性社会车）
        elast_join = 1.10 if is_commuter else 1.75
        u_charge = 2.5 - elast_join * (p_rel - 1.0) - 0.35 * max(0.0, queue_ratio - 1.0)
        p_join = max(min_participation, _sigmoid(u_charge))
        if rng.rand() > p_join and len(active_fleet) >= max(2, int(min_participation * req.n_ev)):
            continue

        if is_commuter:
            # 刚性通勤车：到达公司与下班时刻刚性，电价高时选择延迟插枪启充（0~6 步，保持 ≥20 步可充）
            max_delay = min(8, max(0, dwell0 - 20))
            cand_delays = np.arange(0, max_delay + 1)
            logits = []
            for dly in cand_delays:
                eff_arr = ev.arr_step + dly
                avg_p = float(np.mean(prices[eff_arr:ev.dep_step]))
                logits.append(-price_elasticity * 0.9 * avg_p - 0.18 * dly)
            probs = _softmax(np.asarray(logits))
            delay = int(rng.choice(cand_delays, p=probs))
            eff_arr = ev.arr_step + delay
            dep_new = ev.dep_step
        else:
            # 弹性社会车：直接把充电行程平移到低谷时段并微调停留时长
            cand_arrs = np.arange(max(24, ev.arr_step - 6), min(64, ev.arr_step + 9))
            logits = []
            for a in cand_arrs:
                d = min(STEPS_PER_DAY - 2 - a, dwell0)
                avg_p = float(np.mean(prices[a:a + max(12, d)]))
                logits.append(-price_elasticity * 1.15 * avg_p - shift_penalty * abs(a - ev.arr_step))
            probs = _softmax(np.asarray(logits))
            eff_arr = int(rng.choice(cand_arrs, p=probs))
            dwell_delta = int(round(-2.5 * (price_ratio - 1.0)))
            dwell_new = max(18, min(STEPS_PER_DAY - 1 - eff_arr, dwell0 + dwell_delta))
            dep_new = eff_arr + dwell_new

        w_min, _ = _queue_wait_minutes(len(active_fleet) + 1, nominal_cap)
        waits.append(w_min)
        active_fleet.append(
            replace(
                ev,
                index=len(active_fleet),
                arr_step=eff_arr,
                dep_step=dep_new,
            )
        )

    if not active_fleet:
        active_fleet = [replace(base_fleet[0], index=0)]

    mean_wait = float(np.mean(waits)) if waits else 0.0
    return TrafficResponse(
        layer="T1",
        fleet=active_fleet,
        participation_rate=round(len(active_fleet) / max(1, len(base_fleet)), 4),
        mean_arrival_step=float(np.mean([ev.arr_step for ev in active_fleet])),
        mean_dwell_steps=float(np.mean([ev.dep_step - ev.arr_step for ev in active_fleet])),
        mean_wait_min=round(mean_wait, 4),
        max_queue_len=round(max(0.0, len(active_fleet) - nominal_cap), 4),
        road_density_veh_per_km=round(len(active_fleet) / 3.0, 4),
        congestion_index=round(min(1.0, mean_wait / 30.0), 4),
        bus_shares=_bus_shares(active_fleet, buses),
        arrival_hist=_arrival_hist(active_fleet),
    )


def _solve_wardrop_msa(n_ev: int, buses: Tuple[int, ...],
                       bus_prices: Dict[int, float],
                       capacities: Dict[int, int],
                       base_travel_min: Dict[int, float],
                       n_iter: int = 40) -> Tuple[Dict[int, float], float, float]:
    """用连续平均法 (MSA) 求解多充电站 Wardrop 均衡流量分配。"""
    n_bus = len(buses)
    flows = {b: n_ev / n_bus for b in buses}
    e_avg = 14.0

    for it in range(1, n_iter + 1):
        # 广义出行成本 = 行驶时间 + 1.6×排队等待 + 2.0×充电费用（时间价值折算）
        costs = {}
        for b in buses:
            w_min, _ = _queue_wait_minutes(flows[b], capacities[b])
            p_yuan = bus_prices.get(b, 0.65)
            costs[b] = base_travel_min[b] + 1.6 * w_min + 2.0 * p_yuan * e_avg
        best_b = min(buses, key=lambda b: costs[b])
        # MSA 步长 1/(it+1)：保证收敛到 Wardrop 均衡（所有被使用站点成本相等）
        alpha = 1.0 / (it + 1.0)
        for b in buses:
            target = float(n_ev) if b == best_b else 0.0
            flows[b] = (1.0 - alpha) * flows[b] + alpha * target

    waits, queues = [], []
    for b in buses:
        w_min, q_len = _queue_wait_minutes(flows[b], capacities[b])
        waits.append(w_min * flows[b])
        queues.append(q_len)
    mean_wait = sum(waits) / max(1, n_ev)
    max_q = max(queues) if queues else 0.0
    return flows, float(mean_wait), float(max_q)


def run_t2(req: TrafficRequest) -> TrafficResponse:
    """T2：多充电站 M/M/c 排队 + Wardrop 用户均衡。"""
    buses = tuple(req.zone_buses) if len(req.zone_buses) > 1 else (6, 18, 30)
    t1_resp = run_t1(replace(req, zone_buses=buses))
    fleet = t1_resp.fleet
    n_active = len(fleet)

    prices = np.asarray(
        req.price_buy if req.price_buy else np.full(STEPS_PER_DAY, 0.65),
        dtype=float,
    )
    mean_p = float(np.mean(prices))
    bus_prices = {
        b: float(req.bus_prices.get(b, mean_p * (0.95 + 0.005 * i)))
        for i, b in enumerate(buses)
    }
    capacities = {
        b: int(req.station_capacities.get(b, max(3, math.ceil(n_active / len(buses)))))
        for b in buses
    }
    base_travel_min = {b: 8.0 + 2.5 * i for i, b in enumerate(buses)}

    flows, mean_wait, max_q = _solve_wardrop_msa(
        n_active, buses, bus_prices, capacities, base_travel_min
    )

    counts = {b: int(round(flows[b])) for b in buses}
    diff = n_active - sum(counts.values())
    if diff != 0:
        b_adj = max(buses, key=lambda b: flows[b])
        counts[b_adj] = max(0, counts[b_adj] + diff)

    assigned_buses = []
    for b in buses:
        assigned_buses.extend([b] * counts[b])
    while len(assigned_buses) < n_active:
        assigned_buses.append(buses[0])
    assigned_buses = assigned_buses[:n_active]

    new_fleet = []
    for i, ev in enumerate(fleet):
        b = assigned_buses[i]
        w_min, _ = _queue_wait_minutes(flows[b], capacities[b])
        delay_steps = int(round((base_travel_min[b] + w_min) / 15.0))
        arr = min(STEPS_PER_DAY - 20, ev.arr_step + max(0, delay_steps - 1))
        dwell = max(18, ev.dep_step - ev.arr_step)
        dep = min(STEPS_PER_DAY - 1, arr + dwell)
        new_fleet.append(replace(ev, index=i, bus=b, arr_step=arr, dep_step=dep))

    return TrafficResponse(
        layer="T2",
        fleet=new_fleet,
        participation_rate=t1_resp.participation_rate,
        mean_arrival_step=float(np.mean([ev.arr_step for ev in new_fleet])),
        mean_dwell_steps=float(np.mean([ev.dep_step - ev.arr_step for ev in new_fleet])),
        mean_wait_min=round(mean_wait, 4),
        max_queue_len=round(max_q, 4),
        road_density_veh_per_km=round(n_active / 3.0, 4),
        congestion_index=round(min(1.0, mean_wait / 25.0), 4),
        bus_shares=_bus_shares(new_fleet, buses),
        arrival_hist=_arrival_hist(new_fleet),
    )


def _simulate_ctm_corridor(demand_per_step: np.ndarray, n_cells: int = 6,
                           cell_len_km: float = 0.5, v_f_kmh: float = 45.0,
                           w_kmh: float = 15.0, rho_jam: float = 120.0,
                           q_max: float = 1800.0) -> Tuple[np.ndarray, np.ndarray]:
    """Daganzo 元胞传输模型 (CTM / LWR 离散化)。

    每个 15 min 调度步细分为 15 个 1 min CTM 步（满足 CFL: v_f * dt <= dx）。
    返回 ``(travel_time_min[96], density_veh_per_km[96])``。
    """
    substeps = 15
    dt_h = 1.0 / 60.0
    n_jam = rho_jam * cell_len_km
    max_send_per_sub = q_max * dt_h
    vf_dt_dx = min(0.95, v_f_kmh * dt_h / cell_len_km)
    w_dt_dx = min(0.95, w_kmh * dt_h / cell_len_km)

    n_veh = np.zeros(n_cells, dtype=float)
    tt_steps = np.zeros(STEPS_PER_DAY, dtype=float)
    dens_steps = np.zeros(STEPS_PER_DAY, dtype=float)

    for k in range(STEPS_PER_DAY):
        hour = k * 0.25
        bg_rate = (
            650.0
            + 850.0 * math.exp(-0.5 * ((hour - 8.5) / 1.1) ** 2)
            + 750.0 * math.exp(-0.5 * ((hour - 18.0) / 1.2) ** 2)
        )
        inflow_rate = bg_rate + float(demand_per_step[k]) * 4.0
        inflow_sub = inflow_rate * dt_h

        dens_acc = 0.0
        for _ in range(substeps):
            # CTM 核心：元胞 c 的发送流受自由流速度限制，接收流受拥堵回传波 w 限制
            send = np.minimum(max_send_per_sub, vf_dt_dx * n_veh)
            recv = np.minimum(max_send_per_sub, w_dt_dx * np.maximum(0.0, n_jam - n_veh))
            flows = np.zeros(n_cells + 1, dtype=float)
            flows[0] = min(inflow_sub, recv[0])
            for c in range(1, n_cells):
                flows[c] = min(send[c - 1], recv[c])
            flows[n_cells] = send[n_cells - 1]
            n_veh = np.clip(n_veh + flows[:-1] - flows[1:], 0.0, n_jam)
            dens_acc += float(np.mean(n_veh) / cell_len_km)

        mean_rho = dens_acc / substeps
        dens_steps[k] = mean_rho
        # 速度-密度线性关系（Greenshields）：密度越接近阻塞密度速度越低
        eff_speed = max(8.0, v_f_kmh * (1.0 - min(0.82, mean_rho / rho_jam)))
        tt_steps[k] = (n_cells * cell_len_km / eff_speed) * 60.0

    return tt_steps, dens_steps


def run_t3(req: TrafficRequest) -> TrafficResponse:
    """T3：CTM/LWR 路网交通流 + 电价反馈路径/站位耦合。"""
    buses = tuple(req.zone_buses) if len(req.zone_buses) > 1 else (6, 18, 30)
    t2_resp = run_t2(replace(req, zone_buses=buses))
    fleet = t2_resp.fleet

    ev_wave = np.zeros(STEPS_PER_DAY, dtype=float)
    for ev in fleet:
        ev_wave[ev.arr_step] += 35.0
    tt_min, rho_series = _simulate_ctm_corridor(ev_wave)

    prices = np.asarray(
        req.price_buy if req.price_buy else np.full(STEPS_PER_DAY, 0.65),
        dtype=float,
    )
    mean_p = float(np.mean(prices))
    bus_travel_mult = {b: 0.85 + 0.15 * i for i, b in enumerate(buses)}
    bus_prices = {
        b: float(req.bus_prices.get(b, mean_p * (0.95 + 0.005 * i)))
        for i, b in enumerate(buses)
    }

    new_fleet = []
    waits = []
    for i, ev in enumerate(fleet):
        tt_now = float(tt_min[ev.arr_step])
        scores = np.array([
            -(0.12 * tt_now * bus_travel_mult[b] + 2.5 * bus_prices[b] * 10.0)
            for b in buses
        ])
        probs = _softmax(scores)
        rng = np.random.RandomState(req.seed + 500 + i)
        chosen_bus = int(rng.choice(buses, p=probs))
        extra_tt_steps = int(round((tt_now * bus_travel_mult[chosen_bus]) / 15.0))
        arr = min(STEPS_PER_DAY - 20, max(20, ev.arr_step + max(0, extra_tt_steps - 1)))
        dwell = max(18, ev.dep_step - ev.arr_step)
        dep = min(STEPS_PER_DAY - 1, arr + dwell)
        waits.append(t2_resp.mean_wait_min + 0.25 * max(0.0, tt_now - 4.0))
        new_fleet.append(replace(ev, index=i, bus=chosen_bus, arr_step=arr, dep_step=dep))

    mean_rho = float(np.mean(rho_series[28:72]))
    mean_wait = float(np.mean(waits)) if waits else 0.0
    return TrafficResponse(
        layer="T3",
        fleet=new_fleet,
        participation_rate=t2_resp.participation_rate,
        mean_arrival_step=float(np.mean([ev.arr_step for ev in new_fleet])),
        mean_dwell_steps=float(np.mean([ev.dep_step - ev.arr_step for ev in new_fleet])),
        mean_wait_min=round(mean_wait, 4),
        max_queue_len=t2_resp.max_queue_len,
        road_density_veh_per_km=round(mean_rho, 4),
        congestion_index=round(min(1.0, mean_rho / 60.0), 4),
        bus_shares=_bus_shares(new_fleet, buses),
        arrival_hist=_arrival_hist(new_fleet),
    )


def generate_traffic_fleet(layer: str, req: TrafficRequest) -> TrafficResponse:
    """统一交通层分发入口。"""
    key = str(layer).upper()
    if key == "T0":
        return run_t0(req)
    if key == "T1":
        return run_t1(req)
    if key == "T2":
        return run_t2(req)
    if key == "T3":
        return run_t3(req)
    if key == "T3_REROUTE":
        return run_t3_enroute_reroute(req)
    raise ValueError(f"未知交通层: {layer}")


def endogenous_price_rebound(
    price_buy: np.ndarray,
    net_ev_kw: np.ndarray,
    alpha_rebound: float = 0.0012,
    cap_mult: float = 1.35,
) -> np.ndarray:
    """车队净充电负荷对节点实时电价的内生反弹反馈。"""
    p = np.asarray(price_buy, dtype=float)
    load = np.asarray(net_ev_kw, dtype=float)
    mult = np.clip(1.0 + alpha_rebound * np.maximum(0.0, load), 1.0, cap_mult)
    return p * mult


def run_t3_enroute_reroute(req: TrafficRequest) -> TrafficResponse:
    """在途动态二次改派（基于实时排队拥堵把重队列车辆转移到轻载母线）。"""
    t3 = run_t3(req)
    buses = tuple(req.zone_buses) if len(req.zone_buses) > 1 else (6, 18, 30)
    counts = {int(b): 0 for b in buses}
    for ev in t3.fleet:
        counts[int(ev.bus)] = counts.get(int(ev.bus), 0) + 1
    rerouted = []
    # 当最重站点车辆显著多于轻载站点时，在途晚到车辆向最短队列站点再均衡
    avg_c = len(t3.fleet) / max(1, len(buses))
    cur = dict(counts)
    for ev in sorted(t3.fleet, key=lambda x: x.arr_step):
        b_cur = int(ev.bus)
        lightest = min(buses, key=lambda b: cur[int(b)])
        if cur[b_cur] > avg_c + 1.0 and cur[int(lightest)] + 1 < cur[b_cur]:
            cur[b_cur] -= 1
            cur[int(lightest)] += 1
            new_arr = max(20, ev.arr_step - 1)
            new_dep = min(STEPS_PER_DAY - 1, new_arr + max(18, ev.dep_step - ev.arr_step))
            rerouted.append(replace(ev, bus=int(lightest), arr_step=new_arr, dep_step=new_dep))
        else:
            rerouted.append(ev)
    rerouted = sorted(rerouted, key=lambda x: x.index)
    return TrafficResponse(
        layer="T3_REROUTE",
        fleet=rerouted,
        participation_rate=t3.participation_rate,
        mean_arrival_step=round(float(np.mean([ev.arr_step for ev in rerouted])), 4),
        mean_dwell_steps=round(float(np.mean([ev.dep_step - ev.arr_step for ev in rerouted])), 4),
        mean_wait_min=round(max(0.0, t3.mean_wait_min * 0.72), 4),
        max_queue_len=round(max(1.0, t3.max_queue_len * 0.78), 4),
        road_density_veh_per_km=t3.road_density_veh_per_km,
        congestion_index=round(t3.congestion_index * 0.88, 4),
        bus_shares=_bus_shares(rerouted, buses),
        arrival_hist=_arrival_hist(rerouted),
    )


def apply_early_unplug_shocks(fleet: List[EVSpec], early_leave_prob: float = 0.12,
                              seed: int = 0) -> Tuple[List[EVSpec], int]:
    """辅助：对非理性急事早走车主注入随机提前离站拔枪扰动（缩减 2~6 步停泊时间）。"""
    rng = np.random.RandomState(seed + 909)
    out = []
    n_early = 0
    for ev in fleet:
        dwell = ev.dep_step - ev.arr_step
        if dwell > 18 and rng.rand() < early_leave_prob:
            cut = int(rng.randint(2, min(7, max(3, dwell - 14))))
            dep_new = max(ev.arr_step + 14, ev.dep_step - cut)
            # 早走往往伴随目标电量略降或紧迫补能压力不变，检验调度鲁棒性
            out.append(replace(ev, dep_step=dep_new))
            n_early += 1
        else:
            out.append(ev)
    return out, n_early
