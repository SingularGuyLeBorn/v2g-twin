"""单车柔性包络：在未来仍能按目标离站的前提下，本步允许的功率区间。

可达性按“候选功率 + 后续逐步爬坡到最大功率”计算，而不是假设未来每一步
都能满充。这样 5 步、爬坡 4 kW 的例子会被判为不可行，而不是给出一个
实际上到不了目标的下界。
"""

from dataclasses import dataclass

from .model import AgingParams, BatteryParams, DT_H, EVSpec
from .twin import energy_kwh, marginal_aging_price, target_energy_kwh


class InfeasibleError(RuntimeError):
    """按当前状态和爬坡能力已无法在离站前达到目标 SOC。"""


@dataclass
class FlexBox:
    """一辆车在当前步的可行功率盒与老化价格。"""

    index: int
    bus: int
    lo_kw: float
    hi_kw: float
    c_deg: float
    e_now_kwh: float
    gap_kwh: float
    feasible: bool = True


def is_present(ev: EVSpec, k: int) -> bool:
    """车辆在站区间是 [arr_step, dep_step)，最后可充步是 dep_step-1。"""
    return ev.arr_step <= k < ev.dep_step


def _max_charge_energy(n_steps, p_start, p_max, ramp, eta_c):
    """从 p_start 开始、每步最多爬坡 ramp，n 步内最多补入的电池侧能量。"""
    total = 0.0
    for i in range(1, n_steps + 1):
        p = min(p_max, max(0.0, p_start + i * ramp))
        total += eta_c * p * DT_H
    return total


def _reachable(p, e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d):
    """本步取 p 后，后续按最大爬坡充电，能否在 n_steps 步内达标。"""
    e_next = e_now + DT_H * (eta_c * max(p, 0.0) - max(-p, 0.0) / eta_d)
    # 1e-4 kWh 是浮点/积分容差，约 0.1 Wh，不影响物理判断。
    return e_next + _max_charge_energy(
        n_steps - 1, p, p_max, ramp, eta_c
    ) >= e_target - 1e-4


def _min_charge_power(e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d):
    """满足离站目标的最小当前步功率；不可达时抛 InfeasibleError。"""
    if not _reachable(p_max, e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d):
        raise InfeasibleError("即使本步满充也无法在离站前达到目标")
    if _reachable(-p_max, e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d):
        return -p_max
    lo, hi = -p_max, p_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _reachable(mid, e_now, e_target, n_steps, p_max, ramp, eta_c, eta_d):
            hi = mid
        else:
            lo = mid
    # 给数值积分留 1 W 余量，保证按此下界执行不会因浮点误差差一点。
    return min(p_max, hi + 1e-3)


def bounds(ev: EVSpec, z_hat: float, h_est: float, p_prev: float, k: int,
           params: BatteryParams, p_max_kw: float = None):
    """当前步的交流侧功率下界和上界，单位 kW。"""
    n_steps = ev.dep_step - k
    if n_steps <= 0:
        raise InfeasibleError("车辆已离站")

    e_target = target_energy_kwh(ev, h_est)
    e_min = ev.e_nom_kwh * h_est * params.soc_min
    e_max = ev.e_nom_kwh * h_est * params.soc_max
    e_now = energy_kwh(ev, z_hat, h_est)
    p_max = ev.p_max_kw if p_max_kw is None else float(p_max_kw)

    min_p = _min_charge_power(
        e_now, e_target, n_steps, p_max,
        ev.ramp_kw_per_step, params.eta_c, params.eta_d,
    )

    lo = max(min_p, p_prev - ev.ramp_kw_per_step, -p_max)
    hi = min(p_max, p_prev + ev.ramp_kw_per_step)

    if e_now >= e_max:
        hi = 0.0
    else:
        hi = min(hi, (e_max - e_now) / (params.eta_c * DT_H))

    if e_now > e_min:
        lo = max(lo, -(e_now - e_min) * params.eta_d / DT_H)
    else:
        lo = max(lo, 0.0)

    if lo > hi + 1e-4:
        raise InfeasibleError("功率上下界冲突")
    return float(lo), float(hi)


def flex_box(ev: EVSpec, z_hat: float, h_est: float, p_prev: float, k: int,
             params: BatteryParams, aging: AgingParams,
             temp_c: float = 25.0, p_max_kw: float = None) -> FlexBox:
    """构造带老化价格的柔性盒；不可行时返回 feasible=False。"""
    c_deg = marginal_aging_price(z_hat, aging, temp_c)
    e_now = energy_kwh(ev, z_hat, h_est)
    gap = target_energy_kwh(ev, h_est) - e_now
    try:
        lo, hi = bounds(ev, z_hat, h_est, p_prev, k, params, p_max_kw)
    except InfeasibleError:
        return FlexBox(ev.index, ev.bus, 0.0, 0.0, c_deg, e_now, gap, feasible=False)
    return FlexBox(ev.index, ev.bus, lo, hi, c_deg, e_now, gap, feasible=True)
