"""单车柔性包络：在未来仍能按目标离站的前提下，本步允许的功率区间。

可达性按“候选功率 + 后续逐步爬坡到最大功率”计算，而不是假设未来每一步
都能满充。这样 5 步、爬坡 4 kW 的例子会被判为不可行，而不是给出一个
实际上到不了目标的下界。
"""

from typing import Optional

from dataclasses import dataclass

from ..core.model import AgingParams, BatteryParams, DT_H, EVSpec
from ..battery.twin import energy_kwh, marginal_aging_price, target_energy_kwh


class InfeasibleError(RuntimeError):
    """按当前状态和爬坡能力已无法在离站前达到目标 SOC。"""


@dataclass
class FlexBox:
    """一辆车在当前步的可行功率盒与老化价格。

    这是翻译层的核心产物：调度器只需在 [lo_kw, hi_kw] 内取值，
    就必然不违反爬坡、SOC 边界与离站目标（在本步信息下）。
    """

    index: int        # 车队内编号
    bus: int          # 挂接馈线节点
    lo_kw: float      # 本步功率下界（负值 = 允许放电）
    hi_kw: float      # 本步功率上界
    c_deg: float      # 当前边际老化价格（元/kWh，高荷电/高温更贵）
    e_now_kwh: float  # 当前储能（kWh）
    gap_kwh: float    # 距离站目标的能量缺口（kWh，调度优先级依据）
    feasible: bool = True  # False 表示已确定无法达标（调度应放弃该车并告警）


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
           params: BatteryParams, p_max_kw: Optional[float] = None,
           soh_margin: float = 0.0, robust_tube: bool = False,
           tube_margin_kwh: float = 0.35, dynamic_tube: bool = False,
           tube_window_steps: int = 5,
           p_chg_max_kw: Optional[float] = None, p_dis_max_kw: Optional[float] = None,
           delay_steps: int = 0, act_delay_steps: int = 0):
    """当前步的交流侧功率下界和上界，单位 kW。

    - ``soh_margin``（Conformal）：保守收缩可用容量上界并增设达标裕度；
    - ``robust_tube``：预留 EKF 量测/AGC/爬坡鲁棒缓冲 ``tube_margin_kwh``，
      在不触发绝对不可行时把下界抬高至管内可达边界；
    - ``dynamic_tube``：时变离站护盾，仅在距离站 ``n_steps <= w`` 时
      按剩余步数比例平滑收紧缓冲裕度，并在存在量测/执行延迟 ``delay_steps / act_delay_steps > 0``
      时扣减执行滞后步数以保证到达离站瞬间前足额交付；
    - ``p_chg_max_kw / p_dis_max_kw``：由动态内阻与端电压上下限推导的非对称充/放限幅。
    """
    n_steps = ev.dep_step - k   # 含本步在内的剩余可充步数
    if n_steps <= 0:
        raise InfeasibleError("车辆已离站")

    h_safe = max(0.50, h_est - max(0.0, float(soh_margin)))
    e_target = target_energy_kwh(ev, h_est)
    e_min = ev.e_nom_kwh * h_safe * params.soc_min
    e_max = ev.e_nom_kwh * h_safe * params.soc_max
    e_now = energy_kwh(ev, z_hat, h_est)
    p_max = ev.p_max_kw if p_max_kw is None else float(p_max_kw)
    p_chg_cap = p_max if p_chg_max_kw is None else min(p_max, max(0.0, float(p_chg_max_kw)))
    p_dis_cap = p_max if p_dis_max_kw is None else min(p_max, max(0.0, float(p_dis_max_kw)))
    delay_k = max(0, int(delay_steps))
    act_k = max(0, int(act_delay_steps))

    e_req = e_target
    eff_steps = n_steps
    p_hi_now = min(p_chg_cap, p_prev + ev.ramp_kw_per_step)
    if robust_tube:
        base_w = max(1, int(tube_window_steps))
        w = max(base_w, 3 + delay_k) if delay_k > 0 else base_w
        if dynamic_tube:
            tube_scale = 0.0 if n_steps > w else float(w + 1 - n_steps) / float(w)
        else:
            tube_scale = 1.0
        # 扣除执行滞后步数 act_k：仅当本步可行上限 p_hi_now 内可达才前移地平线，绝不人为制造虚假不可行
        n_ctrl_rem = max(1, n_steps - act_k) if act_k > 0 else n_steps
        if n_ctrl_rem < n_steps and _reachable(
            p_hi_now, e_now, e_target, n_ctrl_rem, p_chg_cap, ev.ramp_kw_per_step, params.eta_c, params.eta_d
        ):
            eff_steps = n_ctrl_rem
        if tube_scale > 0.0:
            delay_mult = 1.0 + 0.50 * float(delay_k)
            # 缓冲构成：基础管裕度 + Conformal 容量下界差异（折算 25% 额定能量），
            # 兼顾 EKF 量测/延迟状态误差及最后一步的斜坡余量
            e_req_cand = min(
                e_max,
                e_target + tube_scale * delay_mult * (max(0.0, float(tube_margin_kwh)) + max(0.0, float(soh_margin)) * ev.e_nom_kwh * 0.25),
            )
            if (not dynamic_tube or n_steps <= w) and eff_steps > 2 and _reachable(
                p_hi_now, e_now, e_req_cand, eff_steps - 1, p_chg_cap, ev.ramp_kw_per_step, params.eta_c, params.eta_d
            ):
                e_req = e_req_cand
                eff_steps = eff_steps - 1
            elif _reachable(
                p_hi_now, e_now, e_req_cand, eff_steps, p_chg_cap, ev.ramp_kw_per_step, params.eta_c, params.eta_d
            ):
                e_req = e_req_cand
            elif _reachable(
                p_hi_now, e_now, e_req_cand, n_steps, p_chg_cap, ev.ramp_kw_per_step, params.eta_c, params.eta_d
            ):
                e_req = e_req_cand
                eff_steps = n_steps
            elif not _reachable(p_hi_now, e_now, e_req, eff_steps, p_chg_cap, ev.ramp_kw_per_step, params.eta_c, params.eta_d):
                eff_steps = n_steps
                e_req = e_target

    # 达标下界：本步至少充多少，后续按最大爬坡才能补上缺口
    min_p = _min_charge_power(
        e_now, e_req, eff_steps, p_chg_cap,
        ev.ramp_kw_per_step, params.eta_c, params.eta_d,
    )

    # 三类约束取交：达标下界 ∩ 爬坡窗口 ∩ 非对称充放限幅
    lo = max(min_p, p_prev - ev.ramp_kw_per_step, -p_dis_cap)
    hi = min(p_chg_cap, p_prev + ev.ramp_kw_per_step)

    # SOC 上限：本步最多充到 e_max（折算回交流侧功率）
    if e_now >= e_max:
        hi = 0.0
    else:
        hi = min(hi, (e_max - e_now) / (params.eta_c * DT_H))

    # SOC 下限：本步最多放到 e_min
    if e_now > e_min:
        lo = max(lo, -(e_now - e_min) * params.eta_d / DT_H)
    else:
        lo = max(lo, 0.0)

    if lo > hi + 1e-4:
        raise InfeasibleError("功率上下界冲突")
    return float(lo), float(hi)


def flex_box(ev: EVSpec, z_hat: float, h_est: float, p_prev: float, k: int,
             params: BatteryParams, aging: AgingParams,
             temp_c: float = 25.0, p_max_kw: Optional[float] = None,
             soh_margin: float = 0.0, robust_tube: bool = False,
             tube_margin_kwh: float = 0.35, dynamic_tube: bool = False,
             tube_window_steps: int = 5,
             p_chg_max_kw: Optional[float] = None, p_dis_max_kw: Optional[float] = None,
             delay_steps: int = 0, act_delay_steps: int = 0,
             c_deg_mult: float = 1.0) -> FlexBox:
    """构造带老化价格与可选 Conformal/静态或时变鲁棒管约束的柔性盒；不可行时返回 feasible=False。"""
    c_deg = marginal_aging_price(z_hat, aging, temp_c) * max(0.5, float(c_deg_mult))
    e_now = energy_kwh(ev, z_hat, h_est)
    gap = target_energy_kwh(ev, h_est) - e_now
    if robust_tube:
        n_steps = ev.dep_step - k
        delay_k = max(0, int(delay_steps))
        base_w = max(1, int(tube_window_steps))
        w = max(base_w, 3 + delay_k) if delay_k > 0 else base_w
        tube_scale = (0.0 if n_steps > w else float(w + 1 - n_steps) / float(w)) if dynamic_tube else 1.0
        delay_mult = 1.0 + 0.50 * float(delay_k)
        gap = max(gap, (target_energy_kwh(ev, h_est) + tube_scale * delay_mult * tube_margin_kwh) - e_now)
    try:
        lo, hi = bounds(
            ev, z_hat, h_est, p_prev, k, params, p_max_kw,
            soh_margin=soh_margin, robust_tube=robust_tube,
            tube_margin_kwh=tube_margin_kwh, dynamic_tube=dynamic_tube,
            tube_window_steps=tube_window_steps,
            p_chg_max_kw=p_chg_max_kw, p_dis_max_kw=p_dis_max_kw,
            delay_steps=delay_steps, act_delay_steps=act_delay_steps,
        )
    except InfeasibleError:
        return FlexBox(ev.index, ev.bus, 0.0, 0.0, c_deg, e_now, gap, feasible=False)
    return FlexBox(ev.index, ev.bus, lo, hi, c_deg, e_now, gap, feasible=True)
