"""秒级（4 s）AGC 调频信号、PJM RegD 绩效评分与混储 BESS 重放定义。"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def make_synthetic_agc_signal(n_steps: int = 3600, dt_s: float = 4.0, seed: int = 0) -> np.ndarray:
    """生成零均值、[-1, 1] 的合成 AGC 信号（正弦叠加 + AR(1) 噪声）。"""
    rng = np.random.RandomState(int(seed))
    t = np.arange(n_steps) * float(dt_s)
    base = 0.55 * np.sin(2.0 * np.pi * t / 300.0) + 0.25 * np.sin(2.0 * np.pi * t / 47.0 + 0.7)
    noise = np.zeros(n_steps, dtype=np.float64)
    for i in range(1, n_steps):
        noise[i] = 0.92 * noise[i - 1] + rng.normal(0.0, 0.08)
    sig = base + noise
    return np.clip(sig / max(float(np.max(np.abs(sig))), 1e-9), -1.0, 1.0)


def compute_pjm_performance_score(
    command: np.ndarray,
    actual: np.ndarray,
    reserve_kw: float,
    n_sat_frac: Optional[float] = None,
) -> Dict[str, float]:
    """PJM RegD 复合绩效评分（Accuracy 相关性 + Delay 非饱和 + Precision 精度）。"""
    cmd = np.asarray(command, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    res_span = max(float(reserve_kw), 1e-9)
    err = cmd - act
    rms = float(np.sqrt(np.mean(err ** 2)))
    nrmse = float(rms / res_span) if float(reserve_kw) > 1e-6 else 0.0
    sat_frac = float(np.mean(np.abs(err) > 0.05 * res_span)) if n_sat_frac is None else float(n_sat_frac)
    if float(reserve_kw) <= 1e-6:
        return {"perf_score": 1.0, "acc_score": 1.0, "delay_score": 1.0, "prec_score": 1.0, "nrmse": 0.0, "sat_frac": 0.0}
    if float(np.std(cmd)) > 1e-7 and float(np.std(act)) > 1e-7:
        corr = float(np.corrcoef(cmd, act)[0, 1])
        acc = float(np.clip(corr, 0.0, 1.0)) if np.isfinite(corr) else 0.0
    else:
        acc = 1.0 if rms < 1e-4 else 0.0
    delay_sc = float(np.clip(1.0 - sat_frac, 0.0, 1.0))
    prec_sc = float(np.clip(1.0 - rms / max(0.35 * res_span, 1e-6), 0.0, 1.0))
    return {
        "perf_score": float(np.clip((acc + delay_sc + prec_sc) / 3.0, 0.0, 1.0)),
        "acc_score": acc,
        "delay_score": delay_sc,
        "prec_score": prec_sc,
        "nrmse": nrmse,
        "sat_frac": sat_frac,
    }


def step_4s_agc_replay(
    base_kw: float,
    up_kw: float,
    dn_kw: float,
    agc_slice: np.ndarray,
    ev_prev_kw: float,
    ramp_kw_per_s: float,
    bess_power_kw: float = 0.0,
    bess_kwh: float = 0.0,
    bess_e: float = 0.0,
    dt_s: float = 4.0,
    return_ev_seq: bool = False,
) -> Tuple[Any, ...]:
    """在单调度步内重放 4 s AGC 跟踪（含可选混储 BESS 辅助高频差额）。"""
    agc = np.asarray(agc_slice, dtype=np.float64)
    cmd = np.where(agc >= 0.0, float(base_kw) - agc * float(up_kw), float(base_kw) + (-agc) * float(dn_kw))
    act = np.empty_like(cmd)
    ev_seq = np.empty_like(cmd)
    ev_last = float(ev_prev_kw)
    dt_h = float(dt_s) / 3600.0
    use_bess = float(bess_power_kw) > 1e-6 and float(bess_kwh) > 1e-6
    # 配混储 BESS 时 EV 仅跟随低频慢斜率分量，高频正负毛刺由 BESS 吸收
    eff_ramp = min(float(ramp_kw_per_s), 0.35) if use_bess else float(ramp_kw_per_s)
    max_ev_step = eff_ramp * float(dt_s)
    b_e = float(bess_e)
    b_cap = float(bess_kwh)
    win = 15  # 60s 低频滑动窗口（仅混储启用时用于剥离 4s 快速反转）
    for i, target in enumerate(cmd):
        if use_bess:
            lo_i = max(0, i - win + 1)
            lowfreq_tgt = float(np.mean(cmd[lo_i : i + 1]))
            soc_bias = 0.04 * ((b_e - 0.5 * b_cap) / max(b_cap, 1e-6)) * abs(lowfreq_tgt)
            ev_target = lowfreq_tgt - soc_bias
        else:
            ev_target = target
        ev_now = ev_last + float(np.clip(ev_target - ev_last, -max_ev_step, max_ev_step))
        ev_last = ev_now
        ev_seq[i] = ev_now
        b_now = 0.0
        if use_bess:
            rem = target - ev_now
            b_now = float(np.clip(rem, -bess_power_kw, bess_power_kw))
            if b_now > 0.0:
                b_now = min(b_now, max(0.0, b_cap - b_e) / dt_h)
            elif b_now < 0.0:
                b_now = -min(-b_now, max(0.0, b_e) / dt_h)
            b_e = float(np.clip(b_e + b_now * dt_h, 0.0, b_cap))
        act[i] = ev_now + b_now
    scores = compute_pjm_performance_score(cmd, act, reserve_kw=max(float(up_kw), float(dn_kw)))
    if return_ev_seq:
        return scores, ev_last, b_e, ev_seq
    return scores, ev_last, b_e
