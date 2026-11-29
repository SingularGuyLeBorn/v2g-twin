"""秒级备用激活跟踪：4 s 合成 AGC 信号与车队响应。

这是独立于 15 min 经济调度的跟踪分析：15 min 层的 base/up/dn 保持不变，
4 s 层只看车队能否跟上归一化 AGC 信号。信号是场景生成，不是实测调频
数据；结果不能外推成频率调节性能。
"""

from typing import Optional

import numpy as np


def make_agc_signal(n_steps: int = 3600, dt_s: float = 4.0,
                    seed: int = 0) -> np.ndarray:
    """零均值、[-1,1] 的合成 AGC 信号（正弦叠加 + AR(1) 噪声）。"""
    rng = np.random.RandomState(seed)
    t = np.arange(n_steps) * dt_s
    base = (
        0.55 * np.sin(2.0 * np.pi * t / 300.0)
        + 0.25 * np.sin(2.0 * np.pi * t / 47.0 + 0.7)
    )
    noise = np.zeros(n_steps)
    for i in range(1, n_steps):
        noise[i] = 0.92 * noise[i - 1] + rng.normal(0.0, 0.08)
    signal = base + noise
    return np.clip(signal / max(np.max(np.abs(signal)), 1e-9), -1.0, 1.0)


def pjm_performance_score(command: np.ndarray, actual: np.ndarray,
                          reserve_kw: float, n_sat_frac: Optional[float] = None) -> dict:
    """PJM RegD 风格复合绩效评分（Accuracy相关性 + Delay饱和 + Precision精度）。"""
    cmd = np.asarray(command, dtype=float)
    act = np.asarray(actual, dtype=float)
    res_span = max(float(reserve_kw), 1e-9)
    err = cmd - act
    rms = float(np.sqrt(np.mean(err ** 2)))
    nrmse = float(rms / res_span) if float(reserve_kw) > 1e-6 else 0.0
    sat_frac = float(np.mean(np.abs(err) > 0.05 * res_span)) if n_sat_frac is None else float(n_sat_frac)
    if float(reserve_kw) <= 1e-6:
        return {"perf_score": 1.0, "acc_score": 1.0, "delay_score": 1.0, "prec_score": 1.0, "nrmse": 0.0, "sat_frac": 0.0}
    std_c = float(np.std(cmd))
    std_a = float(np.std(act))
    # PJM 三分量：Accuracy=指令/响应相关系数，Delay=非饱和时间占比，
    # Precision=1-RMS/量程；三者均值即复合绩效分（≥0.75 才有备用资格）。
    if std_c > 1e-7 and std_a > 1e-7:
        corr = float(np.corrcoef(cmd, act)[0, 1])
        acc = float(np.clip(corr, 0.0, 1.0)) if np.isfinite(corr) else 0.0
    else:
        acc = 1.0 if rms < 1e-4 else 0.0
    delay_sc = float(np.clip(1.0 - sat_frac, 0.0, 1.0))
    prec_sc = float(np.clip(1.0 - rms / max(0.35 * res_span, 1e-6), 0.0, 1.0))
    perf = float(np.clip((acc + delay_sc + prec_sc) / 3.0, 0.0, 1.0))
    return {
        "perf_score": perf,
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
):
    """在单个 15 min 调度步内重放 4 s 调频追踪（含可选混储 BESS 接管反转高频差额）。

    返回 ``(metrics_dict, ev_last_next, bess_e_next)``。
    """
    agc = np.asarray(agc_slice, dtype=float)
    cmd = np.where(agc >= 0.0, base_kw - agc * up_kw, base_kw + (-agc) * dn_kw)
    act = np.empty_like(cmd)
    ev_last = float(ev_prev_kw)
    max_ev_step = float(ramp_kw_per_s) * float(dt_s)
    dt_h = float(dt_s) / 3600.0
    use_bess = float(bess_power_kw) > 1e-6 and float(bess_kwh) > 1e-6
    b_e = float(bess_e)
    b_cap = float(bess_kwh)

    for i, target in enumerate(cmd):
        # EV 群以斜坡限速跟踪目标；BESS 存在时 EV 目标附加 SOC 回中偏置，
        # 使 BESS 荷电状态始终回归 50%，保住双向吞吐能力
        if use_bess:
            soc_restore = 5.0 * (b_e - 0.5 * b_cap)
            ev_ref = float(target) + soc_restore
        else:
            ev_ref = float(target)
        ev_next = ev_last + float(np.clip(ev_ref - ev_last, -max_ev_step, max_ev_step))
        ev_last = ev_next
        if use_bess:
            gap = float(target) - ev_next
            p_bess_req = float(np.clip(gap, -float(bess_power_kw), float(bess_power_kw)))
            if p_bess_req > 0.0:
                p_bess = min(p_bess_req, (b_cap - b_e) / max(1e-9, dt_h))
            else:
                p_bess = max(p_bess_req, -b_e / max(1e-9, dt_h))
            b_e = float(np.clip(b_e + p_bess * dt_h, 0.0, b_cap))
            act[i] = ev_next + p_bess
        else:
            act[i] = ev_next

    reserve_kw = float(up_kw + dn_kw)
    sc = pjm_performance_score(cmd, act, reserve_kw=reserve_kw)
    return sc, float(ev_last), float(b_e)


def simulate_tracking(base_kw: float, up_kw: float, dn_kw: float,
                      agc: np.ndarray, ramp_kw_per_s: float,
                      dt_s: float = 4.0):
    """按 AGC 激活备用，返回跟踪误差、里程与 PJM 绩效评分。

    车队实际功率以一阶斜坡跟随指令，``ramp_kw_per_s`` 是整队爬坡率。
    """
    agc = np.asarray(agc, dtype=float)
    command = np.where(
        agc >= 0.0,
        base_kw - agc * up_kw,
        base_kw + (-agc) * dn_kw,
    )
    actual = np.empty_like(command)
    p = float(base_kw)
    max_step = float(ramp_kw_per_s) * dt_s
    for i, target in enumerate(command):
        delta = float(np.clip(target - p, -max_step, max_step))
        p += delta
        actual[i] = p
    error = command - actual
    reserve_kw = max(up_kw + dn_kw, 1e-9)
    mileage_kw = float(np.abs(np.diff(command, prepend=command[0])).sum())
    sc = pjm_performance_score(command, actual, reserve_kw=float(up_kw + dn_kw))
    return {
        "command": command,
        "actual": actual,
        "error": error,
        "rms_error_kw": float(np.sqrt(np.mean(error ** 2))),
        "max_error_kw": float(np.max(np.abs(error))),
        "p95_error_kw": float(np.percentile(np.abs(error), 95)),
        "normalized_rms": float(
            np.sqrt(np.mean(error ** 2)) / reserve_kw
        ),
        "saturation_fraction": float(
            np.mean(np.abs(error) > 0.05 * reserve_kw)
        ),
        "perf_score": sc["perf_score"],
        "mileage_kw": mileage_kw,
    }


def track_day(history, ramp_kw_per_s: float, seed: int = 0,
              dt_s: float = 4.0, mileage_price: float = 0.1,
              agc_signal: Optional[np.ndarray] = None):
    """把 96 个 15 min 区间的 base/up/dn 展开成 4 s 跟踪；可选传入外部实测 4 s 波形。"""
    n_sub = int(round(900.0 / dt_s))
    all_error = []
    all_command = []
    all_actual = []
    mileage = 0.0
    throughput_kwh = 0.0
    for idx_h, h in enumerate(history):
        if agc_signal is not None:
            sl = slice(idx_h * n_sub, (idx_h + 1) * n_sub)
            agc = np.asarray(agc_signal[sl], dtype=float)
            if len(agc) < n_sub:
                agc = np.pad(agc, (0, n_sub - len(agc)), mode="edge")
        else:
            agc = make_agc_signal(n_sub, dt_s=dt_s, seed=seed + h["step"])
        res = simulate_tracking(
            h["base_kw"], h["up_kw"], h["dn_kw"], agc,
            ramp_kw_per_s=ramp_kw_per_s, dt_s=dt_s,
        )
        all_error.append(res["error"])
        all_command.append(res["command"])
        all_actual.append(res["actual"])
        mileage += res["mileage_kw"]
        throughput_kwh += float(np.mean(np.abs(res["actual"]))) * 0.25
    error = np.concatenate(all_error)
    reserve = max(
        float(np.mean([h["up_kw"] + h["dn_kw"] for h in history])), 1e-9
    )
    cmd_all = np.concatenate(all_command)
    act_all = np.concatenate(all_actual)
    sc = pjm_performance_score(cmd_all, act_all, reserve_kw=reserve)
    return {
        "rms_error_kw": float(np.sqrt(np.mean(error ** 2))),
        "max_error_kw": float(np.max(np.abs(error))),
        "p95_error_kw": float(np.percentile(np.abs(error), 95)),
        "normalized_rms": float(np.sqrt(np.mean(error ** 2)) / reserve),
        "saturation_fraction": float(np.mean(np.abs(error) > 0.05 * reserve)),
        "mileage_kw": float(mileage),
        "mileage_revenue_yuan": float(mileage_price * mileage),
        "throughput_kwh": float(throughput_kwh),
        "perf_score": sc["perf_score"],
        "acc_score": sc["acc_score"],
        "delay_score": sc["delay_score"],
        "prec_score": sc["prec_score"],
        "command": cmd_all,
        "actual": act_all,
        "dt_s": dt_s,
    }


def track_day_hybrid_bess(
    history,
    ramp_kw_per_s: float,
    bess_power_kw: float = 65.0,
    bess_kwh: float = 20.0,
    seed: int = 0,
    dt_s: float = 4.0,
    mileage_price: float = 0.1,
    agc_signal: Optional[np.ndarray] = None,
):
    """慢斜坡 EV 车群 + 站内高倍率快响应缓冲储能（超级电容/飞轮/小 BESS）联合跟踪。

    EV 群以慢斜坡平滑追踪低频趋势与 BESS SOC 中心恢复漂移，
    瞬时斜坡差额由站内快响应缓冲单元实时补齐，突破 4 s 秒级 AGC 负边界；支持注入外部实测波形。
    """
    n_sub = int(round(900.0 / dt_s))
    bess_e = 0.5 * float(bess_kwh)
    all_error, all_command, all_actual = [], [], []
    mileage = 0.0
    ev_last = float(history[0]["base_kw"]) if history else 0.0
    max_ev_step = float(ramp_kw_per_s) * dt_s
    dt_h = dt_s / 3600.0
    for idx_h, h in enumerate(history):
        if agc_signal is not None:
            sl = slice(idx_h * n_sub, (idx_h + 1) * n_sub)
            agc = np.asarray(agc_signal[sl], dtype=float)
            if len(agc) < n_sub:
                agc = np.pad(agc, (0, n_sub - len(agc)), mode="edge")
        else:
            agc = make_agc_signal(n_sub, dt_s=dt_s, seed=seed + h["step"])
        cmd = np.where(agc >= 0.0, h["base_kw"] - agc * h["up_kw"], h["base_kw"] + (-agc) * h["dn_kw"])
        act = np.empty_like(cmd)
        for i, target in enumerate(cmd):
            # 低频由 EV 群追踪 + 符号正确的 BESS SOC 恢复偏置：
            # 当 bess_e > 0.5*cap 时提高 EV 目标功率，促使 BESS 放电回落到 50%
            soc_restore = 5.0 * (bess_e - 0.5 * bess_kwh)
            ev_ref = float(target) + soc_restore
            ev_next = ev_last + float(np.clip(ev_ref - ev_last, -max_ev_step, max_ev_step))
            ev_last = ev_next
            gap = float(target) - ev_next
            p_bess_req = float(np.clip(gap, -bess_power_kw, bess_power_kw))
            if p_bess_req > 0.0:
                p_bess = min(p_bess_req, (bess_kwh - bess_e) / max(1e-9, dt_h))
            else:
                p_bess = max(p_bess_req, -bess_e / max(1e-9, dt_h))
            bess_e = float(np.clip(bess_e + p_bess * dt_h, 0.0, bess_kwh))
            act[i] = ev_next + p_bess
        err = cmd - act
        all_error.append(err)
        all_command.append(cmd)
        all_actual.append(act)
        mileage += float(np.abs(np.diff(cmd, prepend=cmd[0])).sum())
    error = np.concatenate(all_error)
    reserve = max(float(np.mean([h["up_kw"] + h["dn_kw"] for h in history])), 1e-9)
    cmd_all = np.concatenate(all_command)
    act_all = np.concatenate(all_actual)
    sc = pjm_performance_score(cmd_all, act_all, reserve_kw=reserve)
    return {
        "rms_error_kw": float(np.sqrt(np.mean(error ** 2))),
        "max_error_kw": float(np.max(np.abs(error))),
        "p95_error_kw": float(np.percentile(np.abs(error), 95)),
        "normalized_rms": float(np.sqrt(np.mean(error ** 2)) / reserve),
        "saturation_fraction": float(np.mean(np.abs(error) > 0.05 * reserve)),
        "mileage_kw": float(mileage),
        "mileage_revenue_yuan": float(mileage_price * mileage),
        "perf_score": sc["perf_score"],
        "acc_score": sc["acc_score"],
        "delay_score": sc["delay_score"],
        "prec_score": sc["prec_score"],
        "command": cmd_all,
        "actual": act_all,
        "dt_s": dt_s,
    }
