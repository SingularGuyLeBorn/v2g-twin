"""秒级备用激活跟踪：4 s 合成 AGC 信号与车队响应。

这是独立于 15 min 经济调度的跟踪分析：15 min 层的 base/up/dn 保持不变，
4 s 层只看车队能否跟上归一化 AGC 信号。信号是场景生成，不是实测调频
数据；结果不能外推成频率调节性能。
"""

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


def simulate_tracking(base_kw: float, up_kw: float, dn_kw: float,
                      agc: np.ndarray, ramp_kw_per_s: float,
                      dt_s: float = 4.0):
    """按 AGC 激活备用，返回跟踪误差与里程指标。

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
        "mileage_kw": mileage_kw,
    }


def track_day(history, ramp_kw_per_s: float, seed: int = 0,
              dt_s: float = 4.0, mileage_price: float = 0.1):
    """把 96 个 15 min 区间的 base/up/dn 展开成 4 s 跟踪。"""
    n_sub = int(round(900.0 / dt_s))
    all_error = []
    all_command = []
    all_actual = []
    mileage = 0.0
    throughput_kwh = 0.0
    for h in history:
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
    return {
        "rms_error_kw": float(np.sqrt(np.mean(error ** 2))),
        "max_error_kw": float(np.max(np.abs(error))),
        "p95_error_kw": float(np.percentile(np.abs(error), 95)),
        "normalized_rms": float(np.sqrt(np.mean(error ** 2)) / reserve),
        "saturation_fraction": float(np.mean(np.abs(error) > 0.05 * reserve)),
        "mileage_kw": float(mileage),
        "mileage_revenue_yuan": float(mileage_price * mileage),
        "throughput_kwh": float(throughput_kwh),
        "command": np.concatenate(all_command),
        "actual": np.concatenate(all_actual),
        "dt_s": dt_s,
    }
