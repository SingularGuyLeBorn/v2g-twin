"""P1 不确定度量化：Split Conformal、自适应共形 ACI 与在线健康指标（HI）提取器。"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ...problem.battery.battery_spec import BatteryElectricalSpec


class SplitConformalCalibrator:
    """分布无关 Split Conformal 区间：覆盖率 >= 1-alpha。"""

    def __init__(self, alpha: float = 0.10, q_hat: float = 0.025) -> None:
        self.alpha = float(alpha)
        self.q_hat = float(q_hat)

    def fit(self, y_true, y_pred) -> float:
        res = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        n = len(res)
        if n == 0:
            return self.q_hat
        level = min(1.0, ((n + 1.0) * (1.0 - self.alpha)) / float(n))
        self.q_hat = float(np.quantile(res, level, method="higher"))
        return self.q_hat

    def bounds(self, h_est: float) -> Tuple[float, float]:
        return (float(np.clip(h_est - self.q_hat, 0.50, 1.0)), float(np.clip(h_est + self.q_hat, 0.50, 1.0)))


class AdaptiveConformalCalibrator:
    """非平稳漂移下的在线 ACI（Gibbs & Candès 2021）：alpha_{t+1}=alpha_t+gamma(alpha-err_t)。"""

    def __init__(self, alpha_target: float = 0.10, gamma_aci: float = 0.04,
                 window_len: int = 64, init_q_hat: float = 0.015) -> None:
        self.alpha_target = float(alpha_target)
        self.alpha_t = float(alpha_target)
        self.gamma_aci = float(gamma_aci)
        self.window_len = max(8, int(window_len))
        self.q_hat = float(init_q_hat)
        self._res: List[float] = [float(init_q_hat)] * 8
        self.n_updates = 0
        self.n_covered = 0

    def _recompute_q(self) -> float:
        arr = np.asarray(self._res[-self.window_len:], dtype=float)
        n = len(arr)
        eff_cov = min(1.0, max(0.0, 1.0 - self.alpha_t))
        level = min(1.0, ((n + 1.0) * eff_cov) / float(max(1, n)))
        self.q_hat = float(np.quantile(arr, level, method="higher"))
        return self.q_hat

    def seed_residuals(self, y_true, y_pred) -> float:
        res = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        if len(res) > 0:
            self._res = [float(r) for r in res[-self.window_len:]]
        return self._recompute_q()

    def bounds(self, h_est: float) -> Tuple[float, float]:
        return (float(np.clip(h_est - self.q_hat, 0.50, 1.0)), float(np.clip(h_est + self.q_hat, 0.50, 1.0)))

    def update(self, y_true: float, y_pred: float) -> Dict[str, float]:
        err = abs(float(y_true) - float(y_pred))
        covered = bool(err <= self.q_hat + 1e-12)
        err_ind = 0.0 if covered else 1.0
        self.n_updates += 1
        self.n_covered += int(covered)
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma_aci * (self.alpha_target - err_ind), 0.005, 0.45))
        self._res.append(err)
        if len(self._res) > self.window_len:
            self._res = self._res[-self.window_len:]
        q_new = self._recompute_q()
        return {"err": err, "covered": covered, "q_hat": q_new, "alpha_t": self.alpha_t,
                "cum_coverage": self.n_covered / max(1, self.n_updates)}


class OnlineHIExtractor:
    """闭环部分充放电波形在线 HI 提取：大电流步压降过原点最小二乘估计 R0。

    仅消费外部量测量（电流、端电压）与滤波器自身的 SOC/极化估计实现在线辨识。
    """

    def __init__(self, electrical_spec: Optional[BatteryElectricalSpec] = None,
                 r0_ref_ohm: float = 0.05, min_abs_current_a: float = 4.0,
                 window: int = 24, min_points: int = 3,
                 r0_clip: Tuple[float, float] = (0.01, 0.25)) -> None:
        self.spec = electrical_spec or BatteryElectricalSpec()
        self.r0_ref_ohm = float(r0_ref_ohm)
        self.min_abs_current_a = float(min_abs_current_a)   # 仅大电流步信噪比高 [工程整定]
        self.window = int(window)
        self.min_points = int(min_points)
        self.r0_clip = r0_clip
        self._buf: Dict[int, Dict[str, list]] = {}

    def reset(self) -> None:
        self._buf.clear()

    def record(self, unit_id: int, i_pack_a: float, v_term_v: float, z_hat: float, v_rc_hat: float) -> Dict[str, float]:
        row = self._buf.setdefault(int(unit_id), {"i": [], "dv": []})
        dv_ohm = float(self.spec.ocv(z_hat)) - float(v_rc_hat) - float(v_term_v)
        if abs(i_pack_a) >= self.min_abs_current_a:
            row["i"].append(float(i_pack_a))
            row["dv"].append(dv_ohm)
        return self.extract(unit_id)

    def extract(self, unit_id: int) -> Dict[str, float]:
        row = self._buf.get(int(unit_id))
        if not row or len(row["i"]) < self.min_points:
            return {"r0_est_ohm": self.r0_ref_ohm, "r0_ratio": 1.0, "n_pts": 0}
        i_arr = np.asarray(row["i"][-self.window:])
        dv_arr = np.asarray(row["dv"][-self.window:])
        denom = float(np.dot(i_arr, i_arr))
        r0 = float(np.clip(np.dot(i_arr, dv_arr) / max(1e-9, denom), *self.r0_clip)) if denom > 1e-6 else self.r0_ref_ohm
        return {"r0_est_ohm": r0, "r0_ratio": r0 / max(1e-6, self.r0_ref_ohm), "n_pts": int(len(i_arr))}
