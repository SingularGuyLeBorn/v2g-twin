"""SOH 观测器与充电会话表。

控制器看到的 SOH 只来自这里：
- ``initial``：到站时用会话特征（PINN）或真值加偏差/噪声给出初始估计；
- ``propagate``：日内按估计的损伤推进，不再读取真实 SOH。

PINN 会话来自留出的 XJTU 电芯；这是公开数据回放，不是在线 HI 提取。
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pinn import PinnSoh

EXCLUDE_COLUMNS = {"cell", "cycle", "true_soh", "pred_soh"}


def load_soh_sessions(path=None):
    """读取 ``cell,cycle,true_soh,<16 HI>`` 会话表。"""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "pinn_sessions.csv"
    path = Path(path)
    sessions = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        feature_names = [k for k in fieldnames if k not in EXCLUDE_COLUMNS]
        if len(feature_names) != 16:
            raise ValueError("会话表必须含 16 列 HI")
        for row in reader:
            sessions.append({
                "cell": row["cell"],
                "cycle": float(row["cycle"]),
                "true_soh": float(row["true_soh"]),
                "features": [float(row[name]) for name in feature_names],
            })
    if not sessions:
        raise ValueError("会话表为空")
    return sessions


@dataclass(frozen=True)
class SohObserverParams:
    bias: float = 0.0
    noise_std: float = 0.0


class SohObserver:
    """真值 + 偏差/噪声的敏感性观测器；只用于对照/敏感性。"""

    def __init__(self, params=None):
        self.params = params or SohObserverParams()

    def _perturb(self, h, rng):
        h_est = h * (1.0 + self.params.bias)
        if self.params.noise_std > 0.0:
            h_est += rng.normal(0.0, self.params.noise_std)
        return float(np.clip(h_est, 0.0, 1.0))

    def initial(self, h_true, rng, session=None):
        return self._perturb(h_true, rng)

    def propagate(self, h_est, damage_pct, rng):
        return float(np.clip(h_est - damage_pct / 100.0, 0.0, 1.0))


class PinnSohObserver(SohObserver):
    """会话级 PINN 观测器：到站用 16 维 HI 与循环序号估计 SOH。

    只使用留出电芯的离线会话特征，不读取仿真真值；日内损伤按
    控制侧功率与 SOC 估计推进。
    """

    def __init__(self, model=None, params=None):
        super().__init__(params)
        self.model = model or PinnSoh()

    def initial(self, h_true, rng, session=None):
        if session is None:
            raise ValueError("PINN 观测器需要会话特征")
        h = self.model.predict(session["features"], session["cycle"])
        return self._perturb(h, rng)


class SplitConformalCalibrator:
    """Imp-9：分布无关 Split Conformal SOH 不确定性区间校准器。

    从校准集绝对残差 ``|y_true - y_pred|`` 计算有限样本修正分位数 ``q_alpha``，
    得到覆盖率 ``>= 1 - alpha`` 的区间 ``[h_est - q_alpha, h_est + q_alpha]``。
    """

    def __init__(self, alpha: float = 0.10, q_hat: float = 0.025):
        self.alpha = float(alpha)
        self.q_hat = float(q_hat)

    def fit(self, y_true, y_pred) -> float:
        res = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        n = len(res)
        if n == 0:
            return self.q_hat
        level = min(1.0, ((n + 1.0) * (1.0 - self.alpha)) / float(n))
        self.q_hat = float(np.quantile(res, level, method="higher") if hasattr(np, "quantile") else np.percentile(res, 100.0 * level))
        return self.q_hat

    def bounds(self, h_est: float) -> tuple:
        return (
            float(np.clip(h_est - self.q_hat, 0.50, 1.0)),
            float(np.clip(h_est + self.q_hat, 0.50, 1.0)),
        )


class OnlineHIExtractor:
    """Imp-8：闭环部分充放电波形在线健康指标（HI）提取器。

    直接利用仿真内 ``(p_ac, u_meas, z_hat, v_rc_hat)`` 估计：
    - 等效欧姆内阻 ``r0_est``（由大电流步压降线性回归）；
    - 部分压差窗口增量容量代理 ``dq_dv_est``（kWh/V）；
    不再依赖外部离线会话特征回放。
    """

    def __init__(self, r0_ref: float = 0.05, v_nom: float = 350.0):
        self.r0_ref = float(r0_ref)
        self.v_nom = float(v_nom)
        self._buf = {}

    def record(self, ev_idx: int, p_dc: float, u_meas: float, z_hat: float,
               v_rc_hat: float, params) -> dict:
        row = self._buf.setdefault(int(ev_idx), {
            "i_list": [], "dv_list": [], "z_list": [], "u_list": [], "e_list": [],
        })
        i_a = -float(p_dc) * 1000.0 / max(1e-6, params.v_nom_v)
        dv_ohm = params.ocv(z_hat) - v_rc_hat - u_meas
        if abs(i_a) >= 4.0:
            row["i_list"].append(i_a)
            row["dv_list"].append(dv_ohm)
        row["z_list"].append(float(z_hat))
        row["u_list"].append(float(u_meas))
        return self.extract(ev_idx, params)

    def extract(self, ev_idx: int, params) -> dict:
        row = self._buf.get(int(ev_idx))
        if not row or len(row["i_list"]) < 3:
            return {"r0_est": self.r0_ref, "dq_dv_est": 0.50, "r0_ratio": 1.0, "n_pts": 0}
        i_arr = np.asarray(row["i_list"][-24:], dtype=float)
        dv_arr = np.asarray(row["dv_list"][-24:], dtype=float)
        denom = float(np.dot(i_arr, i_arr))
        r0_est = float(np.clip(np.dot(i_arr, dv_arr) / max(1e-9, denom), 0.01, 0.25)) if denom > 1e-6 else self.r0_ref
        u_arr = np.asarray(row["u_list"][-24:], dtype=float)
        z_arr = np.asarray(row["z_list"][-24:], dtype=float)
        du = float(np.max(u_arr) - np.min(u_arr))
        dz = float(np.max(z_arr) - np.min(z_arr))
        dq_dv = float(np.clip(dz * 50.0 / max(0.5, du), 0.05, 5.0))
        return {
            "r0_est": round(r0_est, 6),
            "dq_dv_est": round(dq_dv, 4),
            "r0_ratio": round(r0_est / max(1e-6, self.r0_ref), 4),
            "n_pts": len(i_arr),
        }


class OnlineWaveformSohObserver(SohObserver):
    """Imp-8 + Imp-9：脱离外部 CSV 会话的闭环在线 HI 提取 + Conformal SOH 观测器。"""

    def __init__(self, init_prior: float = 0.95, calibrator: SplitConformalCalibrator = None,
                 params=None):
        super().__init__(params)
        self.init_prior = float(init_prior)
        self.calibrator = calibrator or SplitConformalCalibrator(alpha=0.10, q_hat=0.015)
        self.extractor = OnlineHIExtractor()
        self.last_hi = {}

    def initial(self, h_true, rng, session=None):
        return self._perturb(self.init_prior, rng)

    def update_online(self, ev_idx: int, h_est: float, p_dc: float, u_meas: float,
                      z_hat: float, v_rc_hat: float, params) -> float:
        hi = self.extractor.record(ev_idx, p_dc, u_meas, z_hat, v_rc_hat, params)
        self.last_hi[int(ev_idx)] = hi
        if hi["n_pts"] >= 6:
            # 内阻增长比例在线平滑修正 SOH（保留单调物理保护）
            h_r0 = float(np.clip(1.0 - 0.12 * max(0.0, hi["r0_ratio"] - 1.0), 0.70, 1.0))
            return float(np.clip(0.95 * h_est + 0.05 * h_r0, 0.50, 1.0))
        return h_est
