"""SOH 观测器与充电会话表。

控制器看到的 SOH 只来自这里：
- ``initial``：到站时用会话特征（PINN）或真值加偏差/噪声给出初始估计；
- ``propagate``：日内按估计的损伤推进，不再读取真实 SOH。

PINN 会话来自留出的 XJTU 电芯；这是公开数据回放，不是在线 HI 提取。
"""

import csv
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

import numpy as np

from .pinn import PinnSoh
from ..core.paths import DATA_DIR

# 会话表中不属于健康特征（HI）的元数据列；其余 16 列必须恰好是 HI。
EXCLUDE_COLUMNS = {"cell", "cycle", "true_soh", "pred_soh"}


def load_soh_sessions(path=None):
    """读取 ``cell,cycle,true_soh,<16 HI>`` 会话表。"""
    if path is None:
        path = DATA_DIR / "pinn_sessions.csv"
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
    """真值扰动观测器的误差注入参数（用于 SOH 误差敏感性实验）。"""

    bias: float = 0.0       # 乘性系统偏差（如 0.02 = 系统性高估 2%）
    noise_std: float = 0.0  # 加性高斯噪声标准差


class SohObserver:
    """真值 + 偏差/噪声的敏感性观测器；只用于对照/敏感性。"""

    def __init__(self, params=None):
        self.params = params or SohObserverParams()

    def _perturb(self, h, rng):
        """对真值施加乘性偏差 + 加性噪声，裁剪到 [0, 1]。"""
        h_est = h * (1.0 + self.params.bias)
        if self.params.noise_std > 0.0:
            h_est += rng.normal(0.0, self.params.noise_std)
        return float(np.clip(h_est, 0.0, 1.0))

    def initial(self, h_true, rng, session=None):
        return self._perturb(h_true, rng)

    def update_online(self, ev_idx: int, h_est: float, p_dc: float, u_meas: float,
                      z_hat: float, v_rc_hat: float, params) -> float:
        """在线量测更新钩子；基类无操作，由带 ACI/Dual-EKF 的观测器覆写。"""
        return h_est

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
    """分布无关 Split Conformal SOH 不确定性区间校准器。

    从校准集绝对残差 ``|y_true - y_pred|`` 计算有限样本修正分位数 ``q_alpha``，
    得到覆盖率 ``>= 1 - alpha`` 的区间 ``[h_est - q_alpha, h_est + q_alpha]``。
    """

    def __init__(self, alpha: float = 0.10, q_hat: float = 0.025):
        self.alpha = float(alpha)
        self.q_hat = float(q_hat)

    def fit(self, y_true, y_pred) -> float:
        """用校准集残差拟合分位数半径 q_hat（有限样本修正的 (n+1)(1-α)/n 分位）。"""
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


class AdaptiveConformalCalibrator:
    """非平稳漂移下的在线自适应共形区间校准器（ACI, Gibbs & Candes 2021）。

    当跨电芯化学体系、动态脉冲工况或长期老化引起残差分布漂移时，通过
    ``alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)`` 动态调整有效显著性水平，
    结合滑动残差窗自适应扩缩半宽 ``q_hat``，保证非平稳长程覆盖率趋近 ``1 - alpha_target``。
    """

    def __init__(self, alpha_target: float = 0.10, gamma_aci: float = 0.04,
                 window_len: int = 64, init_q_hat: float = 0.015):
        self.alpha_target = float(alpha_target)
        self.alpha_t = float(alpha_target)
        self.gamma_aci = float(gamma_aci)
        self.window_len = max(8, int(window_len))
        self.q_hat = float(init_q_hat)
        self._res = [float(init_q_hat)] * 8
        self.n_updates = 0
        self.n_covered = 0

    def _recompute_q(self) -> float:
        arr = np.asarray(self._res[-self.window_len:], dtype=float)
        n = len(arr)
        eff_cov = min(1.0, max(0.0, 1.0 - self.alpha_t))
        level = min(1.0, ((n + 1.0) * eff_cov) / float(max(1, n)))
        self.q_hat = float(np.quantile(arr, level, method="higher") if hasattr(np, "quantile") else np.percentile(arr, 100.0 * level))
        return self.q_hat

    def seed_residuals(self, y_true, y_pred) -> float:
        res = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        if len(res) > 0:
            self._res = [float(r) for r in res[-self.window_len:]]
        return self._recompute_q()

    def bounds(self, h_est: float) -> tuple:
        return (
            float(np.clip(h_est - self.q_hat, 0.50, 1.0)),
            float(np.clip(h_est + self.q_hat, 0.50, 1.0)),
        )

    def update(self, y_true: float, y_pred: float) -> dict:
        """每步在线更新：未覆盖就收紧 alpha_t（区间变宽），覆盖则放松。"""
        err = abs(float(y_true) - float(y_pred))
        covered = bool(err <= self.q_hat + 1e-12)
        err_ind = 0.0 if covered else 1.0
        self.n_updates += 1
        if covered:
            self.n_covered += 1
        # ACI 核心递推：alpha_{t+1} = alpha_t + γ·(α_target - 未覆盖指示)
        self.alpha_t = float(np.clip(
            self.alpha_t + self.gamma_aci * (self.alpha_target - err_ind),
            0.005, 0.45,
        ))
        self._res.append(err)
        if len(self._res) > self.window_len:
            self._res = self._res[-self.window_len:]
        q_new = self._recompute_q()
        return {
            "err": err,
            "covered": covered,
            "q_hat": q_new,
            "alpha_t": self.alpha_t,
            "cum_coverage": self.n_covered / max(1, self.n_updates),
        }


class OnlineHIExtractor:
    """闭环部分充放电波形在线健康指标（HI）提取器。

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
        # 欧姆压降估计：OCV - 极化 - 实测端电压 ≈ R0·I；只用大电流步（信噪比高）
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
        # 过原点最小二乘：R0 = Σ(I·ΔV) / Σ(I²)，取最近 24 个大电流样本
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
    """闭环在线观测器：在线 HI 提取 + Conformal 校准，不依赖外部会话 CSV。

    驻留期间用大电流步的压降回归在线估计内阻，内阻相对出厂基准的
    增长比例映射为 SOH 下修；样本不足时保持先验不变。
    """

    def __init__(self, init_prior: float = 0.95, calibrator: Optional[SplitConformalCalibrator] = None,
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
