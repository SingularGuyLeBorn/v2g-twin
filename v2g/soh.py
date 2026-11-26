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
