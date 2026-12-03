"""PINN4SOH F 网络的 NumPy 推理（零 torch 依赖）。

结构 17→60→60→32→32→1，隐藏层 sine 激活，输出层线性。
权重来自 data/pinn_soh_F.npz（XJTU 24 芯）或 data/pinn_soh_F_387.npz（387 芯四实验室）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ...core.paths import resolve_data_file


class PinnSohEstimator:
    """PINN 纯 NumPy 前向推理器：输入 16 维 HI 与循环序号，输出 SOH。"""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        resolved = Path(path) if path is not None else resolve_data_file("pinn_soh_F.npz")
        data = np.load(resolved)
        self.weights = [(data[f"w{i}"], data[f"b{i}"]) for i in range(5)]
        self.feat_mean = data["feat_mean"]
        self.feat_std = data["feat_std"]
        self.t_max = float(data["t_max"][0])
        self.source_path = resolved

    def predict(self, features: np.ndarray, cycle: float) -> float:
        feats = np.asarray(features, dtype=np.float64).reshape(-1)
        if feats.shape[0] != 16:
            raise ValueError("PINN 需要 16 维 HI 特征")
        x = (feats - self.feat_mean) / self.feat_std
        t = np.clip(float(cycle) / self.t_max, 0.0, 1.2)
        z = np.concatenate([x, [t]])
        for i, (w, b) in enumerate(self.weights):
            z = z @ w.T + b
            if i < len(self.weights) - 1:
                z = np.sin(z)
        return float(z[0])
