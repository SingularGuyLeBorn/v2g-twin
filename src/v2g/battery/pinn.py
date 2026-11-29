"""PINN4SOH F 网络的 NumPy 推理。

训练端在 ``scripts/train_pinn.py``（torch CPU）；运行端只读
``data/pinn_soh_F.npz``，不依赖 torch。F 结构：
17→60→60→32→32→1，隐藏层 sine，最后一层线性。
"""

from pathlib import Path

import numpy as np
from ..core.paths import DATA_DIR


class PinnSoh:
    """PINN4SOH 的纯 NumPy 前向推理器。

    训练产物（权重 + 特征归一化统计 + 循环数上界）打包在单个 npz 中，
    推理端零 torch 依赖——车队仿真里每辆车每个到站事件都要调一次，
    轻量推理器避免把深度学习框架拖进运行时。

    参数:
        path: 权重 npz 路径；None 时用 ``data/pinn_soh_F.npz``（XJTU 24 芯训练版）。
    """

    def __init__(self, path=None):
        if path is None:
            path = DATA_DIR / "pinn_soh_F.npz"
        data = np.load(path)
        self.weights = [
            (data["w%d" % i], data["b%d" % i]) for i in range(5)
        ]
        self.feat_mean = data["feat_mean"]
        self.feat_std = data["feat_std"]
        self.t_max = float(data["t_max"][0])

    def predict(self, features, cycle):
        """输入 16 维 HI 与循环序号，输出 SOH（0–1）。"""
        features = np.asarray(features, dtype=np.float64).reshape(-1)
        if features.shape[0] != 16:
            raise ValueError("PINN 需要 16 维 HI")
        # 标准化 16 维健康特征，拼接归一化循环序号作为第 17 维时间输入
        x = (features - self.feat_mean) / self.feat_std
        t = np.clip(float(cycle) / self.t_max, 0.0, 1.2)
        z = np.concatenate([x, [t]])
        for i, (w, b) in enumerate(self.weights):
            z = z @ w.T + b
            if i < len(self.weights) - 1:
                z = np.sin(z)  # sine 激活：PINN4SOH 原文选择，利于拟合退化的周期/振荡成分
        return float(z[0])
