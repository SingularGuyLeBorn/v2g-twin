"""持续测试时自适应（TTA）Mamba 适配器：L2-SP 防遗忘 + 物理单调约束 + ACI 动态区间。

严格遵循先预测、后揭示实验室标签、再更新 ACI 与末层参数的时序协议。
实验室全放电安时积分标签在离线评测或延迟到达阶段通过 adapt() 送入；在线 estimate() 仅使用观测特征。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .conformal_uncertainty import AdaptiveConformalCalibrator
from .sequence_soh_models import build_sequence_input, load_mamba_checkpoint


class ContinualTTAMambaAdapter:
    """冻结浅层，仅开放末层 MambaBlock + norm_f + head 做轻量在线适配。"""

    def __init__(self, ckpt_path: Optional[str | Path] = None, device: str = "cpu",
                 tta_lr: float = 8e-4, lam_anchor: float = 0.05, lam_mono: float = 1.0,
                 alpha_target: float = 0.10, gamma_aci: float = 0.05,
                 aci_window: int = 64, aci_init_q_hat: float = 0.015,
                 weight_decay: float = 1e-4, grad_clip: float = 1.0) -> None:
        self.device = torch.device(device)
        self.model, meta = load_mamba_checkpoint(ckpt_path, device)
        self.seq_len = int(meta["seq_len"])
        self.feat_mean = meta["feat_mean"]
        self.feat_std = meta["feat_std"]
        self.t_max = float(meta["t_max"])
        self.lam_anchor = float(lam_anchor)
        self.lam_mono = float(lam_mono)
        self.grad_clip = float(grad_clip)
        self.aci = AdaptiveConformalCalibrator(alpha_target=alpha_target, gamma_aci=gamma_aci,
                                               window_len=aci_window, init_q_hat=aci_init_q_hat)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._adapt_params: List[torch.nn.Parameter] = []
        for mod in (self.model.blocks[-1], self.model.norm_f, self.model.head):
            for p in mod.parameters():
                p.requires_grad_(True)
                self._adapt_params.append(p)
        self._anchor_weights = [p.detach().clone() for p in self._adapt_params]
        self._opt = torch.optim.AdamW(self._adapt_params, lr=float(tta_lr), weight_decay=weight_decay)

    def _to_tensor(self, seq_features: np.ndarray, seq_cycles: np.ndarray) -> torch.Tensor:
        xt = build_sequence_input(seq_features, seq_cycles, self.seq_len,
                                  self.feat_mean, self.feat_std, self.t_max)
        return torch.tensor(xt, dtype=torch.float32, device=self.device)

    def predict(self, seq_features: np.ndarray, seq_cycles: np.ndarray) -> float:
        """基于冻结模型权重执行纯前向预测。"""
        self.model.eval()
        with torch.no_grad():
            pred = self.model(self._to_tensor(seq_features, seq_cycles))
        return float(np.clip(pred.item(), 0.0, 1.2))

    def anchor_distance_sq(self) -> float:
        """当前可调参数与源域锚点的 L2 距离平方（衡量遗忘程度）。"""
        return float(sum(torch.sum((p.detach() - p0) ** 2).item()
                         for p, p0 in zip(self._adapt_params, self._anchor_weights)))

    def adapt(self, seq_features: np.ndarray, seq_cycles: np.ndarray, soh_label: float,
              n_inner: int = 1, replay_xt: Optional[torch.Tensor] = None,
              replay_y: Optional[torch.Tensor] = None, replay_weight: float = 0.5) -> Dict[str, float]:
        """先验预测 -> ACI 更新 -> 在线微调。"""
        h_pred = self.predict(seq_features, seq_cycles)
        aci_info = self.aci.update(float(soh_label), h_pred)
        xt = self._to_tensor(seq_features, seq_cycles)
        yt = torch.tensor([[float(soh_label)]], dtype=torch.float32, device=self.device)
        self.model.train()
        last_loss = 0.0
        for _ in range(max(1, int(n_inner))):
            u_seq = self.model.forward_sequence(xt)
            loss = F.mse_loss(u_seq[:, -1, :], yt)
            du = u_seq[:, 1:, :] - u_seq[:, :-1, :]
            loss = loss + self.lam_mono * torch.mean(F.relu(du) ** 2)
            anchor = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(self._adapt_params, self._anchor_weights))
            loss = loss + self.lam_anchor * anchor
            if replay_xt is not None and replay_y is not None:
                r_pred = self.model.forward_sequence(replay_xt)[:, -1, :]
                loss = loss + replay_weight * F.mse_loss(r_pred, replay_y)
            self._opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._adapt_params, self.grad_clip)
            self._opt.step()
            last_loss = float(loss.item())
        self.model.eval()
        return {"h_pred": h_pred, "q_hat": aci_info["q_hat"], "covered": float(aci_info["covered"]),
                "cum_coverage": aci_info["cum_coverage"], "tta_loss": last_loss}
