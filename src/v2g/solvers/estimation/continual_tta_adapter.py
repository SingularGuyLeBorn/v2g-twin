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


class ContinualTTAMultiModalAdapter:
    """实车三模态持续测试期自适应（TTA）适配器：L2-SP 防遗忘 + 物理单调约束 + ACI 动态区间。

    专门解决单车按里程长期演进时的分布外漂移问题：
    - 冻结浅层 2D/1D 编码器保留通用电化学表征，只微调点特征旁路与融合预测头；
    - 严格遵守先预测、揭示真实安时标签、再更新 ACI 与 L2-SP 锚定参数的因果协议。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        norm_stats: Dict[str, Any],
        device: str = "cpu",
        tta_lr: float = 1.5e-3,
        lam_anchor: float = 0.08,
        lam_mono: float = 0.30,
        alpha_target: float = 0.10,
        gamma_aci: float = 0.05,
        aci_window: int = 48,
        aci_init_q_hat: float = 1.5,
        weight_decay: float = 1e-4,
        grad_clip: float = 2.0,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.norm_stats = norm_stats
        self.lam_anchor = float(lam_anchor)
        self.lam_mono = float(lam_mono)
        self.grad_clip = float(grad_clip)
        self.y_mu = float(norm_stats["y_mu"])
        self.y_sd = float(norm_stats["y_sd"])
        self.aci = AdaptiveConformalCalibrator(
            alpha_target=alpha_target,
            gamma_aci=gamma_aci,
            window_len=aci_window,
            init_q_hat=float(aci_init_q_hat),
        )
        # Note: override unbounded bounds usage safely via symmetric q_hat in original physical unit
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._adapt_params: List[torch.nn.Parameter] = []
        adapt_attr_names = ("head", "deg_head", "thermal_head", "net_pt")
        for attr in adapt_attr_names:
            mod = getattr(self.model, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    self._adapt_params.append(p)
        if hasattr(self.model, "c_ref"):
            self.model.c_ref.requires_grad_(True)
            self._adapt_params.append(self.model.c_ref)
        if not self._adapt_params:
            for p in self.model.parameters():
                p.requires_grad_(True)
                self._adapt_params.append(p)

        self._anchor_weights = [p.detach().clone() for p in self._adapt_params]
        self._opt = torch.optim.AdamW(self._adapt_params, lr=float(tta_lr), weight_decay=weight_decay)
        self._prev_pred_raw: Optional[float] = None

    def _prepare_batch(self, x2d: np.ndarray, x1d: np.ndarray, xpt: np.ndarray):
        s = self.norm_stats
        t2 = torch.tensor((x2d - s["m2"]) / s["s2"], dtype=torch.float32, device=self.device)
        t1 = torch.tensor((x1d - s["m1"]) / s["s1"], dtype=torch.float32, device=self.device)
        tp = torch.tensor((xpt - s["mpt"]) / s["spt"], dtype=torch.float32, device=self.device)
        return t2, t1, tp

    def seed_calibration(self, x2d: np.ndarray, x1d: np.ndarray, xpt: np.ndarray, y_true: np.ndarray) -> float:
        """用验证尾段先验标定 ACI 初始非顺应分位数半径。"""
        preds = np.array([self.predict(x2d[i : i + 1], x1d[i : i + 1], xpt[i : i + 1]) for i in range(len(y_true))])
        return self.aci.seed_residuals(y_true, preds)

    def predict(self, x2d: np.ndarray, x1d: np.ndarray, xpt: np.ndarray) -> float:
        self.model.eval()
        t2, t1, tp = self._prepare_batch(x2d, x1d, xpt)
        with torch.no_grad():
            pred_norm = self.model(t2, t1, tp)
        return float(pred_norm.item() * self.y_sd + self.y_mu)

    def anchor_distance_sq(self) -> float:
        return float(sum(torch.sum((p.detach() - p0) ** 2).item()
                         for p, p0 in zip(self._adapt_params, self._anchor_weights)))

    def adapt(
        self,
        x2d: np.ndarray,
        x1d: np.ndarray,
        xpt: np.ndarray,
        y_true: float,
        n_inner: int = 1,
    ) -> Dict[str, float]:
        """先因果预测 -> 更新 ACI -> L2-SP + 单调正则轻量微调融合头。"""
        y_pred = self.predict(x2d, x1d, xpt)
        q_before = float(self.aci.q_hat)
        aci_info = self.aci.update(float(y_true), y_pred)

        t2, t1, tp = self._prepare_batch(x2d, x1d, xpt)
        yt_norm = torch.tensor([(float(y_true) - self.y_mu) / self.y_sd], dtype=torch.float32, device=self.device)
        self.model.train()
        last_loss = 0.0
        for _ in range(max(1, int(n_inner))):
            pred_norm = self.model(t2, t1, tp)
            loss = F.smooth_l1_loss(pred_norm, yt_norm, beta=0.5)
            if self._prev_pred_raw is not None:
                prev_norm = (self._prev_pred_raw - self.y_mu) / self.y_sd
                loss = loss + self.lam_mono * torch.mean(F.relu(pred_norm - prev_norm) ** 2)
            anchor = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(self._adapt_params, self._anchor_weights))
            loss = loss + self.lam_anchor * anchor
            self._opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._adapt_params, self.grad_clip)
            self._opt.step()
            last_loss = float(loss.item())
        self.model.eval()
        self._prev_pred_raw = y_pred
        return {
            "y_pred": y_pred,
            "q_hat": q_before,
            "covered": float(aci_info["covered"]),
            "cum_coverage": float(aci_info["cum_coverage"]),
            "tta_loss": last_loss,
            "anchor_dist": self.anchor_distance_sq(),
        }
