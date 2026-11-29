"""B2：多循环 HI 序列 SOH 建模（Mamba Selective SSM + 物理信息约束 + 基线对照）。

与 B0/B1 单循环向量 PINN 的区别：
- 输入从单步 ``(16 HI, t)`` 17 维扩展为连续 ``L`` 个循环的序列 ``(L, 17)``；
- 核心主干采用 Selective State Space Model (Mamba S6)，按输入自适应生成
  步长 ``Delta`` 与状态矩阵 ``B, C``，捕捉电池长程退化轨迹；
- 支持同口径基线对照：``PINN-Mamba``、``Mamba-Pure``、``Transformer``、
  ``CNN-1D``、``MLP-Seq``；
- 提供与 ``SohObserver`` 兼容的 ``MambaSohObserver``，可直接接入 ``V2GEnv``。
"""

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .soh import AdaptiveConformalCalibrator, SohObserver
from ..core.paths import DATA_DIR


class SelectiveSSM(nn.Module):
    """纯 PyTorch 实现的 Mamba Selective State Space (S6) 核心层。

    状态更新（零阶保持离散化）：
      A_bar_t = exp(Delta_t * A),   B_bar_t = Delta_t * B_t
      h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
      y_t = sum_n (C_t * h_t) + D * x_t
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 3,
                 expand: int = 2):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(d_model * expand)
        self.dt_rank = max(4, d_model // 4)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
        )
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + 2 * self.d_state, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # S4D-Real 对角初始化：A = -(1, 2, ..., d_state)
        a = torch.arange(1, self.d_state + 1, dtype=torch.float32)
        a_log = torch.log(a).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(a_log)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        bsz, seq_len, _ = x.shape
        xz = self.in_proj(x)
        x_branch, z_branch = xz.chunk(2, dim=-1)  # (B, L, d_inner)

        # 因果 1D 卷积
        x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, :seq_len]
        u = F.silu(x_conv.transpose(1, 2))  # (B, L, d_inner)

        # 输入依赖的 Delta, B, C
        proj = self.x_proj(u)
        dt_raw, b_mat, c_mat = torch.split(
            proj, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt_raw))  # (B, L, d_inner)
        a_mat = -torch.exp(self.A_log)            # (d_inner, d_state)

        # 沿时间步L执行选择性扫描（对于 L=4..32 在 GPU 上极快且无需自定义 CUDA 核）
        h = torch.zeros(
            bsz, self.d_inner, self.d_state, device=x.device, dtype=x.dtype
        )
        ys = []
        for t in range(seq_len):
            dt_t = delta[:, t, :].unsqueeze(-1)       # (B, d_inner, 1)
            u_t = u[:, t, :].unsqueeze(-1)            # (B, d_inner, 1)
            b_t = b_mat[:, t, :].unsqueeze(1)         # (B, 1, d_state)
            c_t = c_mat[:, t, :].unsqueeze(1)         # (B, 1, d_state)
            a_bar = torch.exp(dt_t * a_mat.unsqueeze(0))
            b_bar = dt_t * b_t
            h = a_bar * h + b_bar * u_t
            y_t = (h * c_t).sum(dim=-1)               # (B, d_inner)
            ys.append(y_t)
        y_ssm = torch.stack(ys, dim=1)                # (B, L, d_inner)
        y = y_ssm + u * self.D.view(1, 1, -1)
        y = y * F.silu(z_branch)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    """Pre-Norm 残差块：x + Dropout(SSM(LayerNorm(x)))。"""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2,
                 dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state=d_state, expand=expand)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.ssm(self.norm(x)))


class MambaSohNet(nn.Module):
    """多循环 HI 序列 Mamba SOH 预测网络。

    输入 ``seq_x`` 形状为 ``(B, L, feat_dim)`` 与末步时间 ``t_last`` ``(B, 1)``；
    前向把 ``t_last`` 写入序列末步通道以便直接对 ``t_last`` 求物理梯度 ``du/dt``。
    """

    def __init__(self, feat_dim: int = 16, d_model: int = 64,
                 n_layers: int = 2, d_state: int = 16):
        super().__init__()
        self.in_dim = feat_dim + 1
        self.embed = nn.Sequential(
            nn.Linear(self.in_dim, d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state=d_state) for _ in range(n_layers)
        ])
        self.norm_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward_sequence(self, seq_xt: torch.Tensor) -> torch.Tensor:
        """返回整条序列每一步的 SOH 预测 ``(B, L, 1)``，用于时序差分物理约束。"""
        h = self.embed(seq_xt)
        for blk in self.blocks:
            h = blk(h)
        h_seq = self.norm_f(h)
        return self.head(h_seq)

    def forward(self, seq_xt: torch.Tensor,
                t_last: Optional[torch.Tensor] = None) -> torch.Tensor:
        if t_last is not None:
            # 将最后一步的时间通道替换为显式 requires_grad 的 t_last，用于 PDE 求导
            prefix = seq_xt[:, :-1, :]
            last_feat = seq_xt[:, -1:, :-1]
            last_step = torch.cat([last_feat, t_last.unsqueeze(1)], dim=-1)
            seq_xt = torch.cat([prefix, last_step], dim=1)
        return self.forward_sequence(seq_xt)[:, -1, :]


class MambaGNet(nn.Module):
    """PINN 动力学残差网络 G(t, x_last, u, du/dt, du/dx) -> du/dt 估计。"""

    def __init__(self, feat_dim: int = 16, hidden: int = 64):
        super().__init__()
        in_dim = 1 + feat_dim + 1 + 1 + feat_dim  # 35 when feat_dim=16
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SeqMLP(nn.Module):
    """基线 1：展平序列 MLP。"""

    def __init__(self, seq_len: int, in_dim: int = 17, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len * in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        return self.net(seq_xt.reshape(seq_xt.size(0), -1))


class SeqCNN1D(nn.Module):
    """基线 2：1D 卷积网络。"""

    def __init__(self, in_dim: int = 17, d_model: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Linear(d_model, 1)

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        h = self.net(seq_xt.transpose(1, 2))[:, :, -1]
        return self.head(h)


class SeqTransformer(nn.Module):
    """基线 3：因果 Transformer Encoder。"""

    def __init__(self, seq_len: int, in_dim: int = 17, d_model: int = 64,
                 nhead: int = 4, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.05, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        seq_len = seq_xt.size(1)
        h = self.embed(seq_xt) + self.pos[:, :seq_len, :]
        mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=seq_xt.device
        )
        h = self.encoder(h, mask=mask, is_causal=True)
        return self.head(h[:, -1, :])


class MambaSohObserver(SohObserver):
    """多循环序列 Mamba SOH 观测器，兼容 ``V2GEnv.soh_observer``。"""

    def __init__(self, ckpt_path=None, params=None, device: str = "cpu"):
        super().__init__(params)
        if ckpt_path is None:
            ckpt_path = (
                DATA_DIR / "mamba_soh_387.pt"
            )
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.device = torch.device(device)
        self.seq_len = int(ckpt["seq_len"])
        self.feat_mean = np.asarray(ckpt["feat_mean"], dtype=np.float64)
        self.feat_std = np.asarray(ckpt["feat_std"], dtype=np.float64)
        self.t_max = float(ckpt["t_max"])
        self.model = MambaSohNet(
            feat_dim=int(ckpt.get("feat_dim", 16)),
            d_model=int(ckpt.get("d_model", 64)),
            n_layers=int(ckpt.get("n_layers", 2)),
            d_state=int(ckpt.get("d_state", 16)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def predict_sequence(self, seq_features: np.ndarray,
                         seq_cycles: np.ndarray) -> float:
        x = np.asarray(seq_features, dtype=np.float64)
        c = np.asarray(seq_cycles, dtype=np.float64).reshape(-1, 1)
        if x.ndim != 2 or x.shape[1] != 16:
            raise ValueError("seq_features 形状必须为 (L, 16)")
        # 序列定长化：不足 L 步用首帧左填充，超出则保留最近的 L 步
        if len(x) < self.seq_len:
            pad_n = self.seq_len - len(x)
            x = np.concatenate([np.repeat(x[:1], pad_n, axis=0), x], axis=0)
            c = np.concatenate([np.repeat(c[:1], pad_n, axis=0), c], axis=0)
        elif len(x) > self.seq_len:
            x = x[-self.seq_len:]
            c = c[-self.seq_len:]
        xn = (x - self.feat_mean) / self.feat_std
        tn = np.clip(c / self.t_max, 0.0, 1.2)
        xt = np.concatenate([xn, tn], axis=1)[None, :, :]
        with torch.no_grad():
            pred = self.model(
                torch.tensor(xt, dtype=torch.float32, device=self.device)
            )
        return float(np.clip(pred.item(), 0.0, 1.2))

    def initial(self, h_true, rng, session=None):
        if session is None:
            raise ValueError("MambaSohObserver 需要会话特征")
        if "seq_features" in session and "seq_cycles" in session:
            h = self.predict_sequence(
                session["seq_features"], session["seq_cycles"]
            )
        else:
            # 退化为单循环重复构造长度为 L 的窗口
            feat = np.asarray(session["features"], dtype=np.float64)[None, :]
            cyc = np.asarray([session["cycle"]], dtype=np.float64)
            h = self.predict_sequence(feat, cyc)
        return self._perturb(h, rng)


class ContinualTTAMambaObserver(MambaSohObserver):
    """带物理正则、L2-SP 防遗忘锚定与 ACI 自适应区间的持续测试时自适应观测器。

    工作方式（严格先验预测 -> 揭示真值 -> ACI 更新 -> 在线微调）：
    1. 冻结浅层 ``embed`` 与早期块，仅开放末层 ``MambaBlock`` + ``norm_f`` + ``head``；
    2. 对可调参数施加 ``L2-SP`` 弹性锚定 ``lam_anchor * ||theta - theta_src||^2`` 防止源化学体系灾难性遗忘；
    3. 同步叠加时序单调性物理约束 ``ReLU(du)^2`` 与可选小批量源域回放锚定；
    4. 通过 ``AdaptiveConformalCalibrator`` 实时输出动态置信半宽 ``q_t``。
    """

    def __init__(self, ckpt_path=None, params=None, device: str = "cpu",
                 tta_lr: float = 8e-4, lam_anchor: float = 0.05,
                 lam_mono: float = 1.0, alpha_target: float = 0.10,
                 gamma_aci: float = 0.05):
        super().__init__(ckpt_path=ckpt_path, params=params, device=device)
        self.lam_anchor = float(lam_anchor)
        self.lam_mono = float(lam_mono)
        self.aci = AdaptiveConformalCalibrator(
            alpha_target=alpha_target, gamma_aci=gamma_aci, window_len=64, init_q_hat=0.015,
        )
        # 冻结策略：浅层（嵌入 + 早期块）承载通用退化表征，保持冻结；
        # 只开放最后一个块 + 归一化 + 输出头做轻量在线适配（防小样本过拟合）。
        for p in self.model.parameters():
            p.requires_grad_(False)
        adapt_modules = [self.model.blocks[-1], self.model.norm_f, self.model.head]
        self._adapt_params = []
        for mod in adapt_modules:
            for p in mod.parameters():
                p.requires_grad_(True)
                self._adapt_params.append(p)
        self._anchor_weights = [p.detach().clone() for p in self._adapt_params]
        self._tta_opt = torch.optim.AdamW(self._adapt_params, lr=float(tta_lr), weight_decay=1e-4)

    def _to_tensor(self, seq_features: np.ndarray, seq_cycles: np.ndarray) -> torch.Tensor:
        x = np.asarray(seq_features, dtype=np.float64)
        c = np.asarray(seq_cycles, dtype=np.float64).reshape(-1, 1)
        if len(x) < self.seq_len:
            pad_n = self.seq_len - len(x)
            x = np.concatenate([np.repeat(x[:1], pad_n, axis=0), x], axis=0)
            c = np.concatenate([np.repeat(c[:1], pad_n, axis=0), c], axis=0)
        elif len(x) > self.seq_len:
            x = x[-self.seq_len:]
            c = c[-self.seq_len:]
        xn = (x - self.feat_mean) / self.feat_std
        tn = np.clip(c / self.t_max, 0.0, 1.2)
        xt = np.concatenate([xn, tn], axis=1)[None, :, :]
        return torch.tensor(xt, dtype=torch.float32, device=self.device)

    def adapt_step(
        self,
        seq_features: np.ndarray,
        seq_cycles: np.ndarray,
        target_soh: float,
        n_inner: int = 1,
        replay_xt: Optional[torch.Tensor] = None,
        replay_y: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """严格在线序列前向预测，随后以真值更新 ACI 与末层参数。"""
        h_pred = self.predict_sequence(seq_features, seq_cycles)
        aci_info = self.aci.update(float(target_soh), h_pred)

        xt = self._to_tensor(seq_features, seq_cycles)
        yt = torch.tensor([[float(target_soh)]], dtype=torch.float32, device=self.device)
        self.model.train()
        last_loss = 0.0
        for _ in range(max(1, int(n_inner))):
            u_seq = self.model.forward_sequence(xt)
            pred = u_seq[:, -1, :]
            loss_mse = F.mse_loss(pred, yt)
            # 物理单调性：SOH 不应随循环上升，惩罚正向时序差分
            du = u_seq[:, 1:, :] - u_seq[:, :-1, :]
            loss_mono = torch.mean(F.relu(du) ** 2)
            loss_anchor = torch.tensor(0.0, device=self.device)
            for p, p0 in zip(self._adapt_params, self._anchor_weights):
                loss_anchor = loss_anchor + torch.sum((p - p0) ** 2)
            loss = loss_mse + self.lam_mono * loss_mono + self.lam_anchor * loss_anchor
            if replay_xt is not None and replay_y is not None:
                r_pred = self.model.forward_sequence(replay_xt)[:, -1, :]
                loss = loss + 0.5 * F.mse_loss(r_pred, replay_y)
            self._tta_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._adapt_params, 1.0)
            self._tta_opt.step()
            last_loss = float(loss.item())
        self.model.eval()
        return {
            "h_pred": h_pred,
            "q_hat": aci_info["q_hat"],
            "covered": float(aci_info["covered"]),
            "cum_coverage": aci_info["cum_coverage"],
            "tta_loss": last_loss,
        }


def load_seq_sessions(path=None):
    """读取留出电芯的多循环序列会话（兼容 ``V2GEnv(soh_sessions=...)``）。"""
    if path is None:
        path = (
            DATA_DIR / "mamba_seq_sessions.npz"
        )
    d = np.load(path, allow_pickle=False)
    sessions = []
    n = len(d["true_soh"])
    for i in range(n):
        seq_f = d["seq_features"][i]
        seq_c = d["seq_cycles"][i]
        sessions.append({
            "cell": str(d["cells"][i]),
            "cycle": float(seq_c[-1]),
            "true_soh": float(d["true_soh"][i]),
            "features": seq_f[-1].tolist(),
            "seq_features": seq_f,
            "seq_cycles": seq_c,
        })
    return sessions
