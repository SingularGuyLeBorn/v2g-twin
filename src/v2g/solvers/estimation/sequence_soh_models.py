"""P1 多循环 HI 序列 SOH 网络：Mamba S6、PG-Mamba 物理约束与同口径基线。

权重键名与预训练权重文件 data/mamba_soh_387.pt、data/pg_mamba_soh_387.pt 的 state_dict 保持一致。
基线：SeqMLP、SeqCNN1D、SeqTransformer，以及 Safitri 等（Results in Engineering, 2025）的
GRU-LSTM 集成基线 SeqGRULSTMEnsemble。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core.paths import resolve_data_file


class SelectiveSSM(nn.Module):
    """纯 PyTorch Mamba Selective SSM（S6）：零阶保持离散化 h_t = exp(Δ_t A) h_{t-1} + Δ_t B_t x_t。"""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 3, expand: int = 2) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(d_model * expand)
        self.dt_rank = max(4, d_model // 4)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                padding=d_conv - 1, groups=self.d_inner)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        a = torch.arange(1, self.d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a).unsqueeze(0).repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x_branch, z_branch = self.in_proj(x).chunk(2, dim=-1)
        x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, :seq_len]
        u = F.silu(x_conv.transpose(1, 2))
        dt_raw, b_mat, c_mat = torch.split(self.x_proj(u), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw))
        a_mat = -torch.exp(self.A_log)
        h = torch.zeros(bsz, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            dt_t = delta[:, t, :].unsqueeze(-1)
            u_t = u[:, t, :].unsqueeze(-1)
            b_t = b_mat[:, t, :].unsqueeze(1)
            c_t = c_mat[:, t, :].unsqueeze(1)
            h = torch.exp(dt_t * a_mat.unsqueeze(0)) * h + (dt_t * b_t) * u_t
            ys.append((h * c_t).sum(dim=-1))
        y = torch.stack(ys, dim=1) + u * self.D.view(1, 1, -1)
        return self.out_proj(y * F.silu(z_branch))


class MambaBlock(nn.Module):
    """Pre-Norm 残差块：x + Dropout(SSM(LayerNorm(x)))。"""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state=d_state, expand=expand)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.ssm(self.norm(x)))


class MambaSohNet(nn.Module):
    """多循环 HI 序列 Mamba SOH 网络：输入 (B, L, feat_dim+1)，末通道为归一化循环序号。"""

    def __init__(self, feat_dim: int = 16, d_model: int = 64, n_layers: int = 2, d_state: int = 16) -> None:
        super().__init__()
        self.in_dim = feat_dim + 1
        self.embed = nn.Sequential(nn.Linear(self.in_dim, d_model), nn.SiLU())
        self.blocks = nn.ModuleList([MambaBlock(d_model, d_state=d_state) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))

    def forward_sequence(self, seq_xt: torch.Tensor) -> torch.Tensor:
        """返回每一步的 SOH 预测 (B, L, 1)，用于时序差分物理约束。"""
        h = self.embed(seq_xt)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm_f(h))

    def forward(self, seq_xt: torch.Tensor, t_last: Optional[torch.Tensor] = None) -> torch.Tensor:
        if t_last is not None:
            prefix = seq_xt[:, :-1, :]
            last_feat = seq_xt[:, -1:, :-1]
            seq_xt = torch.cat([prefix, torch.cat([last_feat, t_last.unsqueeze(1)], dim=-1)], dim=1)
        return self.forward_sequence(seq_xt)[:, -1, :]


class MambaGNet(nn.Module):
    """PINN 动力学残差网络 G(t, x_last, u, du/dt, du/dx) -> du/dt 估计。"""

    def __init__(self, feat_dim: int = 16, hidden: int = 64) -> None:
        super().__init__()
        in_dim = 1 + feat_dim + 1 + 1 + feat_dim
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SeqMLP(nn.Module):
    """基线 1：展平序列 MLP。"""

    def __init__(self, seq_len: int, in_dim: int = 17, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(seq_len * in_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        return self.net(seq_xt.reshape(seq_xt.size(0), -1))


class SeqCNN1D(nn.Module):
    """基线 2：1D 卷积网络。"""

    def __init__(self, in_dim: int = 17, d_model: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(in_dim, d_model, 3, padding=1), nn.SiLU(),
                                 nn.Conv1d(d_model, d_model, 3, padding=1), nn.SiLU())
        self.head = nn.Linear(d_model, 1)

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(seq_xt.transpose(1, 2))[:, :, -1])


class SeqTransformer(nn.Module):
    """基线 3：因果 Transformer Encoder。"""

    def __init__(self, seq_len: int, in_dim: int = 17, d_model: int = 64, nhead: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                                           dropout=0.05, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        seq_len = seq_xt.size(1)
        h = self.embed(seq_xt) + self.pos[:, :seq_len, :]
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=seq_xt.device)
        return self.head(self.encoder(h, mask=mask, is_causal=True)[:, -1, :])


class SeqGRULSTMEnsemble(nn.Module):
    """基线 4：GRU 与 LSTM 双分支集成（Safitri et al., Results in Engineering 2025 思路）。

    两条循环支路各自输出 SOH，最终取可学习凸组合权重（softmax）加权平均。
    """

    def __init__(self, in_dim: int = 17, hidden: int = 64, n_layers: int = 2, dropout: float = 0.05) -> None:
        super().__init__()
        drop = dropout if n_layers > 1 else 0.0
        self.gru = nn.GRU(in_dim, hidden, num_layers=n_layers, batch_first=True, dropout=drop)
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=n_layers, batch_first=True, dropout=drop)
        self.head_gru = nn.Linear(hidden, 1)
        self.head_lstm = nn.Linear(hidden, 1)
        self.mix_logits = nn.Parameter(torch.zeros(2))

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        out_g, _ = self.gru(seq_xt)
        out_l, _ = self.lstm(seq_xt)
        y_g = self.head_gru(out_g[:, -1, :])
        y_l = self.head_lstm(out_l[:, -1, :])
        w = torch.softmax(self.mix_logits, dim=0)
        return w[0] * y_g + w[1] * y_l


class SeqGRU(nn.Module):
    """基线 5：纯 GRU 序列模型。"""

    def __init__(self, in_dim: int = 17, hidden: int = 64, n_layers: int = 2, dropout: float = 0.05) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(seq_xt)
        return self.head(out[:, -1, :])


class SeqLSTM(nn.Module):
    """基线 6：纯 LSTM 序列模型。"""

    def __init__(self, in_dim: int = 17, hidden: int = 64, n_layers: int = 2, dropout: float = 0.05) -> None:
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq_xt)
        return self.head(out[:, -1, :])


class SeqTCN(nn.Module):
    """基线 7：因果膨胀卷积网络（TCN，dilation=1,2,4）。"""

    def __init__(self, in_dim: int = 17, d_model: int = 64, kernel_size: int = 3) -> None:
        super().__init__()
        layers = []
        c_in = in_dim
        for d in (1, 2, 4):
            pad = (kernel_size - 1) * d
            layers.append(nn.Conv1d(c_in, d_model, kernel_size, padding=pad, dilation=d))
            c_in = d_model
        self.convs = nn.ModuleList(layers)
        self.dilations = (1, 2, 4)
        self.kernel_size = kernel_size
        self.head = nn.Linear(d_model, 1)

    def forward(self, seq_xt: torch.Tensor) -> torch.Tensor:
        h = seq_xt.transpose(1, 2)
        for conv, d in zip(self.convs, self.dilations):
            chop = (self.kernel_size - 1) * d
            h = conv(h)
            if chop > 0:
                h = h[:, :, :-chop]
            h = F.silu(h)
        return self.head(h[:, :, -1])


def compute_pg_mamba_physics_loss(
    u_seq: torch.Tensor,
    lam_monotone: float = 1.0,
    lam_curvature: float = 0.1,
    lam_monotone_l1: float = 0.0,
) -> torch.Tensor:
    """PG-Mamba 物理约束：一阶单调（L2+可选L1铰链，SOH 不随循环上升）+ 二阶曲率平滑。

    u_seq: (B, L, 1) 逐步 SOH 预测。lam_* 为损失项权重（非优化器步长）。
    """
    du = u_seq[:, 1:, :] - u_seq[:, :-1, :]
    loss_mono = torch.mean(F.relu(du) ** 2)
    loss_mono_l1 = torch.mean(F.relu(du)) if lam_monotone_l1 > 0.0 else torch.zeros((), device=u_seq.device, dtype=u_seq.dtype)
    if u_seq.size(1) >= 3:
        d2u = du[:, 1:, :] - du[:, :-1, :]
        loss_curv = torch.mean(d2u ** 2)
    else:
        loss_curv = torch.zeros((), device=u_seq.device, dtype=u_seq.dtype)
    return lam_monotone * loss_mono + lam_monotone_l1 * loss_mono_l1 + lam_curvature * loss_curv


def load_mamba_checkpoint(
    ckpt_path: Optional[str | Path] = None,
    device: str = "cpu",
) -> Tuple[MambaSohNet, Dict[str, object]]:
    """加载 Mamba/PG-Mamba 检查点，返回 (eval 模式网络, 元数据字典)。"""
    path = Path(ckpt_path) if ckpt_path is not None else resolve_data_file("mamba_soh_387.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MambaSohNet(
        feat_dim=int(ckpt.get("feat_dim", 16)),
        d_model=int(ckpt.get("d_model", 64)),
        n_layers=int(ckpt.get("n_layers", 2)),
        d_state=int(ckpt.get("d_state", 16)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {
        "seq_len": int(ckpt["seq_len"]),
        "feat_mean": np.asarray(ckpt["feat_mean"], dtype=np.float64),
        "feat_std": np.asarray(ckpt["feat_std"], dtype=np.float64),
        "t_max": float(ckpt["t_max"]),
        "mape_pct": float(ckpt.get("mape_pct", float("nan"))),
        "mvr_pct": float(ckpt.get("mvr_pct", float("nan"))),
    }
    return model, meta


def build_sequence_input(
    seq_features: np.ndarray,
    seq_cycles: np.ndarray,
    seq_len: int,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    t_max: float,
) -> np.ndarray:
    """序列定长化（不足左填首帧、超出取最近）并标准化，返回 (1, L, 17)。"""
    x = np.asarray(seq_features, dtype=np.float64)
    c = np.asarray(seq_cycles, dtype=np.float64).reshape(-1, 1)
    if x.ndim != 2 or x.shape[1] != 16:
        raise ValueError("seq_features 形状必须为 (L, 16)")
    if len(x) < seq_len:
        pad = seq_len - len(x)
        x = np.concatenate([np.repeat(x[:1], pad, axis=0), x], axis=0)
        c = np.concatenate([np.repeat(c[:1], pad, axis=0), c], axis=0)
    elif len(x) > seq_len:
        x, c = x[-seq_len:], c[-seq_len:]
    xn = (x - feat_mean) / feat_std
    tn = np.clip(c / t_max, 0.0, 1.2)
    return np.concatenate([xn, tn], axis=1)[None, :, :]
