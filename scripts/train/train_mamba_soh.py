"""B2：在 387 颗 Nature 电芯上训练多循环 HI 序列 Mamba SOH 并做架构/序列消融。

对比方法（全部使用完全一致的 309/78 分层电芯划分与 (B, L, 17) 窗口）：
1. PINN-Mamba：Mamba Selective SSM + PINN PDE 残差 (alpha) + 单调约束 (beta)
2. Mamba-Pure：Mamba Selective SSM，仅数据损失（消融物理约束）
3. Transformer：因果多头自注意力编码器
4. CNN-1D：因果 1D 卷积网络
5. MLP-Seq：展平多循环序列 MLP

并做序列长度消融 L ∈ {4, 8, 16}，保存：
- ``data/mamba_soh_387.pt``（最佳 PINN-Mamba 权重，供 MambaSohObserver 加载）
- ``data/mamba_seq_sessions.npz``（留出测试电芯的 24 条多循环会话，供闭环回放）
- ``results/mamba_seq/report.json``、``results/mamba_seq/comparison.png``
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.train.train_pinn_full import load_cells, split_cells  # noqa: E402
from v2g.battery.mamba_soh import (  # noqa: E402
    MambaGNet,
    MambaSohNet,
    SeqCNN1D,
    SeqMLP,
    SeqTransformer,
)


def build_sequence_dataset(cells, names, feat_mean, feat_std, t_max, seq_len):
    """按电芯构造连续 seq_len 步滑动窗口，严格不跨电芯拼接。"""
    seqs, targets, meta = [], [], []
    for name in names:
        x, y, ds = cells[name]
        n = len(y)
        if n < seq_len:
            continue
        xn = (x - feat_mean) / feat_std
        cycles = np.arange(n, dtype=np.float64)
        tn = np.clip(cycles / t_max, 0.0, 1.2).reshape(-1, 1)
        xt = np.concatenate([xn, tn], axis=1)  # (n, 17)
        # 使用滑动窗口索引向量化构造
        idx = np.arange(seq_len)[None, :] + np.arange(n - seq_len + 1)[:, None]
        seqs.append(xt[idx])
        targets.append(y[seq_len - 1:])
        meta.append((name, ds, n - seq_len + 1))
    x_seq = np.concatenate(seqs, axis=0).astype(np.float32)
    y_tgt = np.concatenate(targets, axis=0).astype(np.float32).reshape(-1, 1)
    return x_seq, y_tgt, meta


def eval_per_cell(predict_fn, cells, names, feat_mean, feat_std, t_max, seq_len):
    """逐电芯评估 MAPE。"""
    per_cell, all_err = {}, []
    by_ds = {}
    for name in names:
        x, y, ds = cells[name]
        n = len(y)
        if n < seq_len:
            continue
        xn = (x - feat_mean) / feat_std
        cycles = np.arange(n, dtype=np.float64)
        tn = np.clip(cycles / t_max, 0.0, 1.2).reshape(-1, 1)
        xt = np.concatenate([xn, tn], axis=1)
        idx = np.arange(seq_len)[None, :] + np.arange(n - seq_len + 1)[:, None]
        x_win = xt[idx].astype(np.float32)
        y_win = y[seq_len - 1:]
        pred = predict_fn(x_win)
        err = np.abs(pred - y_win) / np.maximum(y_win, 1e-6)
        mape = float(100.0 * np.mean(err))
        per_cell[name] = round(mape, 4)
        all_err.append(err)
        by_ds.setdefault(ds, []).append(mape)
    overall_mape = 100.0 * float(np.mean(np.concatenate(all_err)))
    ds_mape = {ds: round(float(np.mean(v)), 4) for ds, v in by_ds.items()}
    return round(overall_mape, 4), ds_mape, per_cell


def train_pinn_mamba(x_tr, y_tr, epochs, batch, lr, alpha, beta, seed,
                     device, d_model=64, n_layers=2, d_state=16):
    """训练物理引导 Mamba（PG-Mamba 前身）。"""
    torch.manual_seed(seed)
    F = MambaSohNet(feat_dim=16, d_model=d_model, n_layers=n_layers,
                    d_state=d_state).to(device)
    G = MambaGNet(feat_dim=16, hidden=64).to(device)
    params = list(F.parameters()) + list(G.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_tr.shape[0]
    losses = []
    for epoch in range(epochs):
        F.train()
        G.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            xb_seq = x_tr[idx]
            yb = y_tr[idx]
            if alpha > 0 or beta > 0:
                t_last = xb_seq[:, -1, -1:].clone().requires_grad_(True)
                x_last = xb_seq[:, -1, :-1].clone().requires_grad_(True)
                # 将可导 x_last 拼回末步
                prefix = xb_seq[:, :-1, :]
                last_full = torch.cat([x_last, t_last], dim=-1).unsqueeze(1)
                seq_in = torch.cat([prefix, last_full], dim=1)
                u = F(seq_in)
                ones = torch.ones_like(u)
                du_dt = torch.autograd.grad(
                    u, t_last, grad_outputs=ones,
                    create_graph=True, retain_graph=True,
                )[0]
                du_dx = torch.autograd.grad(
                    u, x_last, grad_outputs=ones, retain_graph=True,
                )[0]
                g = G(torch.cat([t_last, x_last, u, du_dt, du_dx], dim=-1))
                loss = (
                    torch.mean((u - yb) ** 2)
                    + alpha * torch.mean((du_dt - g) ** 2)
                    + beta * torch.mean(torch.relu(du_dt) ** 2)
                )
            else:
                u = F(xb_seq)
                loss = torch.mean((u - yb) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss.item()) * len(idx)
        scheduler.step()
        losses.append(tot / n)
    return F, losses


def train_seq_baseline(model, x_tr, y_tr, epochs, batch, lr, seed, device):
    """训练序列基线（Transformer/CNN/MLP）。"""
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_tr.shape[0]
    losses = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            pred = model(x_tr[idx])
            loss = torch.mean((pred - y_tr[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()) * len(idx)
        scheduler.step()
        losses.append(tot / n)
    return model, losses


def make_predict_fn(model, device, eval_batch=8192):
    """构造统一预测接口。"""
    def _pred(x_win_np):
        """单序列预测闭包。"""
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(x_win_np), eval_batch):
                xb = torch.tensor(
                    x_win_np[s:s + eval_batch], dtype=torch.float32,
                    device=device,
                )
                out.append(model(xb).cpu().numpy().ravel())
        return np.concatenate(out)
    return _pred


def export_seq_sessions(cells, test_names, seq_len, out_path: Path):
    """从留出电芯的 10%/35%/60%/85% 进度导出多循环会话包供 V2GEnv 回放。"""
    picked = [n for n in test_names if len(cells[n][1]) >= max(seq_len + 5, 40)][:8]
    seq_feats, seq_cycs, true_soh, cell_names = [], [], [], []
    for name in picked:
        x, y, _ = cells[name]
        n = len(y)
        for frac in (0.15, 0.45, 0.75):
            end = int(round(frac * (n - 1)))
            end = max(seq_len - 1, min(end, n - 1))
            start = end - seq_len + 1
            seq_feats.append(x[start:end + 1])
            seq_cycs.append(np.arange(start, end + 1, dtype=np.float64))
            true_soh.append(float(y[end]))
            cell_names.append(name)
    np.savez(
        out_path,
        seq_features=np.asarray(seq_feats, dtype=np.float64),
        seq_cycles=np.asarray(seq_cycs, dtype=np.float64),
        true_soh=np.asarray(true_soh, dtype=np.float64),
        cells=np.asarray(cell_names),
    )


def plot_comparison(results: dict, seq_ablation: dict, out_path: Path):
    """绘制模型对比图。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    names = list(results.keys())
    mapes = [results[k]["mape_pct"] for k in names]
    colors = ["#0f6e56" if "PINN-Mamba" in n else "#4a7ab5" for n in names]
    bars = axes[0].bar(range(len(names)), mapes, color=colors)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].set_ylabel("Held-out Test MAPE (%)")
    axes[0].set_title("B2: 387-Cell Sequence SOH Architecture Comparison (L=16)")
    for b, v in zip(bars, mapes):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.04,
                     f"{v:.2f}%", ha="center", va="bottom", fontsize=9)

    lens = sorted(seq_ablation.keys())
    l_mapes = [seq_ablation[L]["mape_pct"] for L in lens]
    axes[1].plot(lens, l_mapes, marker="o", linewidth=2, color="#185fa5")
    for L, v in zip(lens, l_mapes):
        axes[1].text(L, v + 0.03, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(lens)
    axes[1].set_xlabel("Sequence Length L (cycles)")
    axes[1].set_ylabel("PINN-Mamba Test MAPE (%)")
    axes[1].set_title("Sequence Window Length Ablation")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    """入口：B2 序列建模训练与对照。"""
    p = argparse.ArgumentParser(description="B2: Mamba Sequence SOH on 387 cells")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    device = torch.device(
        "cuda" if (args.device == "cuda" or
                   (args.device == "auto" and torch.cuda.is_available()))
        else "cpu"
    )
    print(f"B2 device={device}  seq_len={args.seq_len}  epochs={args.epochs}", flush=True)

    cells = load_cells()
    train_names, test_names = split_cells(cells, holdout_dataset=None)
    all_x = np.concatenate([cells[n][0] for n in train_names])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n][1]) - 1 for n in train_names))

    x_np, y_np, _ = build_sequence_dataset(
        cells, train_names, feat_mean, feat_std, t_max, args.seq_len
    )
    x_tr = torch.tensor(x_np, device=device)
    y_tr = torch.tensor(y_np, device=device)
    print(f"Train windows: {x_tr.shape}, Test cells: {len(test_names)}", flush=True)

    results = {}

    # 1. PINN-Mamba
    t0 = time.perf_counter()
    pinn_mamba, losses = train_pinn_mamba(
        x_tr, y_tr, args.epochs, args.batch, args.lr,
        args.alpha, args.beta, args.seed, device,
    )
    rt = round(time.perf_counter() - t0, 2)
    mape, ds_mape, per_cell = eval_per_cell(
        make_predict_fn(pinn_mamba, device),
        cells, test_names, feat_mean, feat_std, t_max, args.seq_len,
    )
    results["PINN-Mamba"] = {
        "mape_pct": mape, "by_dataset": ds_mape,
        "final_loss": round(losses[-1], 7), "runtime_s": rt,
        "params": sum(w.numel() for w in pinn_mamba.parameters()),
    }
    print("PINN-Mamba:", results["PINN-Mamba"], flush=True)

    # 保存权重供 MambaSohObserver 使用
    ckpt_path = REPO_ROOT / "data" / "mamba_soh_387.pt"
    torch.save({
        "state_dict": {k: v.cpu() for k, v in pinn_mamba.state_dict().items()},
        "seq_len": args.seq_len,
        "feat_dim": 16,
        "d_model": 64,
        "n_layers": 2,
        "d_state": 16,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "t_max": t_max,
        "mape_pct": mape,
    }, ckpt_path)
    export_seq_sessions(cells, test_names, args.seq_len,
                        REPO_ROOT / "data" / "mamba_seq_sessions.npz")

    # 2. Mamba-Pure (无物理约束)
    t0 = time.perf_counter()
    pure_mamba, losses_pm = train_pinn_mamba(
        x_tr, y_tr, args.epochs, args.batch, args.lr,
        0.0, 0.0, args.seed, device,
    )
    rt = round(time.perf_counter() - t0, 2)
    mape_pm, ds_pm, _ = eval_per_cell(
        make_predict_fn(pure_mamba, device),
        cells, test_names, feat_mean, feat_std, t_max, args.seq_len,
    )
    results["Mamba-Pure"] = {
        "mape_pct": mape_pm, "by_dataset": ds_pm,
        "final_loss": round(losses_pm[-1], 7), "runtime_s": rt,
        "params": sum(w.numel() for w in pure_mamba.parameters()),
    }
    print("Mamba-Pure:", results["Mamba-Pure"], flush=True)

    # 3-5. Transformer, CNN-1D, MLP-Seq
    baselines = [
        ("Transformer", SeqTransformer(args.seq_len, in_dim=17, d_model=64, nhead=4, n_layers=2)),
        ("CNN-1D", SeqCNN1D(in_dim=17, d_model=64)),
        ("MLP-Seq", SeqMLP(args.seq_len, in_dim=17, hidden=128)),
    ]
    for name, model in baselines:
        t0 = time.perf_counter()
        m, ls = train_seq_baseline(
            model, x_tr, y_tr, args.epochs, args.batch, args.lr, args.seed, device
        )
        rt = round(time.perf_counter() - t0, 2)
        mp, ds_m, _ = eval_per_cell(
            make_predict_fn(m, device),
            cells, test_names, feat_mean, feat_std, t_max, args.seq_len,
        )
        results[name] = {
            "mape_pct": mp, "by_dataset": ds_m,
            "final_loss": round(ls[-1], 7), "runtime_s": rt,
            "params": sum(w.numel() for w in m.parameters()),
        }
        print(f"{name}:", results[name], flush=True)

    # 序列长度消融 L ∈ {4, 8, 16}
    seq_ablation = {args.seq_len: {"mape_pct": mape, "by_dataset": ds_mape}}
    for L in (4, 8):
        if L == args.seq_len:
            continue
        x_l, y_l, _ = build_sequence_dataset(
            cells, train_names, feat_mean, feat_std, t_max, L
        )
        m_l, _ = train_pinn_mamba(
            torch.tensor(x_l, device=device),
            torch.tensor(y_l, device=device),
            args.epochs, args.batch, args.lr,
            args.alpha, args.beta, args.seed, device,
        )
        mp_l, ds_l, _ = eval_per_cell(
            make_predict_fn(m_l, device),
            cells, test_names, feat_mean, feat_std, t_max, L,
        )
        seq_ablation[L] = {"mape_pct": mp_l, "by_dataset": ds_l}
        print(f"PINN-Mamba L={L}:", seq_ablation[L], flush=True)

    out_dir = REPO_ROOT / "results" / "mamba_seq"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "B2: Multi-cycle HI Sequence SOH Prediction (387 cells)",
        "cells_train": len(train_names),
        "cells_test": len(test_names),
        "seq_len": args.seq_len,
        "epochs": args.epochs,
        "device": str(device),
        "b1_single_cycle_pinn_ref_mape": 1.9411,
        "models": results,
        "seq_len_ablation": {str(k): v for k, v in sorted(seq_ablation.items())},
        "pinn_mamba_per_cell": per_cell,
        "weights": "data/mamba_soh_387.pt",
        "sessions": "data/mamba_seq_sessions.npz",
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_comparison(results, seq_ablation, out_dir / "comparison.png")
    print("B2 completed ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
