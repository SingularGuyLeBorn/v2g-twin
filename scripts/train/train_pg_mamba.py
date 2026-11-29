"""(B2 改进)：时序差分物理引导 Mamba (PG-Mamba) 训练与物理合规评测。

针对原版 ``PINN-Mamba`` 二阶 autograd 穿透 16 步循环导致训练缓慢（472.7 s）且
点态 PDE 未约束序列内部单调性的痛点，提出改进 ``PG-Mamba``：
1. 一次前向输出整条窗口轨迹 ``u_seq: (B, L, 1)``；
2. 联合损失 = 末步精度 + 全轨迹监督 + 时序有限差分单调惩罚
   ``relu(u_k - u_{k-1} - tol)^2`` + 一阶差分退化率平滑一致性；
3. 零二阶求导图开销，同时显式压低留出电芯预测轨迹的「非物理反弹违约率 (MVR)」。

输出：``results/pg_mamba/report.json``、``data/pg_mamba_soh_387.pt``、
可选上报 SwanLab。
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.train.train_pinn_full import load_cells, split_cells  # noqa: E402
from v2g.battery.mamba_soh import MambaSohNet  # noqa: E402


def build_seq_with_ytraj(cells, names, feat_mean, feat_std, t_max, seq_len):
    """构造 (B, L, 17) 输入窗口及对应的完整序列目标 (B, L, 1)。"""
    seqs, y_seqs = [], []
    for name in names:
        x, y, _ = cells[name]
        n = len(y)
        if n < seq_len:
            continue
        xn = (x - feat_mean) / feat_std
        cycles = np.arange(n, dtype=np.float64)
        tn = np.clip(cycles / t_max, 0.0, 1.2).reshape(-1, 1)
        xt = np.concatenate([xn, tn], axis=1)
        idx = np.arange(seq_len)[None, :] + np.arange(n - seq_len + 1)[:, None]
        seqs.append(xt[idx])
        y_seqs.append(y[idx][..., None])
    return (
        np.concatenate(seqs, axis=0).astype(np.float32),
        np.concatenate(y_seqs, axis=0).astype(np.float32),
    )


def eval_accuracy_and_monotonicity(model, cells, names, feat_mean, feat_std,
                                   t_max, seq_len, device, tol=1e-4):
    """在留出电芯上同时评估 MAPE (%) 与序列非物理单调违约率 MVR (%)。"""
    model.eval()
    all_err, all_mvr = [], []
    by_ds = {}
    with torch.no_grad():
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
            preds = []
            for s in range(0, len(x_win), 4096):
                xb = torch.tensor(x_win[s:s + 4096], device=device)
                preds.append(model(xb).cpu().numpy().ravel())
            pred = np.concatenate(preds)
            y_win = y[seq_len - 1:]
            err = np.abs(pred - y_win) / np.maximum(y_win, 1e-6)
            mvr = float(np.mean(np.diff(pred) > tol)) * 100.0 if len(pred) > 1 else 0.0
            all_err.append(err)
            all_mvr.append(mvr)
            by_ds.setdefault(ds, []).append(float(100.0 * np.mean(err)))
    mape = 100.0 * float(np.mean(np.concatenate(all_err)))
    mvr_mean = float(np.mean(all_mvr))
    ds_mape = {ds: round(float(np.mean(v)), 4) for ds, v in by_ds.items()}
    return round(mape, 4), round(mvr_mean, 4), ds_mape


def train_variant(x_tr, y_seq_tr, epochs, batch, lr, lam_traj, lam_mono,
                  lam_smooth, seed, device, swan=None, prefix="pg_mamba"):
    """训练一个 PG-Mamba 变体（差分物理约束）。"""
    torch.manual_seed(seed)
    model = MambaSohNet(feat_dim=16, d_model=64, n_layers=2, d_state=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_tr.size(0)
    t0 = time.perf_counter()
    losses = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb = x_tr[idx]
            yb_seq = y_seq_tr[idx]
            u_seq = model.forward_sequence(xb)  # (B, L, 1)
            loss_end = torch.mean((u_seq[:, -1, :] - yb_seq[:, -1, :]) ** 2)
            loss = loss_end
            if lam_traj > 0:
                loss = loss + lam_traj * torch.mean((u_seq - yb_seq) ** 2)
            if lam_mono > 0 or lam_smooth > 0:
                du = u_seq[:, 1:, :] - u_seq[:, :-1, :]
                dy = yb_seq[:, 1:, :] - yb_seq[:, :-1, :]
                if lam_mono > 0:
                    loss = loss + lam_mono * torch.mean(torch.relu(du) ** 2)
                if lam_smooth > 0:
                    loss = loss + lam_smooth * torch.mean((du - dy) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()) * len(idx)
        sched.step()
        losses.append(tot / n)
        if swan is not None:
            swan.log({f"{prefix}/train_loss": losses[-1]}, step=epoch + 1)
    return model, round(time.perf_counter() - t0, 2), losses


def main():
    """入口：PG-Mamba 387 芯训练与导出。"""
    p = argparse.ArgumentParser(description="Physics-Guided Temporal Mamba (PG-Mamba)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    device = torch.device(
        "cuda" if (args.device == "cuda" or
                   (args.device == "auto" and torch.cuda.is_available()))
        else "cpu"
    )
    swan = None
    if args.swanlab:
        import swanlab
        swanlab.init(
            project=args.swanlab_project,
            experiment_name=f"pgmamba_s{args.seed}_e{args.epochs}",
            config=vars(args),
        )
        swan = swanlab

    cells = load_cells()
    train_names, test_names = split_cells(cells, holdout_dataset=None)
    all_x = np.concatenate([cells[n][0] for n in train_names])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n][1]) - 1 for n in train_names))

    x_np, y_seq_np = build_seq_with_ytraj(
        cells, train_names, feat_mean, feat_std, t_max, args.seq_len
    )
    x_tr = torch.tensor(x_np, device=device)
    y_seq_tr = torch.tensor(y_seq_np, device=device)

    # 1. Pure Mamba 对照（无物理单调与差分约束）
    m_pure, rt_pure, _ = train_variant(
        x_tr, y_seq_tr, args.epochs, args.batch, args.lr,
        lam_traj=0.0, lam_mono=0.0, lam_smooth=0.0,
        seed=args.seed, device=device, swan=swan, prefix="mamba_pure",
    )
    mp_pure, mvr_pure, ds_pure = eval_accuracy_and_monotonicity(
        m_pure, cells, test_names, feat_mean, feat_std, t_max, args.seq_len, device
    )

    # 2. PG-Mamba (时序差分单调 + 退化斜率 + 全轨迹一致性)
    m_pg, rt_pg, _ = train_variant(
        x_tr, y_seq_tr, args.epochs, args.batch, args.lr,
        lam_traj=0.25, lam_mono=2.0, lam_smooth=1.0,
        seed=args.seed, device=device, swan=swan, prefix="pg_mamba",
    )
    mp_pg, mvr_pg, ds_pg = eval_accuracy_and_monotonicity(
        m_pg, cells, test_names, feat_mean, feat_std, t_max, args.seq_len, device
    )

    ckpt_path = REPO_ROOT / "data" / "pg_mamba_soh_387.pt"
    torch.save({
        "state_dict": {k: v.cpu() for k, v in m_pg.state_dict().items()},
        "seq_len": args.seq_len,
        "feat_dim": 16,
        "d_model": 64,
        "n_layers": 2,
        "d_state": 16,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "t_max": t_max,
        "mape_pct": mp_pg,
        "mvr_pct": mvr_pg,
    }, ckpt_path)

    report = {
        "task": "Physics-Guided Temporal Finite-Difference Mamba (PG-Mamba)",
        "Mamba-Pure": {
            "mape_pct": mp_pure,
            "monotonic_violation_rate_pct": mvr_pure,
            "by_dataset": ds_pure,
            "runtime_s": rt_pure,
        },
        "PG-Mamba": {
            "mape_pct": mp_pg,
            "monotonic_violation_rate_pct": mvr_pg,
            "by_dataset": ds_pg,
            "runtime_s": rt_pg,
        },
        "PINN-Mamba-2ndOrder-Ref": {
            "mape_pct": 1.314,
            "runtime_s": 472.71,
            "note": "Reference from results/mamba_seq/report.json",
        },
        "weights": "data/pg_mamba_soh_387.pt",
    }
    out_dir = REPO_ROOT / "results" / "pg_mamba"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    if swan is not None:
        swan.log({
            "eval/pure_mape": mp_pure,
            "eval/pure_mvr_pct": mvr_pure,
            "eval/pure_runtime_s": rt_pure,
            "eval/pg_mamba_mape": mp_pg,
            "eval/pg_mamba_mvr_pct": mvr_pg,
            "eval/pg_mamba_runtime_s": rt_pg,
        })
        swan.finish()


if __name__ == "__main__":
    main()
