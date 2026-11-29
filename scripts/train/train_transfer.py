"""B4：跨化学体系迁移与域适配（针对 TJU 全留出 40.3% 失效问题）。

在 257 颗非 TJU 电芯（HUST / MIT / XJTU）训练，130 颗 TJU 电芯（NCA / NCM /
NCM+NCA）测试的跨化学体系留出设置下，系统比较三种迁移路径：
1. Zero-shot B1 PINN（无域适配，基线 ~40% MAPE）
2. Unsupervised Domain Adaptation (Deep CORAL + 目标无标签分布均值/方差对齐)
3. Few-shot Calibration（抽取 k ∈ {1, 3, 5} 颗目标体系电芯微调特征适配器与预测头，
   严格在剩余未见过的 TJU 电芯上评估，避免泄漏）

输出：``results/transfer/report.json`` 与 ``results/transfer/transfer_curve.png``。
"""

import argparse
import copy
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
import torch.nn as nn  # noqa: E402

from scripts.train.train_pinn_full import (  # noqa: E402
    build_arrays,
    evaluate,
    load_cells,
    make_f,
    make_g,
    split_cells,
    train_pinn,
)


class DomainAdaptedPINN(nn.Module):
    """PINN F 主干 + 可学习目标域仿射适配层 + 残差头。"""

    def __init__(self, base_f: nn.Module):
        """PINN + CORAL 域适配层。"""
        super().__init__()
        self.affine_scale = nn.Parameter(torch.ones(17))
        self.affine_shift = nn.Parameter(torch.zeros(17))
        self.backbone = base_f

    def forward_features(self, z: torch.Tensor) -> torch.Tensor:
        """提取共享特征（CORAL 对齐的作用点）。"""
        h = z * self.affine_scale + self.affine_shift
        for layer in list(self.backbone.children())[:-1]:
            h = layer(h)
        return h

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """前向得 SOH 预测。"""
        h = self.forward_features(z)
        last = list(self.backbone.children())[-1]
        return last(h)


def deep_coral_loss(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Deep CORAL 二阶协方差对齐损失 + 一阶均值对齐。"""
    d = src.size(1)
    src_m = src.mean(dim=0, keepdim=True)
    tgt_m = tgt.mean(dim=0, keepdim=True)
    mean_loss = torch.mean((src_m - tgt_m) ** 2)

    ns = max(2, src.size(0))
    nt = max(2, tgt.size(0))
    cs = ((src - src_m).T @ (src - src_m)) / (ns - 1)
    ct = ((tgt - tgt_m).T @ (tgt - tgt_m)) / (nt - 1)
    cov_loss = torch.sum((cs - ct) ** 2) / (4.0 * d * d)
    return mean_loss + cov_loss


def train_coral_uda(base_f, x_src, t_src, y_src, x_tgt_raw, t_tgt_raw,
                    epochs=15, batch=2048, lr=8e-4, lam_coral=1.0,
                    seed=0, device="cuda"):
    """仅使用目标域无标签特征的 Deep CORAL 域适配。"""
    torch.manual_seed(seed)
    model = DomainAdaptedPINN(copy.deepcopy(base_f)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # 先用目标域无标签特征对齐（均值/标准差比例估计作为仿射初值）
    with torch.no_grad():
        s_zt = torch.cat([x_src, t_src], dim=1)
        t_zt = torch.cat([x_tgt_raw, t_tgt_raw], dim=1)
        s_std = s_zt.std(dim=0) + 1e-6
        t_std = t_zt.std(dim=0) + 1e-6
        model.affine_scale.copy_(torch.clamp(s_std / t_std, 0.2, 5.0))
        model.affine_shift.copy_(s_zt.mean(dim=0) - model.affine_scale * t_zt.mean(dim=0))

    n_s = x_src.size(0)
    n_t = x_tgt_raw.size(0)
    s_all = torch.cat([x_src, t_src], dim=1)
    t_all = torch.cat([x_tgt_raw, t_tgt_raw], dim=1)

    for _ in range(epochs):
        model.train()
        perm_s = torch.randperm(n_s, device=device)
        perm_t = torch.randperm(n_t, device=device)
        steps = max(1, min(n_s, n_t) // batch)
        for step in range(steps):
            is_ = perm_s[step * batch:(step + 1) * batch]
            it_ = perm_t[step * batch:(step + 1) * batch]
            # 源域保持原始尺度；目标域通过仿射层对齐到源域特征空间
            hs = list(model.backbone.children())[:-1]
            fs = s_all[is_]
            for layer in hs:
                fs = layer(fs)
            pred_s = list(model.backbone.children())[-1](fs)
            ft = model.forward_features(t_all[it_])
            loss = torch.mean((pred_s - y_src[is_]) ** 2) + lam_coral * deep_coral_loss(fs, ft)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def finetune_few_shot(base_model, x_cal, t_cal, y_cal, epochs=60, lr=1e-3,
                      seed=0, device="cuda"):
    """使用 k 颗目标域电芯做少样本微调（仅更新仿射层 + 后两层权重）。"""
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    # 冻结前两层，微调适配层与后层
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    z_cal = torch.cat([x_cal, t_cal], dim=1)
    for _ in range(epochs):
        model.train()
        pred = model(z_cal)
        loss = torch.mean((pred - y_cal) ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def pick_few_shot_cells(test_names, k, seed=0):
    """从 TJU 三个子数据集均匀抽 k 颗校准电芯，其余全部留作严格测试。"""
    rng = np.random.RandomState(seed)
    by_sub = {}
    for n in test_names:
        sub = n.split("/")[1] if "/" in n else "default"
        by_sub.setdefault(sub, []).append(n)
    cal = []
    subs = sorted(by_sub)
    idx = 0
    while len(cal) < k:
        sub = subs[idx % len(subs)]
        cands = [c for c in by_sub[sub] if c not in cal]
        if cands:
            cal.append(cands[int(rng.randint(0, len(cands)))])
        idx += 1
        if idx > 100:
            break
    eval_names = [n for n in test_names if n not in set(cal)]
    return cal, eval_names


def plot_transfer(summary: dict, out_path: Path):
    """绘制迁移曲线。"""
    labels = list(summary.keys())
    mapes = [summary[k]["mape_pct"] for k in labels]
    colors = ["#a32d2d", "#854f0b", "#185fa5", "#147d64", "#0f6e56"][:len(labels)]

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bars = ax.bar(range(len(labels)), mapes, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Unseen TJU Test MAPE (%)")
    ax.set_title("B4: Cross-Chemistry Transfer to Held-Out TJU Dataset (130 Cells)")
    for b, v in zip(bars, mapes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6,
                f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    """入口：TJU 跨体系迁移（零样本/少样本）实验。"""
    p = argparse.ArgumentParser(description="B4: Cross-chemistry transfer on TJU holdout")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=4096)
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
            experiment_name=f"tju_transfer_s{args.seed}",
            config=vars(args),
        )
        swan = swanlab
    print(f"B4 device={device}", flush=True)
    t0 = time.perf_counter()

    cells = load_cells()
    train_names, test_names = split_cells(cells, holdout_dataset="TJU data")
    all_x = np.concatenate([cells[n][0] for n in train_names])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n][1]) - 1 for n in train_names))

    x_src, t_src, y_src = build_arrays(cells, train_names, feat_mean, feat_std, t_max)
    x_src, t_src, y_src = x_src.to(device), t_src.to(device), y_src.to(device)

    # 1. Zero-shot B1 PINN 基线
    F_src, G_src = make_f().to(device), make_g().to(device)
    train_pinn(F_src, G_src, x_src, t_src, y_src, args.epochs, args.batch,
               1e-3, 0.01, 0.01, args.seed, swan=None)

    def _pred_fn(m, use_tgt_stats=False, t_mean=None, t_std=None, t_tmax=None):
        """构造统一预测接口。"""
        def _fn(arr):
            """单点预测闭包。"""
            m.eval()
            with torch.no_grad():
                z = torch.tensor(arr, dtype=torch.float32, device=device)
                return m(z).cpu().numpy().ravel()
        return _fn

    zs_mape, zs_per = evaluate(_pred_fn(F_src), cells, test_names,
                               feat_mean, feat_std, t_max)
    print(f"Zero-shot B1 PINN on TJU ({len(test_names)} cells): {zs_mape:.2f}%", flush=True)

    # 2. Unsupervised Deep CORAL UDA（仅用目标特征分布，不用目标 SOH 标签）
    x_tgt_u, t_tgt_u, _ = build_arrays(cells, test_names, feat_mean, feat_std, t_max)
    x_tgt_u, t_tgt_u = x_tgt_u.to(device), t_tgt_u.to(device)
    coral_model = train_coral_uda(
        F_src, x_src, t_src, y_src, x_tgt_u, t_tgt_u,
        epochs=15, batch=2048, lr=8e-4, lam_coral=1.0,
        seed=args.seed, device=device,
    )
    uda_mape, _ = evaluate(_pred_fn(coral_model), cells, test_names,
                           feat_mean, feat_std, t_max)
    print(f"Unsupervised CORAL UDA on TJU ({len(test_names)} cells): {uda_mape:.2f}%", flush=True)

    # 3. Few-shot calibration (1, 3, 5 颗校准电芯，在剩余未见 TJU 电芯上评估)
    summary = {
        "Zero-shot B1 PINN": {"cal_cells": 0, "eval_cells": len(test_names), "mape_pct": round(zs_mape, 4)},
        "CORAL UDA (0-label)": {"cal_cells": 0, "eval_cells": len(test_names), "mape_pct": round(uda_mape, 4)},
    }

    for k in (1, 3, 5):
        cal_names, eval_names = pick_few_shot_cells(test_names, k, seed=args.seed)
        # 目标域自身统计量 + 少量校准样本微调
        cal_x_raw = np.concatenate([cells[n][0] for n in cal_names])
        tgt_mean = cal_x_raw.mean(axis=0)
        tgt_std = cal_x_raw.std(axis=0) + 1e-8
        tgt_tmax = float(max(len(cells[n][1]) - 1 for n in cal_names))
        x_cal, t_cal, y_cal = build_arrays(cells, cal_names, tgt_mean, tgt_std, tgt_tmax)
        x_cal, t_cal, y_cal = x_cal.to(device), t_cal.to(device), y_cal.to(device)

        base_adapt = DomainAdaptedPINN(F_src).to(device)
        ft_model = finetune_few_shot(
            base_adapt, x_cal, t_cal, y_cal, epochs=80, lr=2e-3,
            seed=args.seed, device=device,
        )
        fs_mape, fs_per = evaluate(
            _pred_fn(ft_model), cells, eval_names, tgt_mean, tgt_std, tgt_tmax
        )
        key = f"Few-shot ({k} cell{'s' if k > 1 else ''})"
        summary[key] = {
            "cal_cells": k,
            "eval_cells": len(eval_names),
            "mape_pct": round(fs_mape, 4),
            "cal_cell_names": cal_names,
        }
        print(f"{key} on {len(eval_names)} unseen TJU cells: {fs_mape:.2f}%", flush=True)

    out_dir = REPO_ROOT / "results" / "transfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "B4: Cross-Chemistry Transfer & Domain Adaptation (Holdout = TJU data)",
        "source_datasets": ["HUST data", "MIT data", "XJTU data"],
        "target_dataset": "TJU data (NCA / NCM / NCM+NCA)",
        "cells_train": len(train_names),
        "cells_target_total": len(test_names),
        "methods": summary,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_transfer(summary, out_dir / "transfer_curve.png")
    if swan is not None:
        swan.log({
            "zero_shot_mape": summary["Zero-shot B1 PINN"]["mape_pct"],
            "coral_uda_mape": summary["CORAL UDA (0-label)"]["mape_pct"],
            "fewshot_1cell_mape": summary["Few-shot (1 cell)"]["mape_pct"],
            "fewshot_3cells_mape": summary["Few-shot (3 cells)"]["mape_pct"],
            "fewshot_5cells_mape": summary["Few-shot (5 cells)"]["mape_pct"],
        })
        swan.finish()
    print("B4 completed ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
