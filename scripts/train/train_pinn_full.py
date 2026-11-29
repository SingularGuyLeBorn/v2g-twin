"""在 Nature Communications 2024 PINN4SOH 全量数据（387 颗电芯）上训练 F/G 网络。

与 scripts/train_pinn.py 的区别：
- 读取 data/nature2024/data 下 HUST / MIT / TJU / XJTU 四套数据；
- 按数据集额定容量归一化 SOH（HUST/MIT 1.1 Ah，TJU 3.0 Ah，XJTU 2.0 Ah），
  原脚本写死 2.0 Ah，只能吃 XJTU 子集；
- 按电芯划分、按数据集分层留出，避免同电芯循环泄漏；
- 输出 data/pinn_soh_F_387.npz（格式兼容 v2g/pinn.py）与
  results/pinn_full/report.json，不覆盖 baseline 的 24 电芯权重。

运行（需要训练端 torch）：
  .venv/Scripts/python.exe scripts/train_pinn_full.py --epochs 15
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = REPO_ROOT / "data" / "nature2024" / "data"

FEATURE_NAMES = [
    "voltage mean", "voltage std", "voltage kurtosis", "voltage skewness",
    "CC Q", "CC charge time", "voltage slope", "voltage entropy",
    "current mean", "current std", "current kurtosis", "current skewness",
    "CV Q", "CV charge time", "current slope", "current entropy",
]
NOMINAL_AH = {
    "HUST data": 1.1,
    "MIT data": 1.1,
    "TJU data": 3.0,
    "XJTU data": 2.0,
}


class Sin(nn.Module):
    """sine 激活层。"""
    def forward(self, x):
        """逐元素 sin。"""
        return torch.sin(x)


def make_f():
    """构建 F 网络。"""
    return nn.Sequential(
        nn.Linear(17, 60), Sin(),
        nn.Linear(60, 60), Sin(),
        nn.Linear(60, 32), Sin(),
        nn.Linear(32, 32), Sin(),
        nn.Linear(32, 1),
    )


def make_g():
    """构建 G 动力学网络。"""
    return nn.Sequential(
        nn.Linear(35, 60), Sin(),
        nn.Linear(60, 60), Sin(),
        nn.Linear(60, 1),
    )


def load_cells(max_cycles=None):
    """读取 387 芯全量数据（XJTU/MIT/HUST/TJU）。"""
    cells = {}
    for dirpath, _, files in os.walk(DATA_ROOT):
        for fn in sorted(files):
            if not fn.lower().endswith(".csv"):
                continue
            path = Path(dirpath) / fn
            rel = path.relative_to(DATA_ROOT)
            dataset = rel.parts[0]
            if dataset not in NOMINAL_AH:
                continue
            name = str(rel.with_suffix("")).replace("\\", "/")
            x, caps = [], []
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    try:
                        x.append([float(row[k]) for k in FEATURE_NAMES])
                        caps.append(float(row["capacity"]))
                    except (ValueError, KeyError):
                        continue
            if len(caps) < 20:
                continue
            x = np.asarray(x, dtype=np.float64)
            # 与 baseline 一致：非有限值用该列有限值中位数替换。
            for j in range(x.shape[1]):
                col = x[:, j]
                finite = np.isfinite(col)
                median = float(np.median(col[finite])) if finite.any() else 0.0
                col[~finite] = median
            caps = np.asarray(caps, dtype=np.float64)
            if max_cycles is not None:
                x, caps = x[:max_cycles], caps[:max_cycles]
            cells[name] = (x, caps / NOMINAL_AH[dataset], dataset)
    return cells


def split_cells(cells, holdout_dataset=None):
    """按电芯分层划分 Train/Val/Test（防泄漏）。"""
    if holdout_dataset:
        test = sorted(n for n, (_, _, ds) in cells.items() if ds == holdout_dataset)
        train = sorted(n for n in cells if n not in set(test))
        return train, test
    test, train, by_ds = [], [], {}
    for name, (_, _, ds) in cells.items():
        by_ds.setdefault(ds, []).append(name)
    for ds in sorted(by_ds):
        for i, name in enumerate(sorted(by_ds[ds])):
            (test if i % 5 == 0 else train).append(name)
    return sorted(train), sorted(test)


def build_arrays(cells, names, feat_mean, feat_std, t_max):
    """组装全量特征/标签数组。"""
    xs, ts, ys = [], [], []
    for name in names:
        x, y, _ = cells[name]
        cycles = np.arange(len(y), dtype=np.float64)
        xs.append((x - feat_mean) / feat_std)
        ts.append(np.clip(cycles / t_max, 0.0, 1.2))
        ys.append(y)
    return (
        torch.tensor(np.concatenate(xs), dtype=torch.float32),
        torch.tensor(np.concatenate(ts).reshape(-1, 1), dtype=torch.float32),
        torch.tensor(np.concatenate(ys).reshape(-1, 1), dtype=torch.float32),
    )


def train_pinn(F, G, x, t, y, epochs, batch, lr, alpha, beta, seed, swan=None):
    """全量 PINN 训练循环。"""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(list(F.parameters()) + list(G.parameters()), lr=lr)
    n = x.shape[0]
    losses = []
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            xb = x[idx].clone().requires_grad_(True)
            tb = t[idx].clone().requires_grad_(True)
            yb = y[idx]
            u = F(torch.cat([xb, tb], dim=1))
            ones = torch.ones_like(u)
            du_dt = torch.autograd.grad(u, tb, grad_outputs=ones,
                                        create_graph=True, retain_graph=True)[0]
            du_dx = torch.autograd.grad(u, xb, grad_outputs=ones,
                                        retain_graph=True)[0]
            g = G(torch.cat([tb, xb, u, du_dt, du_dx], dim=1))
            loss = (torch.mean((u - yb) ** 2)
                    + alpha * torch.mean((du_dt - g) ** 2)
                    + beta * torch.mean(torch.relu(du_dt) ** 2))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(F.parameters()) + list(G.parameters()), 1.0)
            opt.step()
            total += float(loss.item()) * len(idx)
        losses.append(total / n)
        print("epoch %d/%d loss %.6e" % (epoch + 1, epochs, losses[-1]), flush=True)
        if swan is not None:
            swan.log({"train_loss": losses[-1]}, step=epoch + 1)
    return losses


def train_mlp(model, x, t, y, epochs, batch, lr, seed):
    """MLP 对照训练。"""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(x.shape[0])
        for start in range(0, x.shape[0], batch):
            idx = perm[start:start + batch]
            pred = model(torch.cat([x[idx], t[idx]], dim=1))
            loss = torch.mean((pred - y[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def evaluate(predict, cells, names, feat_mean, feat_std, t_max):
    per_cell, all_err = {}, []
    for name in names:
        x, y, _ = cells[name]
        cycles = np.arange(len(y), dtype=np.float64)
        xn = (x - feat_mean) / feat_std
        tn = np.clip(cycles / t_max, 0.0, 1.2).reshape(-1, 1)
        pred = predict(np.concatenate([xn, tn], axis=1))
        err = np.abs(pred - y) / np.maximum(y, 1e-6)
        per_cell[name] = round(float(100.0 * np.mean(err)), 4)
        all_err.append(err)
    return 100.0 * float(np.mean(np.concatenate(all_err))), per_cell


def main():
    """入口：387 芯全量训练与跨体系留出评估。"""
    p = argparse.ArgumentParser(description="PINN4SOH on 387 Nature cells")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=None,
                   help="默认 GPU 4096 / CPU 512")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--max-cycles", type=int, default=None,
                   help="每颗电芯最多取前 N 个循环，留空表示全部")
    p.add_argument("--holdout-dataset", default=None,
                   help="留出一个数据集做跨化学体系测试，如 'TJU data'")
    p.add_argument("--swanlab", action="store_true",
                   help="用 SwanLab 记录实验（需要先 swanlab login）")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("未检测到可用 CUDA GPU")
    device = torch.device("cuda" if (
        args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    batch = args.batch or (4096 if device.type == "cuda" else 512)
    print("device: %s  batch: %d  gpu: %s" % (
        device, batch,
        torch.cuda.get_device_name(0) if device.type == "cuda" else "-"),
        flush=True)

    swan = None
    if args.swanlab:
        import swanlab
        tag = (args.holdout_dataset or "stratified").replace(" ", "")
        swanlab.init(
            project=args.swanlab_project,
            experiment_name="pinn387_%s_s%d_e%d" % (tag, args.seed, args.epochs),
            config={
                "epochs": args.epochs, "batch": batch, "lr": args.lr,
                "alpha": args.alpha, "beta": args.beta, "seed": args.seed,
                "device": str(device), "holdout": args.holdout_dataset,
                "cells_train_expected": 309,
            },
        )
        swan = swanlab

    t0 = time.perf_counter()
    cells = load_cells(args.max_cycles)
    train_names, test_names = split_cells(cells, args.holdout_dataset)
    print("cells: train=%d test=%d (total %d)" %
          (len(train_names), len(test_names), len(cells)), flush=True)

    all_x = np.concatenate([cells[n][0] for n in train_names])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = max(len(cells[n][1]) - 1 for n in train_names)
    print("train rows: %d  t_max: %d" %
          (sum(len(cells[n][1]) for n in train_names), t_max), flush=True)

    x, t, y = build_arrays(cells, train_names, feat_mean, feat_std, t_max)
    x, t, y = x.to(device), t.to(device), y.to(device)

    F, G = make_f().to(device), make_g().to(device)
    losses = train_pinn(F, G, x, t, y, args.epochs, batch,
                        args.lr, args.alpha, args.beta, args.seed, swan)

    def pinn_predict(arr):
        F.eval()
        with torch.no_grad():
            z = F(torch.tensor(arr, dtype=torch.float32, device=device))
            return z.cpu().numpy().ravel()

    pinn_mape, pinn_per = evaluate(pinn_predict, cells, test_names,
                                   feat_mean, feat_std, t_max)

    mlp = make_f().to(device)
    train_mlp(mlp, x, t, y, args.epochs, batch, args.lr, args.seed)

    def mlp_predict(arr):
        mlp.eval()
        with torch.no_grad():
            z = mlp(torch.tensor(arr, dtype=torch.float32, device=device))
            return z.cpu().numpy().ravel()

    mlp_mape, mlp_per = evaluate(mlp_predict, cells, test_names,
                                 feat_mean, feat_std, t_max)

    design = np.concatenate([x.cpu().numpy(), t.cpu().numpy()], axis=1)
    coef = np.linalg.lstsq(design, y.cpu().numpy(), rcond=None)[0]

    def linear_predict(arr):
        return (arr @ coef).ravel()

    linear_mape, linear_per = evaluate(linear_predict, cells, test_names,
                                       feat_mean, feat_std, t_max)

    by_ds = {}
    for name in test_names:
        by_ds.setdefault(cells[name][2], []).append(pinn_per[name])
    ds_mape = {ds: round(float(np.mean(v)), 4) for ds, v in by_ds.items()}

    # 导出与 v2g/pinn.py 兼容的 F 权重。
    state = F.state_dict()
    arrays = {}
    for idx, key in enumerate(["0.weight", "2.weight", "4.weight",
                               "6.weight", "8.weight"]):
        arrays["w%d" % idx] = state[key].detach().cpu().numpy()
    for idx, key in enumerate(["0.bias", "2.bias", "4.bias",
                               "6.bias", "8.bias"]):
        arrays["b%d" % idx] = state[key].detach().cpu().numpy()
    arrays["feat_mean"] = feat_mean
    arrays["feat_std"] = feat_std
    arrays["t_max"] = np.array([t_max])
    ref_name = test_names[0]
    ref_x, _, _ = cells[ref_name]
    ref_idx = np.arange(min(5, len(ref_x)))
    ref_arr = np.concatenate([
        (ref_x[ref_idx] - feat_mean) / feat_std,
        np.clip(ref_idx / t_max, 0.0, 1.2).reshape(-1, 1),
    ], axis=1)
    arrays["ref_features"] = ref_x[ref_idx]
    arrays["ref_cycle"] = ref_idx.astype(np.float64)
    arrays["ref_pred"] = pinn_predict(ref_arr)

    out_npz = REPO_ROOT / "data" / "pinn_soh_F_387.npz"
    np.savez(out_npz, **arrays)

    report = {
        "dataset": "Nature Commun. 2024 PINN4SOH, 387 cells (HUST/MIT/TJU/XJTU)",
        "nominal_capacity_ah": NOMINAL_AH,
        "cells_train": len(train_names),
        "cells_test": len(test_names),
        "rows_train": int(len(x)),
        "holdout_dataset": args.holdout_dataset,
        "max_cycles": args.max_cycles,
        "epochs": args.epochs,
        "batch": batch,
        "device": str(device),
        "lr": args.lr,
        "alpha": args.alpha,
        "beta": args.beta,
        "seed": args.seed,
        "t_max": t_max,
        "pinn_mape": round(float(pinn_mape), 6),
        "mlp_mape": round(float(mlp_mape), 6),
        "linear_mape": round(float(linear_mape), 6),
        "pinn_mape_by_dataset": ds_mape,
        "final_loss": round(float(losses[-1]), 8),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "torch": torch.__version__,
        "pinn_per_cell": pinn_per,
        "weights": str(out_npz.relative_to(REPO_ROOT)),
    }
    out_json = REPO_ROOT / "results" / "pinn_full" / "report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ["cells_train", "cells_test", "rows_train", "pinn_mape",
                       "mlp_mape", "linear_mape", "pinn_mape_by_dataset",
                       "runtime_s"]}, ensure_ascii=False, indent=2), flush=True)

    if swan is not None:
        metrics = {
            "pinn_mape": report["pinn_mape"],
            "mlp_mape": report["mlp_mape"],
            "linear_mape": report["linear_mape"],
            "runtime_s": report["runtime_s"],
        }
        for ds, v in ds_mape.items():
            metrics["mape_" + ds.replace(" ", "_").lower()] = v
        swan.log(metrics)
        swan.finish()


if __name__ == "__main__":
    main()
