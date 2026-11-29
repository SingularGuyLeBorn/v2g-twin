"""在 XJTU 24 颗电芯上训练 PINN4SOH 的 F/G 网络。

数据：PINN4SOH 仓库的 XJTU 预处理 CSV（16 个 HI + capacity），
原始文件在 git 外 `C:/WorkFiles/zysx/data_raw/xjtu`。
输出：data/pinn_soh_F.npz（F 权重 + 归一化）、data/pinn_soh_report.json。

运行（需要训练端 torch）：
  .venv/Scripts/python.exe scripts/train_pinn.py
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FEATURE_NAMES = [
    "voltage mean", "voltage std", "voltage kurtosis", "voltage skewness",
    "CC Q", "CC charge time", "voltage slope", "voltage entropy",
    "current mean", "current std", "current kurtosis", "current skewness",
    "CV Q", "CV charge time", "current slope", "current entropy",
]
NOMINAL_CAPACITY_AH = 2.0


class Sin(nn.Module):
    """sine 激活层（PINN4SOH 原文选择，捕捉退化的周期成分）。"""
    def forward(self, x):
        """逐元素 sin。"""
        return torch.sin(x)


def make_f():
    """构建 F 网络（17→60→60→32→32→1，sine 隐层）。"""
    return nn.Sequential(
        nn.Linear(17, 60), Sin(),
        nn.Linear(60, 60), Sin(),
        nn.Linear(60, 32), Sin(),
        nn.Linear(32, 32), Sin(),
        nn.Linear(32, 1),
    )


def make_g():
    """构建 G 动力学残差网络（PINN 物理约束项）。"""
    return nn.Sequential(
        nn.Linear(35, 60), Sin(),
        nn.Linear(60, 60), Sin(),
        nn.Linear(60, 1),
    )


def load_cells(raw_dir):
    """读取 XJTU 24 芯预处理 CSV。"""
    cells = {}
    for path in sorted(raw_dir.glob("*_battery-*.csv")):
        features, caps = [], []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                features.append([float(row[name]) for name in FEATURE_NAMES])
                caps.append(float(row["capacity"]))
        if len(caps) < 50:
            continue
        features = np.asarray(features, dtype=np.float64)
        # 恒流段的峰度/熵会出现 inf；用该列有限值的中位数替换。
        for j in range(features.shape[1]):
            col = features[:, j]
            finite = np.isfinite(col)
            median = float(np.median(col[finite])) if finite.any() else 0.0
            col[~finite] = median
        cells[path.stem] = (
            features,
            np.asarray(caps, dtype=np.float64) / NOMINAL_CAPACITY_AH,
        )
    return cells


def build_arrays(cells, names, feat_mean, feat_std, t_max):
    """组装特征矩阵与 SOH 标签。"""
    xs, ts, ys = [], [], []
    for name in names:
        x, y = cells[name]
        cycles = np.arange(len(y), dtype=np.float64)
        xs.append((x - feat_mean) / feat_std)
        ts.append(np.clip(cycles / t_max, 0.0, 1.2))
        ys.append(y)
    return (
        torch.tensor(np.concatenate(xs), dtype=torch.float32),
        torch.tensor(np.concatenate(ts).reshape(-1, 1), dtype=torch.float32),
        torch.tensor(np.concatenate(ys).reshape(-1, 1), dtype=torch.float32),
    )


def train_pinn(F, G, x, t, y, epochs, batch, lr, alpha, beta, seed):
    """训练 PINN（数据项 + 单调/PDE 物理正则）。"""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(list(F.parameters()) + list(G.parameters()), lr=lr)
    n = x.shape[0]
    losses = []
    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            xb = x[idx].clone().requires_grad_(True)
            tb = t[idx].clone().requires_grad_(True)
            yb = y[idx]
            u = F(torch.cat([xb, tb], dim=1))
            ones = torch.ones_like(u)
            du_dt = torch.autograd.grad(
                u, tb, grad_outputs=ones, create_graph=True, retain_graph=True
            )[0]
            du_dx = torch.autograd.grad(
                u, xb, grad_outputs=ones, create_graph=True
            )[0]
            g = G(torch.cat([tb, xb, u, du_dt, du_dx], dim=1))
            loss_data = torch.mean((u - yb) ** 2)
            loss_pde = torch.mean((du_dt - g) ** 2)
            loss_mono = torch.mean(torch.relu(du_dt) ** 2)
            loss = loss_data + alpha * loss_pde + beta * loss_mono
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(F.parameters()) + list(G.parameters()), 1.0
            )
            opt.step()
            epoch_loss += float(loss.item()) * len(idx)
        losses.append(epoch_loss / n)
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print("epoch %d loss %.6e" % (epoch + 1, losses[-1]))
    return losses


def train_mlp(model, x, t, y, epochs, batch, lr, seed):
    """训练纯数据 MLP 对照。"""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    for epoch in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            pred = model(torch.cat([x[idx], t[idx]], dim=1))
            loss = torch.mean((pred - y[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def predict_cells(F, cells, names, feat_mean, feat_std, t_max):
    F.eval()
    per_cell = {}
    errors = []
    with torch.no_grad():
        for name in names:
            x, y = cells[name]
            cycles = np.arange(len(y), dtype=np.float64)
            xn = (x - feat_mean) / feat_std
            tn = np.clip(cycles / t_max, 0.0, 1.2).reshape(-1, 1)
            pred = F(torch.tensor(
                np.concatenate([xn, tn], axis=1), dtype=torch.float32
            )).numpy().ravel()
            mape = 100.0 * np.mean(np.abs(pred - y) / y)
            per_cell[name] = round(float(mape), 4)
            errors.append(np.abs(pred - y) / y)
    return 100.0 * float(np.mean(np.concatenate(errors))), per_cell


def predict_linear(coef, cells, names, feat_mean, feat_std, t_max):
    per_cell = {}
    errors = []
    for name in names:
        x, y = cells[name]
        cycles = np.arange(len(y), dtype=np.float64)
        xn = (x - feat_mean) / feat_std
        tn = np.clip(cycles / t_max, 0.0, 1.2).reshape(-1, 1)
        pred = (np.concatenate([xn, tn], axis=1) @ coef).ravel()
        per_cell[name] = round(float(100.0 * np.mean(np.abs(pred - y) / y)), 4)
        errors.append(np.abs(pred - y) / y)
    return 100.0 * float(np.mean(np.concatenate(errors))), per_cell


def main():
    """入口：训练 F/G 并导出 npz 权重。"""
    parser = argparse.ArgumentParser(description="PINN4SOH on XJTU cells")
    parser.add_argument(
        "--raw-dir",
        default=str(Path(__file__).resolve().parent.parent.parent.parent / "data_raw" / "xjtu"),
    )
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent.parent / "data"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(4)
    cells = load_cells(Path(args.raw_dir))
    names = sorted(cells)
    if len(names) < 8:
        raise SystemExit("电芯数量不足")
    test_names = names[::4]
    train_names = [n for n in names if n not in test_names]

    x_train_all = np.concatenate([cells[n][0] for n in train_names])
    feat_mean = x_train_all.mean(axis=0)
    feat_std = x_train_all.std(axis=0) + 1e-8
    t_max = max(len(cells[n][1]) - 1 for n in names)

    x, t, y = build_arrays(cells, train_names, feat_mean, feat_std, t_max)
    print("train cells", len(train_names), "test cells", len(test_names), "rows", len(x))

    F, G = make_f(), make_g()
    losses = train_pinn(F, G, x, t, y, args.epochs, args.batch, args.lr,
                        args.alpha, args.beta, args.seed)
    pinn_mape, pinn_per_cell = predict_cells(F, cells, test_names,
                                             feat_mean, feat_std, t_max)

    mlp = make_f()
    train_mlp(mlp, x, t, y, args.epochs, args.batch, args.lr, args.seed)
    mlp_mape, mlp_per_cell = predict_cells(mlp, cells, test_names,
                                           feat_mean, feat_std, t_max)

    design = np.concatenate([x.numpy(), t.numpy()], axis=1)
    coef = np.linalg.lstsq(design, y.numpy(), rcond=None)[0]
    linear_mape, linear_per_cell = predict_linear(
        coef, cells, test_names, feat_mean, feat_std, t_max
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = F.state_dict()
    arrays = {}
    for name, key in [("w0", "0.weight"), ("b0", "0.bias"),
                      ("w1", "2.weight"), ("b1", "2.bias"),
                      ("w2", "4.weight"), ("b2", "4.bias"),
                      ("w3", "6.weight"), ("b3", "6.bias"),
                      ("w4", "8.weight"), ("b4", "8.bias")]:
        arrays[name] = state[key].detach().numpy()
    arrays["feat_mean"] = feat_mean
    arrays["feat_std"] = feat_std
    arrays["t_max"] = np.array([t_max])

    # 保存 5 条训练参考输出，供 NumPy 推理测试对账（测试端不需要 torch）。
    ref_name = test_names[0]
    ref_x, _ = cells[ref_name]
    ref_idx = np.arange(min(5, len(ref_x)))
    ref_t = np.clip(ref_idx / t_max, 0.0, 1.2).reshape(-1, 1)
    F.eval()
    with torch.no_grad():
        ref_pred = F(torch.tensor(
            np.concatenate([
                (ref_x[ref_idx] - feat_mean) / feat_std, ref_t
            ], axis=1), dtype=torch.float32
        )).numpy().ravel()
    arrays["ref_features"] = ref_x[ref_idx]
    arrays["ref_cycle"] = ref_idx.astype(np.float64)
    arrays["ref_pred"] = ref_pred
    np.savez(out_dir / "pinn_soh_F.npz", **arrays)

    report = {
        "dataset": "XJTU 24 cells (PINN4SOH preprocessed CSV)",
        "train_cells": train_names,
        "test_cells": test_names,
        "rows_train": int(len(x)),
        "epochs": args.epochs,
        "alpha": args.alpha,
        "beta": args.beta,
        "seed": args.seed,
        "pinn_mape": round(float(pinn_mape), 6),
        "mlp_mape": round(float(mlp_mape), 6),
        "linear_mape": round(float(linear_mape), 6),
        "pinn_per_cell": pinn_per_cell,
        "mlp_per_cell": mlp_per_cell,
        "linear_per_cell": linear_per_cell,
        "final_loss": round(float(losses[-1]), 8),
        "torch": torch.__version__,
    }
    with open(out_dir / "pinn_soh_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: report[k] for k in
                      ["pinn_mape", "mlp_mape", "linear_mape", "final_loss"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
