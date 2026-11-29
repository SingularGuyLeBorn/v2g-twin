"""补全 B2 387 颗电芯多模型（PG-Mamba / PINN-Mamba / Transformer / MLP-Seq / CNN-1D）序列长度消融 L ∈ {4, 8, 16}。

解决原 `mamba_seq_comparison.png` 右图仅有 PINN-Mamba 一条线的问题，同口径对比全序列模型在不同历史长度 L 下的留出盲测 MAPE。
输出：``results/mamba_seq/seq_len_all_models.json``。
"""

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from scripts.train.train_pg_mamba import (
    build_seq_with_ytraj,
    eval_accuracy_and_monotonicity,
    train_variant,
)
from scripts.train.train_mamba_soh import (
    build_sequence_dataset,
    eval_per_cell,
    make_predict_fn,
    train_seq_baseline,
)
from scripts.train.train_pinn_full import load_cells, split_cells
from v2g.battery.mamba_soh import SeqCNN1D, SeqMLP, SeqTransformer


def main():
    """入口：序列长度 L=4/8/16 消融（Mamba/Transformer/CNN/MLP）。"""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running B2 multi-model seq_len ablation on device={device}", flush=True)

    base_rep = json.loads((REPO_ROOT / "results" / "mamba_seq" / "report.json").read_text(encoding="utf-8"))
    pg_base = json.loads((REPO_ROOT / "results" / "pg_mamba" / "report.json").read_text(encoding="utf-8"))

    cells = load_cells()
    train_names, test_names = split_cells(cells, holdout_dataset=None)
    all_x = np.concatenate([cells[n][0] for n in train_names])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n][1]) - 1 for n in train_names))

    epochs = 20
    batch = 2048
    lr = 1.5e-3
    seed = 0

    out = {
        "PINN-Mamba": {
            "4": base_rep["seq_len_ablation"]["4"]["mape_pct"],
            "8": base_rep["seq_len_ablation"]["8"]["mape_pct"],
            "16": base_rep["seq_len_ablation"]["16"]["mape_pct"],
        },
        "PG-Mamba": {"16": pg_base["PG-Mamba"]["mape_pct"]},
        "Transformer": {"16": base_rep["models"]["Transformer"]["mape_pct"]},
        "MLP-Seq": {"16": base_rep["models"]["MLP-Seq"]["mape_pct"]},
        "CNN-1D": {"16": base_rep["models"]["CNN-1D"]["mape_pct"]},
    }

    for L in (4, 8):
        x_np, y_np, _ = build_sequence_dataset(cells, train_names, feat_mean, feat_std, t_max, L)
        x_tr = torch.tensor(x_np, device=device)
        y_tr = torch.tensor(y_np, device=device)

        for name, ctor in (
            ("Transformer", lambda s: SeqTransformer(s, in_dim=17, d_model=64, nhead=4, n_layers=2)),
            ("MLP-Seq", lambda s: SeqMLP(s, in_dim=17, hidden=128)),
            ("CNN-1D", lambda s: SeqCNN1D(in_dim=17, d_model=64)),
        ):
            m, _ = train_seq_baseline(ctor(L), x_tr, y_tr, epochs, batch, lr, seed, device)
            mp, _, _ = eval_per_cell(make_predict_fn(m, device), cells, test_names, feat_mean, feat_std, t_max, L)
            out[name][str(L)] = mp
            print(f"[{name:12s} L={L:2d}] MAPE={mp:.4f}%", flush=True)

        x_pg, y_pg = build_seq_with_ytraj(cells, train_names, feat_mean, feat_std, t_max, L)
        x_pg_t = torch.tensor(x_pg, device=device)
        y_pg_t = torch.tensor(y_pg, device=device)
        m_pg, rt_pg, _ = train_variant(
            x_pg_t, y_pg_t, epochs, batch, lr,
            lam_traj=0.25, lam_mono=2.0, lam_smooth=1.0,
            seed=seed, device=device,
        )
        mp_pg, mvr_pg, _ = eval_accuracy_and_monotonicity(
            m_pg, cells, test_names, feat_mean, feat_std, t_max, L, device
        )
        out["PG-Mamba"][str(L)] = mp_pg
        print(f"[PG-Mamba     L={L:2d}] MAPE={mp_pg:.4f}% (MVR={mvr_pg:.2f}%, {rt_pg}s)", flush=True)

    payload = {
        "seq_lengths": [4, 8, 16],
        "models": out,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    out_path = REPO_ROOT / "results" / "mamba_seq" / "seq_len_all_models.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {payload['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()
