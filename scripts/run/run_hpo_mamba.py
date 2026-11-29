"""Method-A+B：387 电芯 PG-Mamba 多超参寻优（HPO）+ 平台期逃逸收敛（ReduceLROnPlateau）。

基于真实 387 颗电芯（HUST / MIT / TJU / XJTU）：
- 从标准训练集留出独立验证电芯折（80% sub_train / 20% val），保持标准 ``test_names`` 100% 盲测；
- 取消固定 ``epochs=20`` 预设，改用 ``PlateauEscapeMonitor``（最宽 60 epochs，验证 MAPE 停滞时自动触发
  学习率退火重启逃逸探测，确认真正收敛后停止）；
- 利用 ``AdaptiveHPO`` 搜索 ``(d_model, n_layers, lr, lam_mono, lam_smooth)`` 多种配置。

输出：``results/hpo_mamba/report.json``。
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

from scripts.train.train_pg_mamba import (  # noqa: E402
    build_seq_with_ytraj,
    eval_accuracy_and_monotonicity,
)
from scripts.train.train_pinn_full import load_cells, split_cells  # noqa: E402
from v2g.battery.mamba_soh import MambaSohNet  # noqa: E402
from v2g.algorithms.tuning import AdaptiveHPO, PlateauEscapeConfig, PlateauEscapeMonitor  # noqa: E402


def _train_mamba_adaptive(cells, tr_names, va_names, feat_mean, feat_std, t_max,
                          seq_len, cfg, max_epochs=60, seed=0, device="cuda"):
    """带平台期逃逸的 PG-Mamba 自适应训练。"""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    x_np, y_np = build_seq_with_ytraj(cells, tr_names, feat_mean, feat_std, t_max, seq_len)
    x_tr = torch.tensor(x_np, device=dev)
    y_tr = torch.tensor(y_np, device=dev)

    model = MambaSohNet(
        feat_dim=16,
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        d_state=16,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=1e-4)
    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=8, max_steps=max_epochs, eval_every=2,
        patience_1=3, patience_2=3, min_delta=0.015, max_escapes=2, maximize=False,
    ))
    n = x_tr.size(0)
    batch = 2048
    lam_traj = 0.25
    lam_mono = float(cfg["lam_mono"])
    lam_smooth = float(cfg["lam_smooth"])

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb = x_tr[idx]
            yb = y_tr[idx]
            u_seq = model.forward_sequence(xb)
            loss = torch.mean((u_seq[:, -1, :] - yb[:, -1, :]) ** 2) + lam_traj * torch.mean((u_seq - yb) ** 2)
            du = u_seq[:, 1:, :] - u_seq[:, :-1, :]
            dy = yb[:, 1:, :] - yb[:, :-1, :]
            loss = loss + lam_mono * torch.mean(torch.relu(du) ** 2) + lam_smooth * torch.mean((du - dy) ** 2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        if ep % mon.cfg.eval_every == 0 or ep == max_epochs:
            va_mape, va_mvr, _ = eval_accuracy_and_monotonicity(
                model, cells, va_names, feat_mean, feat_std, t_max, seq_len, dev
            )
            snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            dec = mon.update(ep, va_mape, state=snap)
            if dec.action == "escape":
                for g in opt.param_groups:
                    g["lr"] = max(5e-5, g["lr"] * 0.4)
            elif dec.action == "stop":
                break

    if mon.best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in mon.best_state.items()})
    return model, mon.summary(), dev


def main():
    """入口：PG-Mamba 三集隔离 HPO。"""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--refit-only", action="store_true",
                   help="直接读取已保存的 HPO 最优配置重训并导出 data/mamba_soh_387.pt")
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    t0 = time.perf_counter()
    cells = load_cells()
    train_names, test_names = split_cells(cells, holdout_dataset=None)
    rng = np.random.RandomState(42)
    perm_tr = list(np.array(train_names)[rng.permutation(len(train_names))])
    n_sub = int(0.80 * len(perm_tr))
    sub_tr_names, val_names = perm_tr[:n_sub], perm_tr[n_sub:]

    all_x = np.concatenate([cells[n][0] for n in sub_tr_names])
    feat_mean = all_x.mean(axis=0)
    feat_std = all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n][1]) - 1 for n in train_names))

    out_dir = REPO_ROOT / "results" / "hpo_mamba"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "report.json"

    space = {
        "d_model": ("choice", [48, 64, 96]),
        "n_layers": ("choice", [1, 2]),
        "lr": ("log_uniform", 6e-4, 3e-3),
        "lam_mono": ("log_uniform", 0.5, 4.0),
        "lam_smooth": ("log_uniform", 0.25, 2.0),
    }
    sl = None
    if args.swanlab:
        import swanlab
        sl = swanlab.init(project=args.swanlab_project, experiment_name="hpo_mamba_plateau")

    if args.refit_only and rep_path.exists():
        prev = json.loads(rep_path.read_text(encoding="utf-8"))
        best_cfg = prev["best_hp_config"]
        hpo_res = {
            "best_config": best_cfg,
            "val_score_mean": prev["hpo_val_mape_mean"],
            "val_score_std": prev["hpo_val_mape_std"],
            "trials": None,
            "prev_trials": prev["hpo_trials"],
        }
    else:
        hpo = AdaptiveHPO(space, n_init=4, n_refine=2, seed=7, maximize=False)

        def _eval_trial(cfg, tid):
            _, conv, _ = _train_mamba_adaptive(
                cells, sub_tr_names, val_names, feat_mean, feat_std, t_max,
                args.seq_len, cfg, max_epochs=50, seed=tid, device=args.device,
            )
            if sl is not None:
                sl.log({"hpo_mamba/val_mape": conv["best_score"], "hpo_mamba/best_ep": conv["best_step"]})
            return float(conv["best_score"]), conv

        hpo_res = hpo.search(_eval_trial)
        best_cfg = hpo_res["best_config"]

    model, conv, dev = _train_mamba_adaptive(
        cells, sub_tr_names, val_names, feat_mean, feat_std, t_max,
        args.seq_len, best_cfg, max_epochs=60, seed=99, device=args.device,
    )
    te_mape, te_mvr, te_by_ds = eval_accuracy_and_monotonicity(
        model, cells, test_names, feat_mean, feat_std, t_max, args.seq_len, dev
    )

    ckpt_payload = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "seq_len": args.seq_len,
        "feat_dim": 16,
        "d_model": int(best_cfg["d_model"]),
        "n_layers": int(best_cfg["n_layers"]),
        "d_state": 16,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "t_max": t_max,
        "mape_pct": te_mape,
        "mvr_pct": te_mvr,
        "hpo_cfg": best_cfg,
    }
    for ckpt_name in ("mamba_soh_387.pt", "pg_mamba_soh_387.pt"):
        torch.save(ckpt_payload, REPO_ROOT / "data" / ckpt_name)

    trials_out = hpo_res.get("prev_trials") or [
        {"id": t["trial_id"], "val_mape_pct": round(t["val_score"], 4), "best_ep": t["info"]["best_step"], "escapes": t["info"]["escapes_used"], "stop": t["info"]["stop_reason"], "cfg": t["config"]}
        for t in hpo_res["trials"]
    ]
    report = {
        "n_train_cells": len(sub_tr_names),
        "n_val_cells": len(val_names),
        "n_test_cells": len(test_names),
        "best_hp_config": best_cfg,
        "hpo_val_mape_mean": hpo_res["val_score_mean"],
        "hpo_val_mape_std": hpo_res["val_score_std"],
        "hpo_trials": trials_out,
        "refit_convergence": conv,
        "test_mape_pct": te_mape,
        "test_monotonic_violation_pct": te_mvr,
        "test_by_dataset": te_by_ds,
        "exported_checkpoints": ["data/mamba_soh_387.pt", "data/pg_mamba_soh_387.pt"],
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if sl is not None:
        sl.log({"final_mamba/test_mape_pct": te_mape, "final_mamba/test_mvr_pct": te_mvr})
        sl.finish()
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
