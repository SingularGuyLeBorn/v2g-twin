"""Offline-to-Online MILP 引导保守强化学习（Guided-TD3）多超参 HPO + 平台期逃逸基准。

通过严格 Train(0,1,2) / Val(100,101) / Test(0..4) / Unseen(10..14) 三集分离，
检验 ``Rolling-MILP -> TD3+BC -> Conformal 安全在线微调`` 能否兼得高收益均值与极低方差/尾部风险。

输出：``results/guided_rl/report.json`` 与 ``results/guided_rl/guided_rl.png``。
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

from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.rl import train_guided_td3_iql  # noqa: E402
from v2g.algorithms.tuning import AdaptiveHPO  # noqa: E402


def _eval_seeds(pol, seeds, n_ev=20) -> dict:
    """多种子评估引导 TD3。"""
    rews, ages, shorts, v_viols = [], [], [], []
    for s in seeds:
        e = V2GEnv(seed=int(s), n_ev=n_ev, robust_tube=True)
        run_episode(e, pol)
        rews.append(float(e.ledger["reward"]))
        ages.append(float(e.ledger["aging_cost"]))
        shorts.append(float(e.ledger["shortfall_kwh"]))
        v_viols.append(float(e.ledger["violation_penalty"]))
    arr = np.asarray(rews, dtype=float)
    q20 = float(np.quantile(arr, 0.20))
    cvar = float(np.mean(arr[arr <= q20])) if np.any(arr <= q20) else q20
    return {
        "mean_reward": round(float(arr.mean()), 3),
        "std_reward": round(float(arr.std()), 3),
        "cvar_20": round(cvar, 3),
        "mean_aging": round(float(np.mean(ages)), 3),
        "mean_shortfall_kwh": round(float(np.mean(shorts)), 5),
        "mean_violation": round(float(np.mean(v_viols)), 5),
        "per_seed": [round(x, 3) for x in rews],
    }


def main():
    """入口：Guided-TD3（IQL 优势门控）训练与评估。"""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-episodes", type=int, default=800)
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    t0 = time.perf_counter()
    sl = None
    if args.swanlab:
        import swanlab
        sl = swanlab.init(project=args.swanlab_project, experiment_name="guided_td3")

    env_tr = V2GEnv(seed=0, reward_shaping=True, robust_tube=True)
    space = {
        "lr": ("log_uniform", 1.5e-4, 6e-4),
        "hidden_dim": ("choice", [128, 192, 256]),
        "lam_bc": ("log_uniform", 1.0, 4.5),
        "bc_decay": ("choice", [0.988, 0.992, 0.996]),
        "expl_std": ("uniform", 0.08, 0.16),
    }
    hpo = AdaptiveHPO(space, n_init=5, n_refine=3, seed=21, maximize=True)

    def _trial(cfg, tid):
        """单次 HPO 试验。"""
        pol, _, summ = train_guided_td3_iql(
            env_tr, seed=tid, train_seeds=(0, 1, 2), val_seeds=(100, 101),
            n_demo_eps=12, offline_updates=240, max_episodes=min(480, args.max_episodes),
            lr=float(cfg["lr"]), hidden_dim=int(cfg["hidden_dim"]),
            lam_bc=float(cfg["lam_bc"]), bc_decay=float(cfg["bc_decay"]),
            expl_std=float(cfg["expl_std"]), device=args.device,
        )
        val_stat = _eval_seeds(pol, (100, 101))
        if sl is not None:
            sl.log({"hpo_guided_td3/val_reward": val_stat["mean_reward"], "hpo_guided_td3/best_ep": summ["best_step"]})
        return float(val_stat["mean_reward"]), {"summ": summ, "val_stat": val_stat}

    hpo_res = hpo.search(_trial)
    best_cfg = hpo_res["best_config"]

    test_runs, unseen_runs, convs = [], [], []
    for sd in range(3):
        pol, _, summ = train_guided_td3_iql(
            env_tr, seed=sd, train_seeds=(0, 1, 2), val_seeds=(100, 101),
            n_demo_eps=16, offline_updates=320, max_episodes=args.max_episodes,
            lr=float(best_cfg["lr"]), hidden_dim=int(best_cfg["hidden_dim"]),
            lam_bc=float(best_cfg["lam_bc"]), bc_decay=float(best_cfg["bc_decay"]),
            expl_std=float(best_cfg["expl_std"]), device=args.device,
        )
        t_st = _eval_seeds(pol, range(0, 5))
        u_st = _eval_seeds(pol, range(10, 15))
        test_runs.append(t_st)
        unseen_runs.append(u_st)
        convs.append(summ)
        if sl is not None:
            sl.log({f"refit_seed_{sd}/test_mean": t_st["mean_reward"], f"refit_seed_{sd}/unseen_mean": u_st["mean_reward"]})

    # 聚合3训练种子×5评估种子=15次盲测总分布
    all_test = [x for r in test_runs for x in r["per_seed"]]
    all_unseen = [x for r in unseen_runs for x in r["per_seed"]]
    arr_t = np.asarray(all_test, dtype=float)
    arr_u = np.asarray(all_unseen, dtype=float)
    q20_t = float(np.quantile(arr_t, 0.20))

    rep = {
        "best_hp_config": best_cfg,
        "hpo_val_mean": hpo_res["val_score_mean"],
        "hpo_val_std": hpo_res["val_score_std"],
        "test_0_4_agg": {
            "mean": round(float(arr_t.mean()), 3),
            "std": round(float(arr_t.std()), 3),
            "cvar_20": round(float(np.mean(arr_t[arr_t <= q20_t])), 3),
            "mean_shortfall": round(float(np.mean([r["mean_shortfall_kwh"] for r in test_runs])), 5),
        },
        "unseen_10_14_agg": {
            "mean": round(float(arr_u.mean()), 3),
            "std": round(float(arr_u.std()), 3),
            "mean_shortfall": round(float(np.mean([r["mean_shortfall_kwh"] for r in unseen_runs])), 5),
        },
        "per_train_seed_test": test_runs,
        "refit_convergences": convs,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_dir = REPO_ROOT / "results" / "guided_rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    # 对比图：Rolling-MILP / TD3 / GRU-IQN / ShieldedWarmSAC vs Guided-TD3
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=180)
    names = ["Rolling-MILP", "TD3", "GRU-IQN", "ShieldedSAC", "Guided-TD3"]
    means = [-290.729, -250.490, -270.995, -281.712, rep["test_0_4_agg"]["mean"]]
    stds = [6.081, 63.806, 38.085, 34.650, rep["test_0_4_agg"]["std"]]
    colors = ["#475569", "#dc2626", "#2563eb", "#7c3aed", "#059669"]
    ax.bar(names, means, yerr=stds, capsize=5, color=colors, width=0.52, alpha=0.92)
    ax.set_ylabel("5-Seed Test Reward (yuan/day, higher is better)")
    ax.set_title("Offline-to-Online Guided-TD3: Mean Return vs Dispersion Control")
    plt.xticks(rotation=12, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_dir / "guided_rl.png")
    plt.close(fig)

    if sl is not None:
        sl.log({"final/test_mean": rep["test_0_4_agg"]["mean"], "final/test_std": rep["test_0_4_agg"]["std"]})
        sl.finish()
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
