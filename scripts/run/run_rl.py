"""G3：主流深度强化学习家族充分收敛多训练种子评测脚本（500 回合 × 3 训练种子 × 5 测试种子）。

特性：
1. 训练期启用 ``V2GEnv(..., reward_shaping=True)``（PBRS 势能塑形 + 负荷平滑）；
2. 评测期严格在无塑形真实 ``V2GEnv(reward_shaping=False)`` 上以 5 个测试种子验证；
3. 支持多种子统计（均值 ± std、CVaR₀.₂、老化成本、缺口），并自动上传至 SwanLab。

输出：``results/rl/report.json`` 与 ``results/rl/rl_comparison.png``。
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
from v2g.problem.rollout import cvar, run_episode
from v2g.experiments import summary_row  # noqa: E402
from v2g.algorithms.rl import (  # noqa: E402
    train_ddpg,
    train_hrl,
    train_ppo,
    train_qrdqn,
    train_sac_full,
    train_shielded_warm_sac,
    train_td3,
)


def main():
    """入口：RL 家族基线对比（固定预算）。"""
    p = argparse.ArgumentParser(description="G3: Converged Multi-Seed DRL Suite on GPU")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--train-seeds", default="0,1,2")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    train_seeds = [int(x) for x in args.train_seeds.split(",")]
    eval_seeds = (0, 1, 2, 3, 4)

    swan = None
    if args.swanlab:
        import swanlab
        swanlab.init(
            project=args.swanlab_project,
            experiment_name=f"rl_converged_e{args.episodes}_s{len(train_seeds)}",
            config=vars(args),
        )
        swan = swanlab

    algos = [
        ("SAC-Full", train_sac_full),
        ("PPO", train_ppo),
        ("TD3", train_td3),
        ("DDPG", train_ddpg),
        ("QR-DQN", train_qrdqn),
        ("HRL", train_hrl),
        ("ShieldedWarmSAC", train_shielded_warm_sac),
    ]
    report = {}
    mean_curves = {}

    for name, trainer in algos:
        all_rows = []
        seed_curves = []
        t_start = time.perf_counter()

        for tr_s in train_seeds:
            tr_env = V2GEnv(seed=tr_s, n_ev=20, reward_shaping=True)
            policy, hist = trainer(
                tr_env, episodes=args.episodes, seed=tr_s * 100, device=args.device
            )
            seed_curves.append(hist)
            for ev_s in eval_seeds:
                ev_env = V2GEnv(seed=ev_s, n_ev=20, reward_shaping=False)
                t1 = time.perf_counter()
                run_episode(ev_env, policy)
                rt = time.perf_counter() - t1
                row = summary_row(ev_env, name, ev_s, 20, 1.0, 1.0, 0.0, rt)
                row["train_seed"] = tr_s
                all_rows.append(row)

        train_total_s = time.perf_counter() - t_start
        mean_curve = np.mean(np.asarray(seed_curves, dtype=float), axis=0)
        mean_curves[name] = mean_curve.tolist()

        if swan is not None:
            tag = name.split()[0].replace("-", "_")
            for ep_i in range(0, len(mean_curve), 5):
                swan.log({f"train_reward_500/{tag}": float(mean_curve[ep_i])}, step=ep_i + 1)

        rewards = [r["reward"] for r in all_rows]
        report[name] = {
            "episodes": args.episodes,
            "train_seeds": train_seeds,
            "n_eval_runs": len(all_rows),
            "reward_mean": round(float(np.mean(rewards)), 3),
            "reward_std": round(float(np.std(rewards)), 3),
            "cvar_02": round(cvar(rewards, 0.2), 3),
            "aging_cost_mean": round(float(np.mean([r["aging_cost"] for r in all_rows])), 3),
            "shortfall_mean_kwh": round(float(np.mean([r["shortfall_kwh"] for r in all_rows])), 5),
            "train_total_s": round(train_total_s, 2),
            "per_eval": all_rows,
        }
        print(name, {k: v for k, v in report[name].items() if k != "per_eval"}, flush=True)
        if swan is not None:
            tag = name.split()[0].replace("-", "_")
            swan.log({
                f"eval500_mean/{tag}": report[name]["reward_mean"],
                f"eval500_cvar/{tag}": report[name]["cvar_02"],
                f"eval500_aging/{tag}": report[name]["aging_cost_mean"],
            })

    out_dir = REPO_ROOT / "results" / "rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    names = list(report.keys())
    means = [report[k]["reward_mean"] for k in names]
    stds = [report[k]["reward_std"] for k in names]
    cols = ["#4a7ab5" if "" not in k else "#0f6e56" for k in names]
    axes[0].bar(range(len(names)), means, yerr=stds, capsize=4, color=cols)
    axes[0].axhline(-378.26, color="#d97706", linestyle="--", label="DP-MPC (-378.26)")
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    axes[0].set_ylabel("Eval Reward (Yuan, 3 train × 5 test seeds)")
    axes[0].set_title(f"G3: Converged DRL Suite ({args.episodes} ep × {len(train_seeds)} train seeds)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    for name, c in mean_curves.items():
        arr = np.asarray(c, dtype=float)
        win = min(20, len(arr))
        sm = np.convolve(arr, np.ones(win) / win, mode="valid")
        axes[1].plot(sm, label=name, linewidth=1.6)
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("True Episode Reward (20-ep MA)")
    axes[1].set_title("Converged DRL Learning Curves (Mean over Train Seeds)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "rl_comparison.png", dpi=150)
    plt.close(fig)

    if swan is not None:
        swan.finish()
    print("G3 Converged DRL suite completed ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
