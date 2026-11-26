"""G3：主流深度强化学习家族 GPU 充分训练与 5 种子对照脚本（含 Imp-6 改进）。

对比：SAC、PPO、TD3、DDPG、QR-DQN、HRL、ShieldedWarmSAC (Imp-6)。
支持 ``--swanlab`` 把 7 种算法的训练曲线与 5 种子评测汇总直接上传 SwanLab。
输出：``results/g3_rl/report.json`` 与 ``results/g3_rl/rl_comparison.png``。
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from v2g.env import V2GEnv  # noqa: E402
from v2g.experiments import cvar, run_episode, summary_row  # noqa: E402
from v2g.rl_algos import (  # noqa: E402
    train_ddpg,
    train_hrl,
    train_ppo,
    train_qrdqn,
    train_sac_full,
    train_shielded_warm_sac,
    train_td3,
)


def main():
    p = argparse.ArgumentParser(description="G3: Multi-algo DRL benchmark on GPU")
    p.add_argument("--episodes", type=int, default=140)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    swan = None
    if args.swanlab:
        import swanlab
        swanlab.init(
            project=args.swanlab_project,
            experiment_name=f"g3_rl_suite_e{args.episodes}",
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
        ("ShieldedWarmSAC (Imp-6)", train_shielded_warm_sac),
    ]
    eval_seeds = (0, 1, 2, 3, 4)
    report = {}
    curves = {}

    for name, trainer in algos:
        tr_env = V2GEnv(seed=0, n_ev=20)
        t0 = time.perf_counter()
        policy, hist = trainer(tr_env, episodes=args.episodes, seed=0, device=args.device)
        train_s = time.perf_counter() - t0
        curves[name] = hist

        if swan is not None:
            tag = name.split()[0].replace("-", "_")
            for ep_i, val in enumerate(hist):
                swan.log({f"train_reward/{tag}": float(val)}, step=ep_i + 1)

        rows = []
        for s in eval_seeds:
            ev_env = V2GEnv(seed=s, n_ev=20)
            t1 = time.perf_counter()
            run_episode(ev_env, policy)
            rt = time.perf_counter() - t1
            rows.append(summary_row(ev_env, name, s, 20, 1.0, 1.0, train_s, rt))

        rewards = [r["reward"] for r in rows]
        report[name] = {
            "reward_mean": round(float(np.mean(rewards)), 3),
            "reward_std": round(float(np.std(rewards)), 3),
            "cvar_02": round(cvar(rewards, 0.2), 3),
            "aging_cost_mean": round(float(np.mean([r["aging_cost"] for r in rows])), 3),
            "shortfall_sum": round(float(np.sum([r["shortfall_kwh"] for r in rows])), 4),
            "train_s": round(train_s, 2),
            "per_seed": rows,
        }
        print(name, {k: v for k, v in report[name].items() if k != "per_seed"}, flush=True)
        if swan is not None:
            tag = name.split()[0].replace("-", "_")
            swan.log({
                f"eval_mean/{tag}": report[name]["reward_mean"],
                f"eval_cvar/{tag}": report[name]["cvar_02"],
                f"eval_aging/{tag}": report[name]["aging_cost_mean"],
            })

    out_dir = REPO_ROOT / "results" / "g3_rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    names = list(report.keys())
    means = [report[k]["reward_mean"] for k in names]
    stds = [report[k]["reward_std"] for k in names]
    cols = ["#4a7ab5" if "Imp-6" not in k else "#0f6e56" for k in names]
    axes[0].bar(range(len(names)), means, yerr=stds, capsize=4, color=cols)
    axes[0].axhline(-378.26, color="#d97706", linestyle="--", label="DP-MPC (-378.26)")
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    axes[0].set_ylabel("5-Seed Eval Reward (Yuan)")
    axes[0].set_title("G3: Mainstream DRL Suite vs Imp-6")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    for name, c in curves.items():
        # 滑动平均平滑曲线
        arr = np.asarray(c, dtype=float)
        win = min(10, len(arr))
        sm = np.convolve(arr, np.ones(win) / win, mode="valid")
        axes[1].plot(sm, label=name, linewidth=1.6)
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("Episode Reward (10-ep MA)")
    axes[1].set_title("DRL Training Curves")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "rl_comparison.png", dpi=150)
    plt.close(fig)

    if swan is not None:
        swan.finish()
    print("G3 DRL suite completed ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
