"""SAC 风险对照：风险中性、CVaR 权重、老化预算拉格朗日。

运行：python scripts/run/run_risk.py --episodes 60
输出：results/risk/summary.json、rows.csv、risk.png、training.csv
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.problem.rollout import cvar, run_episode
from v2g.experiments import summary_row  # noqa: E402
from v2g.algorithms.sac import SACPolicy, train_sac  # noqa: E402


def parse_args():
    """解析回合数与输出目录。"""
    parser = argparse.ArgumentParser(description="SAC 风险与约束对照")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--budget", type=float, default=200.0)
    parser.add_argument("--out", default="results/risk")
    return parser.parse_args()


def main():
    """入口：风险敏感性（CVaR 权重 × 场景数）实验。"""
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    variants = [
        ("neutral", 0.0, None),
        ("cvar", 1.0, None),
        ("lagrangian", 0.0, args.budget),
    ]
    rows = []
    training = []
    for name, risk_weight, budget in variants:
        env = V2GEnv(seed=seeds[0], n_ev=args.n_ev)
        agent, history = train_sac(
            env, episodes=args.episodes, seed=seeds[0],
            risk_weight=risk_weight, aging_budget=budget,
            fixed_alpha=0.1, lr=1e-4, lambda_lr=0.05,
        )
        agent.save(out / (name + ".pt"))
        for row in history:
            row["variant"] = name
            training.append(row)
        for seed in seeds:
            test_env = V2GEnv(seed=seed, n_ev=args.n_ev)
            t0 = time.perf_counter()
            run_episode(test_env, SACPolicy(agent))
            runtime_s = time.perf_counter() - t0
            row = summary_row(
                test_env, "sac_" + name, seed, args.n_ev,
                1.0, 1.0, 0.0, runtime_s,
            )
            row["risk_weight"] = risk_weight
            row["aging_budget"] = budget
            row["lam"] = round(agent.lam, 6)
            rows.append(row)
        print("done", name)

    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    train_fields = sorted({k for row in training for k in row})
    with open(out / "training.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=train_fields)
        writer.writeheader()
        writer.writerows(training)

    stats = []
    for name, risk_weight, budget in variants:
        sub = [r for r in rows if r["policy"] == "sac_" + name]
        rewards = [r["reward"] for r in sub]
        stats.append({
            "variant": name,
            "risk_weight": risk_weight,
            "aging_budget": budget,
            "lam": sub[0]["lam"],
            "reward_mean": round(statistics.mean(rewards), 6),
            "reward_std": round(statistics.pstdev(rewards), 6),
            "reward_cvar_0_2": round(cvar(rewards, 0.2), 6),
            "aging_cost_mean": round(
                statistics.mean(r["aging_cost"] for r in sub), 6),
            "shortfall_total_kwh": round(
                sum(r["shortfall_kwh"] for r in sub), 6),
        })
    summary = {"seeds": seeds, "episodes": args.episodes, "arms": stats}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    labels = [s["variant"] for s in stats]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(labels, [s["reward_mean"] for s in stats],
                yerr=[s["reward_std"] for s in stats], color="#185fa5")
    axes[0].set_ylabel("reward (yuan)")
    axes[0].set_title("SAC risk variants: mean")
    axes[1].bar(labels, [s["reward_cvar_0_2"] for s in stats],
                color="#a32d2d")
    axes[1].set_ylabel("CVaR 0.2 (yuan)")
    axes[1].set_title("SAC risk variants: lower tail")
    fig.tight_layout()
    fig.savefig(out / "risk.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
