"""2×2 归因：健康包络/恒效率盒 × MPC/SAC，多种子评估。

运行：python scripts/run/run_attribution.py --episodes 60
输出：results/attribution/rows.csv、summary.json、attribution.png、
sac_training.csv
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
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402


def parse_args():
    """解析回合数与输出目录。"""
    parser = argparse.ArgumentParser(description="健康包络 × MPC/SAC 2×2 归因")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--out", default="results/attribution")
    return parser.parse_args()


def evaluate(policy_name, make_policy, seeds, health, aging, n_ev):
    """在一种（包络×定价）组合下跑多种子评估。"""
    rows = []
    for seed in seeds:
        env = V2GEnv(
            seed=seed, n_ev=n_ev,
            health_envelope=health, aging_price=aging,
        )
        policy = make_policy(env, seed)
        t0 = time.perf_counter()
        run_episode(env, policy)
        runtime_s = time.perf_counter() - t0
        rows.append(summary_row(
            env, policy_name, seed, n_ev, 1.0, 1.0, 0.0, runtime_s
        ))
    return rows


def arm_stats(name, rows):
    """汇总某一实验臂的均值/置信区间。"""
    rewards = [r["reward"] for r in rows]
    return {
        "arm": name,
        "seeds": len(rows),
        "reward_mean": round(statistics.mean(rewards), 6),
        "reward_std": round(statistics.pstdev(rewards), 6),
        "reward_cvar_0_2": round(cvar(rewards, 0.2), 6),
        "energy_cost_mean": round(
            statistics.mean(r["energy_cost"] for r in rows), 6),
        "aging_cost_mean": round(
            statistics.mean(r["aging_cost"] for r in rows), 6),
        "reserve_revenue_mean": round(
            statistics.mean(r["reserve_revenue"] for r in rows), 6),
        "shortfall_total_kwh": round(
            sum(r["shortfall_kwh"] for r in rows), 6),
        "runtime_mean_s": round(
            statistics.mean(r["runtime_s"] for r in rows), 3),
    }


def main():
    """2×2 归因实验：健康包络与分箱定价的独立贡献分解。"""
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from v2g.algorithms.sac import SACPolicy, train_sac  # torch 只在训练路径导入

    arms = {}
    arms["rule_health"] = evaluate(
        "rule_health", lambda env, seed: RuleBasedPolicy(),
        seeds, True, "binned", args.n_ev,
    )
    arms["rule_box"] = evaluate(
        "rule_box", lambda env, seed: RuleBasedPolicy(),
        seeds, False, "linear", args.n_ev,
    )
    arms["mpc_health"] = evaluate(
        "mpc_health", lambda env, seed: MPCPolicy(env.day),
        seeds, True, "binned", args.n_ev,
    )
    arms["mpc_box"] = evaluate(
        "mpc_box", lambda env, seed: MPCPolicy(env.day),
        seeds, False, "linear", args.n_ev,
    )
    arms["mpc_health_linear"] = evaluate(
        "mpc_health_linear", lambda env, seed: MPCPolicy(env.day),
        seeds, True, "linear", args.n_ev,
    )
    arms["rule_health_linear"] = evaluate(
        "rule_health_linear", lambda env, seed: RuleBasedPolicy(),
        seeds, True, "linear", args.n_ev,
    )

    sac_agents = {}
    sac_history = []
    for label, health, aging in (("sac_health", True, "binned"),
                                 ("sac_box", False, "linear")):
        train_env = V2GEnv(
            seed=seeds[0], n_ev=args.n_ev,
            health_envelope=health, aging_price=aging,
        )
        agent, history = train_sac(
            train_env, episodes=args.episodes, seed=seeds[0],
            fixed_alpha=0.1, lr=1e-4,
        )
        agent.save(out / (label + ".pt"))
        sac_agents[label] = agent
        for row in history:
            row["arm"] = label
            sac_history.append(row)
        arms[label] = evaluate(
            label, lambda env, seed, a=agent: SACPolicy(a),
            seeds, health, aging, args.n_ev,
        )

    all_rows = [row for rows in arms.values() for row in rows]
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    stats = [arm_stats(name, rows) for name, rows in arms.items()]
    summary = {
        "seeds": seeds,
        "n_ev": args.n_ev,
        "episodes": args.episodes,
        "arms": stats,
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    sac_fields = sorted({k for row in sac_history for k in row})
    with open(out / "sac_training.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sac_fields)
        writer.writeheader()
        writer.writerows(sac_history)

    labels = [s["arm"] for s in stats]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].bar(
        labels, [s["reward_mean"] for s in stats],
        yerr=[s["reward_std"] for s in stats], color="#185fa5",
    )
    axes[0].set_ylabel("daily reward (yuan)")
    axes[0].set_title("2x2 attribution: reward")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(
        labels, [s["aging_cost_mean"] for s in stats], color="#a32d2d",
    )
    axes[1].set_ylabel("aging cost (yuan)")
    axes[1].set_title("2x2 attribution: aging cost")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "attribution.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
