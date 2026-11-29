"""公开数据算例：OPSD 负荷/电价 + Open-Meteo 气象 + ST-EVCDP 到达。

运行：python scripts/run/run_public_case.py --episodes 60
输出：results/public_case/summary.json、rows.csv、public_case.png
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
    parser = argparse.ArgumentParser(description="公开数据算例")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--out", default="results/public_case")
    return parser.parse_args()


def main():
    """入口：公开数据算例（真实车队+日曲线）对照实验。"""
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from v2g.algorithms.sac import SACPolicy, train_sac

    rows = []
    for name, make_policy in (
        ("rule", lambda env, seed: RuleBasedPolicy()),
        ("mpc", lambda env, seed: MPCPolicy(env.day)),
    ):
        for seed in seeds:
            env = V2GEnv(seed=seed, public=True)
            policy = make_policy(env, seed)
            t0 = time.perf_counter()
            run_episode(env, policy)
            runtime_s = time.perf_counter() - t0
            rows.append(summary_row(
                env, name, seed, env.n_ev, 1.0, 1.0, 0.0, runtime_s
            ))

    train_env = V2GEnv(seed=seeds[0], public=True)
    agent, history = train_sac(
        train_env, episodes=args.episodes, seed=seeds[0],
        fixed_alpha=0.1, lr=1e-4,
    )
    agent.save(out / "sac_public.pt")
    for seed in seeds:
        env = V2GEnv(seed=seed, public=True)
        t0 = time.perf_counter()
        run_episode(env, SACPolicy(agent))
        runtime_s = time.perf_counter() - t0
        rows.append(summary_row(
            env, "sac", seed, env.n_ev, 1.0, 1.0, 0.0, runtime_s
        ))

    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stats = []
    for name in ("rule", "mpc", "sac"):
        sub = [r for r in rows if r["policy"] == name]
        rewards = [r["reward"] for r in sub]
        stats.append({
            "policy": name,
            "reward_mean": round(statistics.mean(rewards), 6),
            "reward_std": round(statistics.pstdev(rewards), 6),
            "reward_cvar_0_2": round(cvar(rewards, 0.2), 6),
            "energy_cost_mean": round(
                statistics.mean(r["energy_cost"] for r in sub), 6),
            "aging_cost_mean": round(
                statistics.mean(r["aging_cost"] for r in sub), 6),
            "shortfall_total_kwh": round(
                sum(r["shortfall_kwh"] for r in sub), 6),
        })
    summary = {
        "seeds": seeds,
        "episodes": args.episodes,
        "n_ev": len(V2GEnv(seed=0, public=True).fleet),
        "policies": stats,
        "sac_last_train_reward": round(history[-1]["reward"], 6),
        "provenance": {
            "load": "OPSD IE_sem_load_actual 2015-06-15, scaled to 0.4-0.6",
            "price": "OPSD IE_sem_price_day_ahead 2015-06-15, EUR/MWh * 7.0 / 1000",
            "weather": "Open-Meteo Dublin 2015-06-15",
            "arrival": "ST-EVCDP occupancy 2022-06-20, 08:00-16:00 shape",
        },
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    labels = [s["policy"] for s in stats]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(labels, [s["reward_mean"] for s in stats],
                yerr=[s["reward_std"] for s in stats], color="#185fa5")
    axes[0].set_ylabel("daily reward (yuan)")
    axes[0].set_title("Public-data case: reward")
    axes[1].bar(labels, [s["aging_cost_mean"] for s in stats],
                color="#a32d2d")
    axes[1].set_ylabel("aging cost (yuan)")
    axes[1].set_title("Public-data case: aging")
    fig.tight_layout()
    fig.savefig(out / "public_case.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
