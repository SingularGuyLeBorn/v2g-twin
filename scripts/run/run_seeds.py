"""5 个种子的规则/CEM 对照。

运行：python scripts/run/run_seeds.py
输出：results/seeds/seeds.csv、seeds_summary.json、seeds.png
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from v2g.experiments import sweep_seeds  # noqa: E402


def parse_args():
    """解析种子列表。"""
    parser = argparse.ArgumentParser(description="多种子规则/CEM 对照")
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--cem-gens", type=int, default=4)
    parser.add_argument("--cem-pop", type=int, default=6)
    parser.add_argument("--out", default="results/seeds")
    return parser.parse_args()


def summarize(rows, policy):
    """汇总多种子均值/标准差/置信区间。"""
    subset = [r for r in rows if r["policy"] == policy]
    rewards = np.array([r["reward"] for r in subset])
    aging = np.array([r["aging_cost"] for r in subset])
    shortfall = np.array([r["shortfall_kwh"] for r in subset])
    runtime = np.array([r["runtime_s"] for r in subset])
    train = np.array([r["train_s"] for r in subset])
    return {
        "n": len(subset),
        "reward_mean": round(float(rewards.mean()), 4),
        "reward_std": round(float(rewards.std(ddof=0)), 4),
        "aging_cost_mean": round(float(aging.mean()), 4),
        "aging_cost_std": round(float(aging.std(ddof=0)), 4),
        "shortfall_mean": round(float(shortfall.mean()), 4),
        "runtime_mean_s": round(float(runtime.mean()), 3),
        "train_mean_s": round(float(train.mean()), 3),
    }


def main():
    """入口：多种子对照（rule/MPC 等基线）。"""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seeds = (0, 1, 2, 3, 4)
    rows = sweep_seeds(seeds=seeds, n_ev=args.n_ev,
                       cem_generations=args.cem_gens,
                       cem_population=args.cem_pop)

    with open(out / "seeds.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "seeds": list(seeds),
        "n_ev": args.n_ev,
        "cem_gens": args.cem_gens,
        "cem_pop": args.cem_pop,
        "rule": summarize(rows, "rule"),
        "cem": summarize(rows, "cem"),
    }
    with open(out / "seeds_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for policy, color in (("rule", "#185fa5"), ("cem", "#854f0b")):
        subset = [r for r in rows if r["policy"] == policy]
        ax.plot([r["seed"] for r in subset],
                [r["reward"] for r in subset],
                marker="o", linestyle="", label=policy, color=color)
    ax.set_xlabel("seed")
    ax.set_ylabel("total reward (yuan)")
    ax.set_title("Rule vs CEM across seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "seeds.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
