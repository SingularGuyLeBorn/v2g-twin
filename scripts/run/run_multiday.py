"""30 天跨日 SOH 实验：健康包络/恒效率盒 × 规则/MPC。

运行：python scripts/run/run_multiday.py --days 30
输出：results/multiday/summary.json、daily.csv、soh.png
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from v2g.problem.env import load_days  # noqa: E402
from v2g.experiments import run_multiday  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402


def parse_args():
    """解析天数/公开曲线开关。"""
    parser = argparse.ArgumentParser(description="跨日 SOH 实验")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--public-days", action="store_true")
    parser.add_argument("--out", default="results/multiday")
    return parser.parse_args()


def main():
    """入口：30 天连续闭环（跨日保留 SOH）。"""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    profiles = load_days() if args.public_days else None
    days = min(args.days, len(profiles)) if profiles is not None else args.days
    arms = {
        "rule_health": (True, "binned", lambda env, d: RuleBasedPolicy()),
        "mpc_health": (True, "binned", lambda env, d: MPCPolicy(env.day)),
        "mpc_box": (False, "linear", lambda env, d: MPCPolicy(env.day)),
    }
    all_rows = []
    stats = []
    for name, (health, aging, factory) in arms.items():
        t0 = time.perf_counter()
        rows, _ = run_multiday(
            factory, days=days, seed=args.seed, n_ev=args.n_ev,
            health_envelope=health, aging_price=aging,
            public=args.public_days, day_profiles=profiles,
        )
        runtime = time.perf_counter() - t0
        for row in rows:
            row["arm"] = name
            all_rows.append(row)
        stats.append({
            "arm": name,
            "health_envelope": health,
            "aging_price": aging,
            "days": args.days,
            "reward_sum": round(sum(r["reward"] for r in rows), 6),
            "energy_cost_sum": round(sum(r["energy_cost"] for r in rows), 6),
            "aging_cost_sum": round(sum(r["aging_cost"] for r in rows), 6),
            "shortfall_total_kwh": round(
                sum(r["shortfall_kwh"] for r in rows), 6),
            "final_mean_soh": rows[-1]["mean_soh"],
            "soh_loss_pct": round(
                (rows[0]["mean_soh"] - rows[-1]["mean_soh"]) * 100.0, 6),
            "runtime_s": round(runtime, 3),
        })
        print("done", name)

    with open(out / "daily.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {"days": args.days, "seed": args.seed, "arms": stats}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in arms:
        sub = [r for r in all_rows if r["arm"] == name]
        axes[0].plot([r["day"] for r in sub],
                     [r["mean_soh"] for r in sub], label=name)
        axes[1].plot([r["day"] for r in sub],
                     [r["aging_cost"] for r in sub], label=name)
    axes[0].set_xlabel("day")
    axes[0].set_ylabel("mean SOH")
    axes[0].set_title("Cross-day SOH")
    axes[0].legend()
    axes[1].set_xlabel("day")
    axes[1].set_ylabel("aging cost (yuan)")
    axes[1].set_title("Daily aging cost")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "soh.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
