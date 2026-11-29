"""SOH 观测偏差敏感性。

运行：python scripts/run/run_soh_error.py
输出：results/soh_error/soh_error.csv、soh_error.png、summary.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from v2g.experiments import sweep_soh_error  # noqa: E402


def parse_args():
    """解析偏差/噪声网格。"""
    parser = argparse.ArgumentParser(description="SOH 观测偏差敏感性")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--out", default="results/soh_error")
    return parser.parse_args()


def main():
    """入口：SOH 观测误差敏感性扫描。"""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    biases = (-0.02, -0.01, 0.0, 0.01, 0.02)
    rows = sweep_soh_error(seed=args.seed, n_ev=args.n_ev, bias_values=biases)

    with open(out / "soh_error.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot([r["soh_bias"] for r in rows],
                 [r["reward"] for r in rows], marker="o", color="#185fa5")
    axes[0].set_xlabel("SOH relative bias")
    axes[0].set_ylabel("total reward (yuan)")
    axes[0].set_title("Reward vs SOH bias")
    axes[1].plot([r["soh_bias"] for r in rows],
                 [r["shortfall_kwh"] for r in rows], marker="o", color="#a32d2d")
    axes[1].set_xlabel("SOH relative bias")
    axes[1].set_ylabel("departure shortfall (kWh)")
    axes[1].set_title("Departure shortfall vs SOH bias")
    fig.tight_layout()
    fig.savefig(out / "soh_error.png", dpi=150)
    plt.close(fig)

    best = max(rows, key=lambda r: r["reward"])
    worst = min(rows, key=lambda r: r["reward"])
    summary = {
        "rows": len(rows),
        "biases": list(biases),
        "best_reward": best,
        "worst_reward": worst,
        "max_shortfall_kwh": max(r["shortfall_kwh"] for r in rows),
        "total_runtime_s": round(sum(r["runtime_s"] for r in rows), 3),
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
