"""老化价格倍数 × 电价倍数的敏感性实验。

运行：python scripts/run/run_sensitivity.py
输出：results/sensitivity/sensitivity.csv、sensitivity.png、summary.json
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

from v2g.experiments import sweep_sensitivity  # noqa: E402


def parse_args():
    """解析扫描参数。"""
    parser = argparse.ArgumentParser(description="老化/电价敏感性")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--out", default="results/sensitivity")
    return parser.parse_args()


def main():
    """入口：老化/电价敏感性扫描。"""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    v_mults = (0.5, 1.0, 2.0)
    p_mults = (0.8, 1.0, 1.2)
    rows = sweep_sensitivity(seed=args.seed, n_ev=args.n_ev,
                             v_loss_mults=v_mults, price_mults=p_mults)

    with open(out / "sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for p_mult in p_mults:
        subset = [r for r in rows if r["price_mult"] == p_mult]
        axes[0].plot([r["v_loss_mult"] for r in subset],
                     [r["reward"] for r in subset],
                     marker="o", label="price x%.1f" % p_mult)
        axes[1].plot([r["v_loss_mult"] for r in subset],
                     [r["aging_cost"] for r in subset],
                     marker="o", label="price x%.1f" % p_mult)
    axes[0].set_xlabel("V_loss multiplier")
    axes[0].set_ylabel("total reward (yuan)")
    axes[0].set_title("Reward vs aging price")
    axes[0].legend()
    axes[1].set_xlabel("V_loss multiplier")
    axes[1].set_ylabel("aging cost (yuan)")
    axes[1].set_title("Aging cost vs aging price")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "sensitivity.png", dpi=150)
    plt.close(fig)

    best = max(rows, key=lambda r: r["reward"])
    worst = min(rows, key=lambda r: r["reward"])
    summary = {
        "rows": len(rows),
        "v_loss_mults": list(v_mults),
        "price_mults": list(p_mults),
        "best_reward": best,
        "worst_reward": worst,
        "total_runtime_s": round(sum(r["runtime_s"] for r in rows), 3),
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
