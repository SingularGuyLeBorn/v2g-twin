"""合并并发运行的 V3 DRL HPO 双路分片输出（part_a.json + part_b.json）并生成统一汇总图。"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    out_dir = REPO_ROOT / "results" / "v3_hpo_rl"
    merged = {}
    rt_total = 0.0
    for fn in ("part_a.json", "part_b.json"):
        p = out_dir / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        rt_total += float(data.pop("total_runtime_s", 0.0))
        merged.update(data)
    merged["total_runtime_s"] = round(rt_total, 2)
    (out_dir / "report.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    labels = [k for k in merged.keys() if k != "total_runtime_s"]
    means = [merged[k]["test_0_4"]["reward_mean"] for k in labels]
    stds = [merged[k]["test_0_4"]["reward_std"] for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].barh(range(len(labels)), means, xerr=stds, capsize=3, color="#185fa5")
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel("Unshaped Test Reward (Yuan/day, 15 evals)")
    axes[0].set_title("V3 HPO-Tuned & Plateau-Converged DRL")
    axes[0].grid(axis="x", alpha=0.3)

    hpo_boxes = [[t["val"] for t in merged[k]["hpo_trials"]] for k in labels]
    axes[1].boxplot(hpo_boxes, vert=False, labels=[l.split(" ")[0] for l in labels])
    axes[1].set_xlabel("Validation Score across HPO Configurations")
    axes[1].set_title("Multi-Config HPO Sensitivity (Val Seeds 100-101)")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "hpo_and_rl_v3.png", dpi=150)
    plt.close(fig)
    print("Merged ->", out_dir / "report.json", "| algos:", labels)


if __name__ == "__main__":
    main()
