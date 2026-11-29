"""节点放置检查：单车场 vs 6/18/30 三节点（同一聚合调度）。

运行：python scripts/run/run_zones.py
输出：results/zones/summary.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402


def parse_args():
    """解析分区节点参数。"""
    parser = argparse.ArgumentParser(description="节点放置检查")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--out", default="results/zones")
    return parser.parse_args()


def main():
    """入口：多分区（6/18/30 节点）并网实验。"""
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for zones in ((18,), (6, 18, 30)):
        for seed in seeds:
            env = V2GEnv(seed=seed, n_ev=args.n_ev, zone_buses=zones)
            run_episode(env, RuleBasedPolicy())
            rows.append({
                "zones": "-".join(str(z) for z in zones),
                "seed": seed,
                "reward": round(env.ledger["reward"], 6),
                "shortfall_kwh": round(env.ledger["shortfall_kwh"], 6),
                "violation_penalty": round(env.ledger["violation_penalty"], 6),
                "v_min": round(min(h["v_min"] for h in env.history), 8),
                "max_loading": round(
                    max(h["max_loading"] for h in env.history), 8),
            })
    stats = []
    for name in ("18", "6-18-30"):
        sub = [r for r in rows if r["zones"] == name]
        stats.append({
            "zones": name,
            "reward_mean": round(statistics.mean(r["reward"] for r in sub), 6),
            "v_min_mean": round(statistics.mean(r["v_min"] for r in sub), 8),
            "max_loading": round(statistics.mean(
                r["max_loading"] for r in sub), 8),
            "shortfall_total_kwh": round(
                sum(r["shortfall_kwh"] for r in sub), 6),
            "violation_total": round(
                sum(r["violation_penalty"] for r in sub), 6),
        })
    summary = {"seeds": seeds, "n_ev": args.n_ev, "rows": rows, "stats": stats}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
