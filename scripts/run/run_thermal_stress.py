"""热应力场景：环境温度整体抬高，检查 40–45 °C 限功率是否触发。

运行：python scripts/run/run_thermal_stress.py --offset 12
输出：results/thermal_stress/summary.json
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402


def parse_args():
    """解析温度应力参数。"""
    parser = argparse.ArgumentParser(description="热应力场景")
    parser.add_argument("--offset", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--out", default="results/thermal_stress")
    return parser.parse_args()


def main():
    """入口：高温/低温应力下的热降额闭环实验。"""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = V2GEnv(seed=args.seed, n_ev=args.n_ev, thermal=True)
    env.day.temp_c = env.day.temp_c + args.offset
    run_episode(env, RuleBasedPolicy())
    derate = [h["derate_min"] for h in env.history
              if h["derate_min"] == h["derate_min"]]
    temps = [h["max_temp"] for h in env.history
             if h["max_temp"] == h["max_temp"]]
    summary = {
        "offset_c": args.offset,
        "reward": round(env.ledger["reward"], 6),
        "aging_cost": round(env.ledger["aging_cost"], 6),
        "shortfall_kwh": round(env.ledger["shortfall_kwh"], 6),
        "max_cell_temp_c": round(max(temps), 6),
        "min_derate_factor": round(min(derate), 6),
        "derate_steps": sum(1 for x in derate if x < 0.999),
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
