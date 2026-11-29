"""传统控制与开源 HiGHS MILP 求解器家族 5 种子对照脚本。

对比：RuleBased、DP-MPC、Two-Stage Stochastic、Standard MILP、
Health-Aware Rolling MILP、Oracle MILP。
输出：``results/solvers/report.json`` 与 ``results/solvers/comparison.png``。
"""

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.problem.rollout import cvar, run_episode
from v2g.experiments import summary_row  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402
from v2g.algorithms.solvers import OracleMILPPolicy, RollingMILPPolicy, StandardMILPPolicy  # noqa: E402
from v2g.algorithms.stochastic import StochasticPlanner, make_scenarios  # noqa: E402


def eval_family(name, factory, seeds=(0, 1, 2, 3, 4)):
    """评估一个求解器家族（收益/缺口/耗时）。"""
    rows = []
    for s in seeds:
        env = V2GEnv(seed=s, n_ev=20)
        pol = factory(env, s)
        t0 = time.perf_counter()
        run_episode(env, pol)
        rt = time.perf_counter() - t0
        rows.append(summary_row(env, name, s, 20, 1.0, 1.0, 0.0, rt))
    rewards = [r["reward"] for r in rows]
    agings = [r["aging_cost"] for r in rows]
    shorts = [r["shortfall_kwh"] for r in rows]
    rts = [r["runtime_s"] for r in rows]
    return {
        "reward_mean": round(float(np.mean(rewards)), 3),
        "reward_std": round(float(np.std(rewards)), 3),
        "cvar_02": round(cvar(rewards, 0.2), 3),
        "aging_cost_mean": round(float(np.mean(agings)), 3),
        "shortfall_sum": round(float(np.sum(shorts)), 4),
        "runtime_mean_s": round(float(np.mean(rts)), 3),
        "per_seed": rows,
    }


def main():
    """入口：数学规划求解器族横向对比。"""
    seeds = (0, 1, 2, 3, 4)
    algos = [
        ("Rule", lambda e, s: RuleBasedPolicy()),
        ("DP-MPC", lambda e, s: MPCPolicy(e.day)),
        ("TwoStage-Stoch", lambda e, s: StochasticPlanner(e.day, make_scenarios(e.day, n=5, seed=s))),
        ("Std-MILP", lambda e, s: StandardMILPPolicy(e.day, horizon=8)),
        ("Rolling-MILP", lambda e, s: RollingMILPPolicy(e.day, horizon=8)),
        ("Oracle-MILP", lambda e, s: OracleMILPPolicy(e.day, fleet=e.fleet, grid=e.grid)),
    ]
    report = {}
    for name, fn in algos:
        report[name] = eval_family(name, fn, seeds=seeds)
        print(name, {k: v for k, v in report[name].items() if k != "per_seed"}, flush=True)

    out_dir = REPO_ROOT / "results" / "solvers"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    names = list(report.keys())
    means = [report[k]["reward_mean"] for k in names]
    stds = [report[k]["reward_std"] for k in names]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    colors = ["#777", "#185fa5", "#0f6e56", "#a32d2d", "#2563eb", "#4b5563"]
    ax.bar(range(len(names)), means, yerr=stds, capsize=4, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Daily Reward (Yuan, higher is better)")
    ax.set_title("Traditional Control & Open-Source HiGHS MILP Solvers (5 seeds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150)
    plt.close(fig)
    print("Solvers benchmark saved ->", out_dir)


if __name__ == "__main__":
    main()
