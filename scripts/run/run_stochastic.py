"""两阶段随机规划对照：确定性 MPC、随机风险中性、随机 CVaR。

测试日曲线与训练预测场景不同种子，避免用同一组扰动自证。
运行：python scripts/run/run_stochastic.py
输出：results/stochastic/summary.json、rows.csv、comparison.png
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

from v2g.problem.env import DayProfile, V2GEnv  # noqa: E402
from v2g.problem.rollout import cvar, run_episode
from v2g.experiments import summary_row  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402
from v2g.algorithms.stochastic import StochasticPlanner, make_scenarios  # noqa: E402


def parse_args():
    """解析场景数与风险权重。"""
    parser = argparse.ArgumentParser(description="两阶段随机规划对照")
    parser.add_argument("--ev-seeds", default="0,1")
    parser.add_argument("--test-scenarios", type=int, default=5)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--out", default="results/stochastic")
    return parser.parse_args()


def apply_scenario(env, scenario):
    """把场景曲线注入日 profile。"""
    base = env.day
    env.day = DayProfile(
        load_mult=base.load_mult.copy(),
        pv_kw=base.pv_kw.copy(),
        temp_c=base.temp_c.copy(),
        price_buy=scenario.price_buy.copy(),
        price_sell=scenario.price_sell.copy(),
        reserve_price=base.reserve_price.copy(),
        agc=scenario.agc.copy(),
    )


def evaluate(name, make_policy, ev_seeds, test_scenarios, nominal_day, n_ev):
    """在场景集上评估随机规划策略。"""
    rows = []
    for sidx, scenario in enumerate(test_scenarios):
        for seed in ev_seeds:
            env = V2GEnv(seed=seed, n_ev=n_ev)
            apply_scenario(env, scenario)
            policy = make_policy(nominal_day)
            t0 = time.perf_counter()
            run_episode(env, policy)
            runtime_s = time.perf_counter() - t0
            row = summary_row(
                env, name, seed, n_ev, 1.0, 1.0, 0.0, runtime_s
            )
            row["scenario"] = sidx
            rows.append(row)
    return rows


def main():
    """入口：两阶段随机规划对照实验。"""
    args = parse_args()
    ev_seeds = [int(x) for x in args.ev_seeds.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    nominal = V2GEnv(seed=0, n_ev=args.n_ev).day
    forecast = make_scenarios(nominal, n=5, seed=0)
    test_scenarios = make_scenarios(nominal, n=args.test_scenarios, seed=100)

    planners = {
        "rule": lambda day: RuleBasedPolicy(),
        "mpc_deterministic": lambda day: MPCPolicy(day),
        "stochastic_neutral": lambda day: StochasticPlanner(
            day, forecast, risk_weight=0.0),
        "stochastic_cvar": lambda day: StochasticPlanner(
            day, forecast, risk_weight=0.6),
    }
    rows = []
    for name, factory in planners.items():
        rows.extend(evaluate(
            name, factory, ev_seeds, test_scenarios, nominal, args.n_ev
        ))
        print("done", name)

    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stats = []
    for name in planners:
        sub = [r for r in rows if r["policy"] == name]
        rewards = [r["reward"] for r in sub]
        stats.append({
            "planner": name,
            "runs": len(sub),
            "reward_mean": round(statistics.mean(rewards), 6),
            "reward_std": round(statistics.pstdev(rewards), 6),
            "reward_cvar_0_2": round(cvar(rewards, 0.2), 6),
            "aging_cost_mean": round(
                statistics.mean(r["aging_cost"] for r in sub), 6),
            "shortfall_total_kwh": round(
                sum(r["shortfall_kwh"] for r in sub), 6),
            "runtime_mean_s": round(
                statistics.mean(r["runtime_s"] for r in sub), 3),
        })
    summary = {
        "ev_seeds": ev_seeds,
        "test_scenarios": args.test_scenarios,
        "forecast_scenarios": len(forecast),
        "planners": stats,
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    labels = [s["planner"] for s in stats]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(labels, [s["reward_mean"] for s in stats],
                yerr=[s["reward_std"] for s in stats], color="#185fa5")
    axes[0].set_ylabel("reward under perturbed days (yuan)")
    axes[0].set_title("Out-of-sample reward")
    axes[1].bar(labels, [s["reward_cvar_0_2"] for s in stats],
                color="#a32d2d")
    axes[1].set_ylabel("CVaR 0.2 (yuan)")
    axes[1].set_title("Lower-tail reward")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
