"""启发式与进化算法家族大预算 5 种子对照脚本（含 CMA-ES、NSGA-II 与 ）。

对比（大预算：种群 24 × 迭代 30 ≈ 720 次/种子，5 种子共 3600+ 回合）：
CEM、PSO、GA、DE、SA、CMA-ES、MemeticHealthPSODE；
并运行 NSGA-II（种群 32 × 20 代）直接进化（净运营成本 vs SOH 寿命损失）Pareto 前沿。

输出：``results/heuristics/report.json``、``results/heuristics/nsga2_pareto.json``
与 ``results/heuristics/convergence.png``。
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
from v2g.algorithms.heuristics import (  # noqa: E402
    train_cma_es,
    train_de,
    train_ga,
    train_memetic_health_psode,
    train_nsga2_pareto,
    train_pso,
    train_sa,
)
from v2g.algorithms.policy import CEMPolicy  # noqa: E402
from v2g.algorithms.cem import train_cem  # noqa: E402


def run_cem_seed(env: V2GEnv, seed: int):
    """单种子训练并评估 CEM。"""
    pol = CEMPolicy(seed=seed)
    train_cem(pol, env, seed=seed, generations=24, population=20)
    return pol, []


def main():
    """入口：进化算法家族全预算对比。"""
    seeds = (0, 1, 2, 3, 4)
    pop, iters = 24, 30
    trainers = [
        ("CEM", lambda e, s: run_cem_seed(e, s)),
        ("PSO", lambda e, s: train_pso(e, seed=s, pop_size=pop, iters=iters)),
        ("GA", lambda e, s: train_ga(e, seed=s, pop_size=pop, generations=iters)),
        ("DE", lambda e, s: train_de(e, seed=s, pop_size=pop, generations=iters)),
        ("SA", lambda e, s: train_sa(e, seed=s, steps=pop * iters)),
        ("CMA-ES", lambda e, s: train_cma_es(e, seed=s, pop_size=pop, iters=iters)),
        ("Memetic-PSODE", lambda e, s: train_memetic_health_psode(e, seed=s, pop_size=pop, iters=iters)),
    ]
    report = {}
    curves_seed0 = {}

    for name, fn in trainers:
        rows = []
        for s in seeds:
            tr_env = V2GEnv(seed=s, n_ev=20)
            t0 = time.perf_counter()
            pol, curve = fn(tr_env, s)
            train_s = time.perf_counter() - t0
            if s == 0 and curve:
                curves_seed0[name] = curve

            ev_env = V2GEnv(seed=s, n_ev=20)
            t1 = time.perf_counter()
            run_episode(ev_env, pol)
            rt = time.perf_counter() - t1
            rows.append(summary_row(ev_env, name, s, 20, 1.0, 1.0, train_s, rt))

        rewards = [r["reward"] for r in rows]
        report[name] = {
            "reward_mean": round(float(np.mean(rewards)), 3),
            "reward_std": round(float(np.std(rewards)), 3),
            "cvar_02": round(cvar(rewards, 0.2), 3),
            "aging_cost_mean": round(float(np.mean([r["aging_cost"] for r in rows])), 3),
            "shortfall_sum": round(float(np.sum([r["shortfall_kwh"] for r in rows])), 4),
            "train_mean_s": round(float(np.mean([r["train_s"] for r in rows])), 2),
            "per_seed": rows,
        }
        print(name, {k: v for k, v in report[name].items() if k != "per_seed"}, flush=True)

    # NSGA-II 多目标 Pareto 前沿
    nsga_env = V2GEnv(seed=0, n_ev=20)
    t_n0 = time.perf_counter()
    pareto_pts = train_nsga2_pareto(nsga_env, seed=0, pop_size=32, generations=20)
    print(f"NSGA-II Pareto points: {len(pareto_pts)} in {time.perf_counter() - t_n0:.2f}s", flush=True)

    out_dir = REPO_ROOT / "results" / "heuristics"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "nsga2_pareto.json").write_text(
        json.dumps({"pareto_front": pareto_pts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    names = list(report.keys())
    means = [report[k]["reward_mean"] for k in names]
    stds = [report[k]["reward_std"] for k in names]
    cols = ["#6b7280", "#d97706", "#b45309", "#185fa5", "#8b5cf6", "#0284c7", "#0f6e56"]
    axes[0].bar(range(len(names)), means, yerr=stds, capsize=3, color=cols)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("Daily Reward (Yuan)")
    axes[0].set_title("Full-Budget Metaheuristics & CMA-ES (5 seeds)")
    axes[0].grid(axis="y", alpha=0.3)

    for name, c in curves_seed0.items():
        axes[1].plot(np.linspace(0, 1, len(c)), c, label=name, linewidth=1.6)
    axes[1].set_xlabel("Normalized Search Progress")
    axes[1].set_ylabel("Best Reward (Seed 0)")
    axes[1].set_title("Convergence Trajectory (Seed 0)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)

    axes[2].scatter(
        [p["soh_loss_pct"] for p in pareto_pts],
        [p["net_op_cost"] for p in pareto_pts],
        color="#0f6e56", s=36, label="NSGA-II Non-dominated",
    )
    axes[2].plot(
        [p["soh_loss_pct"] for p in pareto_pts],
        [p["net_op_cost"] for p in pareto_pts],
        color="#0f6e56", alpha=0.5,
    )
    axes[2].set_xlabel("Mean Daily SOH Loss (%-pt)")
    axes[2].set_ylabel("Net Op Cost (Yuan)")
    axes[2].set_title("NSGA-II Multi-Objective Pareto Front")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=150)
    plt.close(fig)
    print("Full-budget heuristics + NSGA-II saved ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
