"""启发式与进化算法家族 5 种子对照脚本（含 Imp-5 MemeticHealthPSODE）。

对比：CEM、PSO、GA、DE、SA、MemeticHealthPSODE (Imp-5)。
输出：``results/g_heuristics/report.json`` 与 ``results/g_heuristics/convergence.png``。
"""

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from v2g.env import V2GEnv  # noqa: E402
from v2g.experiments import cvar, run_episode, summary_row  # noqa: E402
from v2g.heuristics import (  # noqa: E402
    train_de,
    train_ga,
    train_memetic_health_psode,
    train_pso,
    train_sa,
)
from v2g.policy import CEMPolicy  # noqa: E402
from v2g.train import train_cem  # noqa: E402


def run_cem_seed(env: V2GEnv, seed: int):
    pol = CEMPolicy(seed=seed)
    train_cem(pol, env, seed=seed, generations=5, population=8)
    return pol, []


def main():
    seeds = (0, 1, 2, 3, 4)
    trainers = [
        ("CEM", lambda e, s: run_cem_seed(e, s)),
        ("PSO", lambda e, s: train_pso(e, seed=s, pop_size=10, iters=12)),
        ("GA", lambda e, s: train_ga(e, seed=s, pop_size=10, generations=12)),
        ("DE", lambda e, s: train_de(e, seed=s, pop_size=10, generations=12)),
        ("SA", lambda e, s: train_sa(e, seed=s, steps=100)),
        ("Memetic-PSODE (Imp-5)", lambda e, s: train_memetic_health_psode(e, seed=s, pop_size=10, iters=12)),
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

    out_dir = REPO_ROOT / "results" / "g_heuristics"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    names = list(report.keys())
    means = [report[k]["reward_mean"] for k in names]
    stds = [report[k]["reward_std"] for k in names]
    cols = ["#6b7280", "#d97706", "#b45309", "#185fa5", "#8b5cf6", "#0f6e56"]
    axes[0].bar(range(len(names)), means, yerr=stds, capsize=4, color=cols)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=18, ha="right")
    axes[0].set_ylabel("Daily Reward (Yuan)")
    axes[0].set_title("Metaheuristic & Evolutionary Algorithms (5 seeds)")
    axes[0].grid(axis="y", alpha=0.3)

    for name, c in curves_seed0.items():
        axes[1].plot(np.linspace(0, 1, len(c)), c, label=name, linewidth=1.8)
    axes[1].set_xlabel("Normalized Search Progress")
    axes[1].set_ylabel("Best Episode Reward (Seed 0)")
    axes[1].set_title("Convergence Trajectory (Seed 0)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=150)
    plt.close(fig)
    print("Heuristics benchmark saved ->", out_dir)


if __name__ == "__main__":
    main()
