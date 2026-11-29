"""无人工限时的真实墙钟耗时剖析 + 紧算力截止超时（Anytime Incumbent + 安全规则退避）验证。

两项实验：
1. **无时间限制（``deadline_ms=None``）与宽松上限（``5000 ms``）真实测量**：
   - 测量 Rule、CausalAGC (H=10)、CausalAGC (H=96)、ScenarioTreeDRO (S=24,H=24)、
     以及 SOCPRollingMILP (3母线非线性OPF) 在 N=20 与 N=200 车规模下的真实单步耗时（mean/p95/max ms）；
2. **紧算力预算压力对比**：
   - 在高维度 ``DRO-MILP (S=24, H=24)`` 与 ``H=96`` 上施加 ``No-Limit / 5000 ms / 15 ms / 5 ms / 2 ms``，
     对比无防护原求解器、傻瓜中点退避与 Anytime+RuleSafeFallback 的超时率、收益保留率与零违约安全性。

输出：``results/wallclock/report.json`` 与 ``paper/figures/wallclock_anytime.png``。
"""

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.algorithms.policy import RuleBasedPolicy
from v2g.algorithms.solvers import (
    CausalAGCReserveMaxMILPPolicy,
    SOCPRollingMILPPolicy,
    ScenarioTreeDROMILPPolicy,
    WallClockTimedPolicy,
)

OUT_DIR = REPO_ROOT / "results" / "wallclock"
FIG_PATH = REPO_ROOT / "paper" / "figures" / "wallclock_anytime.png"


def _run_timed(n_ev: int, policy_builder, deadline_ms=None, fallback_mode="rule", seed=0, zone_buses=(18,)):
    """限时运行一个策略并记录墙钟统计。"""
    env = V2GEnv(
        seed=seed, n_ev=n_ev, zone_buses=zone_buses,
        volt_var=True, robust_tube=True, dynamic_tube=True,
        tube_window_steps=3, tube_margin_kwh=0.08,
    )
    inner = policy_builder(env)
    timed = WallClockTimedPolicy(inner, deadline_ms=deadline_ms, fallback_mode=fallback_mode)
    t0 = time.perf_counter()
    run_episode(env, timed)
    wall_total_s = time.perf_counter() - t0
    b = timed.budget_summary()
    return {
        "reward": round(float(env.ledger["reward"]), 2),
        "shortfall_kwh": round(float(env.ledger["shortfall_kwh"]), 4),
        "violation_penalty": round(float(env.ledger["violation_penalty"]), 4),
        "episode_wall_s": round(float(wall_total_s), 3),
        **b,
    }


def main():
    """入口：无限制墙钟测绘 + 超时移位退避验证。"""
    if "--plot-only" in sys.argv:
        rep = json.loads((OUT_DIR / "report.json").read_text(encoding="utf-8"))
        _plot(rep)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # 1. 无人工限时的真实墙钟耗时测绘（N=20 与 N=200）
    profiles = [
        ("Rule", lambda e: RuleBasedPolicy(), 20, (18,)),
        ("CausalAGC (H=10, 20 EV)", lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=10), 20, (18,)),
        ("CausalAGC (H=96, 20 EV)", lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=96), 20, (18,)),
        ("DRO-MILP (S=24,H=24, 20 EV)", lambda e: ScenarioTreeDROMILPPolicy(e.day, horizon=24, n_scenarios=24), 20, (18,)),
        ("SOCP-MILP (3-bus OPF, 20 EV)", lambda e: SOCPRollingMILPPolicy(e.day, grid=e.grid, zone_buses=(6, 18, 30), horizon=10), 20, (6, 18, 30)),
        ("CausalAGC (H=10, 200 EV)", lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=10), 200, (6, 18, 30)),
        ("CausalAGC (H=96, 200 EV)", lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=96), 200, (6, 18, 30)),
    ]

    unconstrained = {}
    print("=== Part 1: Unconstrained Wall-Clock Step Latency Profile (deadline_ms=None) ===", flush=True)
    for label, builder, nev, zb in profiles:
        rec = _run_timed(nev, builder, deadline_ms=None, seed=0, zone_buses=zb)
        unconstrained[label] = rec
        print(
            f"  {label:32s} -> mean={rec['mean_ms']:6.2f}ms | p95={rec['p95_ms']:6.2f}ms | "
            f"max={rec['max_ms']:6.2f}ms | total={rec['total_ms']:7.1f}ms | R={rec['reward']:7.2f} | sh={rec['shortfall_kwh']:.4f}",
            flush=True,
        )

    # 2. 紧算力截止与退避对比（在重型 DRO-MILP S=24, H=24 与 H=96 上测试宽松/紧预算）
    print("\n=== Part 2: Generous vs Tight Deadline Budget Comparison (DRO-MILP S=24, H=24) ===", flush=True)
    budgets = [None, 5000.0, 20.0, 10.0, 5.0]
    dro_stress = {}
    for b_ms in budgets:
        key = "NoLimit" if b_ms is None else f"{int(b_ms)}ms"
        dro_stress[key] = {}
        modes = [("shifted_fallback", "shifted")] if (b_ms is None or b_ms >= 5000.0) else [
            ("shifted_fallback", "shifted"),
            ("rule_fallback", "rule"),
            ("midpoint_fallback", "midpoint"),
        ]
        for mname, fb in modes:
            rec = _run_timed(
                20,
                lambda e: ScenarioTreeDROMILPPolicy(e.day, horizon=24, n_scenarios=24),
                deadline_ms=b_ms,
                fallback_mode=fb,
                seed=0,
            )
            dro_stress[key][mname] = rec
            print(
                f"  Budget={key:8s} ({mname:17s}) -> R={rec['reward']:7.2f} | sh={rec['shortfall_kwh']:.4f} | "
                f"mean={rec['mean_ms']:5.2f}ms | max={rec['max_ms']:6.2f}ms | shft={rec['shifted_hits']} | fb={rec['fallback_count']}",
                flush=True,
            )

    print("\n=== Part 3: Generous 5000ms Guard on Operational CausalAGC (H=10, 20 EV) ===", flush=True)
    causal_5s = _run_timed(20, lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=10), deadline_ms=5000.0, seed=0)
    print(f"  CausalAGC H=10 @5000ms guard -> R={causal_5s['reward']} | max={causal_5s['max_ms']}ms | fb={causal_5s['fallback_count']}", flush=True)

    rep = {
        "benchmark": "Unconstrained Wall-Clock Profile & Anytime Safe Fallback",
        "unconstrained_latency": unconstrained,
        "dro_deadline_stress": dro_stress,
        "causal_h10_generous_5000ms": causal_5s,
        "runtime_s": round(time.time() - t_all, 2),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot(rep)
    print(f"Saved {OUT_DIR / 'report.json'} and {FIG_PATH}", flush=True)


def _plot(rep: dict):
    """绘制耗时分布与超时回退对比图。"""
    unc = rep["unconstrained_latency"]
    dro = rep["dro_deadline_stress"]

    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5))

    # Panel (a): 无限制真实耗时分布 (mean vs p95 vs max ms)
    names = list(unc.keys())
    short_names = [
        "Rule\n(20 EV)",
        "CausalAGC\nH=10, 20EV",
        "CausalAGC\nH=96, 20EV",
        "DRO-MILP\nS24,H24",
        "SOCP-OPF\n3-Bus",
        "CausalAGC\nH=10, 200EV",
        "CausalAGC\nH=96, 200EV",
    ][:len(names)]
    y = np.arange(len(names))
    means = [unc[k]["mean_ms"] for k in names]
    maxs = [unc[k]["max_ms"] for k in names]
    axes[0].barh(y - 0.16, means, 0.32, label="Mean Step (ms)", color="#0ea5e9")
    axes[0].barh(y + 0.16, maxs, 0.32, label="Max Step (ms)", color="#f97316")
    axes[0].set_xscale("log")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short_names, fontsize=8.0)
    axes[0].invert_yaxis()
    axes[0].axvline(20.0, color="#16a34a", linestyle="--", lw=1.2, label="20 ms Edge Budget")
    axes[0].set_xlim(1e-3, 1.5e2)
    axes[0].set_xlabel("Single-Step Wall-Clock Time (ms, log scale)")
    axes[0].set_title("(a) Unconstrained Solver Latency Profile (No Limit)")
    axes[0].legend(loc="upper right", fontsize=7.8, frameon=True)

    # Panel (b): DRO-MILP 在不同 deadline 预算下的收益保留与退避机制对比
    b_keys = list(dro.keys())
    x = np.arange(len(b_keys))
    r_shft = [-dro[k]["shifted_fallback"]["reward"] for k in b_keys]
    r_rule = [
        -dro[k]["rule_fallback"]["reward"] if "rule_fallback" in dro[k] else r_shft[i]
        for i, k in enumerate(b_keys)
    ]
    r_mid = [
        -dro[k]["midpoint_fallback"]["reward"] if "midpoint_fallback" in dro[k] else r_shft[i]
        for i, k in enumerate(b_keys)
    ]
    axes[1].plot(x, r_shft, "-o", lw=2.3, color="#0ea5e9", label="Shifted-Horizon MPC Fallback")
    axes[1].plot(x, r_mid, "--s", lw=1.8, color="#f97316", label="Timeout -> Naive Midpoint Fallback")
    axes[1].plot(x, r_rule, ":^", lw=1.8, color="#64748b", label="Timeout -> Static Rule Fallback")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(b_keys, fontsize=8.8)
    axes[1].set_ylim(384.0, 484.0)
    axes[1].set_ylabel("Total Operating Cost (-Reward, CNY/d)")
    axes[1].set_xlabel("Per-Step Wall-Clock Deadline Budget")
    axes[1].set_title("(b) Anytime Shifted-MPC vs Naive Fallbacks (DRO S24, H24)")
    axes[1].legend(loc="upper left", fontsize=7.6, frameon=True)
    offsets = [(0, 8), (0, 8), (0, 8), (0, -15), (0, 9)]
    for xi, k in enumerate(b_keys):
        fb = dro[k]["shifted_fallback"]["fallback_count"]
        ox, oy = offsets[xi] if xi < len(offsets) else (0, 8)
        axes[1].annotate(
            f"fb={fb}",
            (xi, r_shft[xi]),
            textcoords="offset points",
            xytext=(ox, oy),
            ha="center",
            fontsize=7.6,
            color="#0369a1",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
        )

    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
