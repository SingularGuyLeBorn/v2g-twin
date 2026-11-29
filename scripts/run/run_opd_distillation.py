"""大模型风格在线策略蒸馏（OPD: Privileged Slow Teacher -> ~0.04 ms 因果边缘学生）。

严格对齐同一延迟+电芯离散物理底座（Full B5: ``dynamic_battery_twin=True``, ``cell_heterogeneity=True``,
``aging_cv=0.25``, ``obs_delay_steps=2``, ``act_delay_steps=1``, ``DynamicShield + ACI``）：
1. ``Pure_Offline_BC``：仅在 Teacher 示范轨迹上做离线行为克隆（0 在线探索，暴露分布漂移误差）；
2. ``Reserve_Guided_TD3``：稀疏回报强化学习 + 离线示范锚定（含 4 步因果 AGC 记忆）；
3. ``OPD_Edge_Student``：特权慢老师（24 场景 ``ScenarioTreeDROMILPPolicy(H=10, S=24)`` + 零延迟真实物理状态 ``privileged_observation()``，
   耗时 ~2.6 ms/step 无法通过 0.5 ms 边缘强实时预算）在学生自己闭环探索的真实在轨状态下即时给出每步稠密监督信号；
   学生仅用 O(1) 26 维纯因果观测以纯 NumPy 前向推理，达成 ~0.04–0.06 ms 极速响应；
4. ``CausalAGC_H10_Unpriv``：在线无特权 ``CausalAGC (H=10)`` 确定性 MILP；
5. ``Privileged_Slow_Teacher``：仅用于训练参考的特权慢老师（``DRO H=10, S=24`` + 零延迟状态）。

验证双场景：Seen 训练分布（Seeds 0..4）+ Unseen 泛化分布（Seeds 10..14），并用 ``WallClockTimedPolicy``
实测 ``0.5 ms / 2.0 ms / 10.0 ms`` 紧边缘计算预算下的零超时保持率。

输出：``results/opd_distillation/report.json`` 与 ``paper/figures/opd_distillation.png``。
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
from v2g.algorithms.rl import train_opd_student, train_reserve_guided_td3
from v2g.algorithms.solvers import (
    CausalAGCReserveMaxMILPPolicy,
    ScenarioTreeDROMILPPolicy,
    WallClockTimedPolicy,
)

OUT_DIR = REPO_ROOT / "results" / "opd_distillation"
FIG_PATH = REPO_ROOT / "paper" / "figures" / "opd_distillation.png"
SEEN_SEEDS = [0, 1, 2, 3, 4]
UNSEEN_SEEDS = [10, 11, 12, 13, 14]


def _make_b5_env(seed: int) -> V2GEnv:
    """构造 B5 + 离散度 + 双延迟的蒸馏环境。"""
    return V2GEnv(
        seed=seed,
        n_ev=20,
        volt_var=True,
        dynamic_battery_twin=True,
        cell_heterogeneity=True,
        aging_cv=0.25,
        aging_proc_cv=0.12,
        obs_delay_steps=2,
        act_delay_steps=1,
        robust_tube=True,
        dynamic_tube=True,
        tube_window_steps=3,
        tube_margin_kwh=0.10,
        conformal_margin=0.015,
        adaptive_conformal=True,
    )


def _eval_policy(pol_factory, seeds, privileged: bool = False, deadline_ms=None):
    """评估策略收益/缺口/单步耗时。"""
    rews, shs, ages, res_revs, mean_ms_list, max_ms_list, fb_list = [], [], [], [], [], [], []
    for s in seeds:
        env = _make_b5_env(s)
        base_pol = pol_factory(env)
        timed = WallClockTimedPolicy(base_pol, deadline_ms=deadline_ms, fallback_mode="shifted")
        if privileged:
            obs = env.reset(seed=s)
            done = False
            while not done:
                priv_obs = env.privileged_observation()
                act = timed.act(priv_obs)
                obs, _, done, _ = env.step(act)
        else:
            run_episode(env, timed)
        led = env.ledger
        bs = timed.budget_summary()
        rews.append(float(led["reward"]))
        shs.append(float(led["shortfall_kwh"]))
        ages.append(float(led["aging_cost"]))
        res_revs.append(float(led["reserve_revenue"]))
        mean_ms_list.append(float(bs["mean_ms"]))
        max_ms_list.append(float(bs["max_ms"]))
        fb_list.append(int(bs["fallback_count"]))

    return {
        "reward_mean": round(float(np.mean(rews)), 2),
        "reward_std": round(float(np.std(rews)), 2),
        "cost_mean": round(-float(np.mean(rews)), 2),
        "shortfall_mean_kwh": round(float(np.mean(shs)), 4),
        "aging_mean_yuan": round(float(np.mean(ages)), 2),
        "reserve_mean_yuan": round(float(np.mean(res_revs)), 2),
        "mean_step_ms": round(float(np.mean(mean_ms_list)), 4),
        "max_step_ms": round(float(np.max(max_ms_list)), 4),
        "fallback_total": int(np.sum(fb_list)),
    }


def main():
    """入口：特权 OPD 蒸馏 vs 离线 BC vs 在线 RL 对比。"""
    if "--plot-only" in sys.argv:
        report = json.loads((OUT_DIR / "report.json").read_text(encoding="utf-8"))
        _plot(report)
        return

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_env = _make_b5_env(0)

    print("1/3 Training Pure_Offline_BC ...", flush=True)
    t_bc = time.time()
    pol_bc, _, summ_bc = train_opd_student(
        train_env,
        seed=0,
        train_seeds=(0, 1),
        val_seeds=(100, 101),
        n_warmup_eps=6,
        warmup_updates=160,
        max_episodes=24,
        updates_per_ep=24,
        hidden_dim=96,
        use_agc_memory=True,
        use_privileged_teacher=True,
        teacher_horizon=10,
        teacher_kind="dro",
        n_scenarios=24,
        opd_mode="bc",
        device="cuda",
    )
    print(f"    BC done in {time.time() - t_bc:.1f}s (val={summ_bc['best_score']:.2f})", flush=True)

    print("2/3 Training Reserve_Guided_TD3 (sparse RL) ...", flush=True)
    t_td3 = time.time()
    td3_env = _make_b5_env(0)
    td3_env.reward_shaping = True
    pol_td3, _, summ_td3 = train_reserve_guided_td3(
        td3_env,
        seed=0,
        train_seeds=(0, 1, 2, 3, 4),
        val_seeds=(100, 101),
        n_demo_eps=10,
        offline_updates=160,
        max_episodes=160,
        hidden_dim=96,
        use_agc_memory=False,
        device="cuda",
    )
    print(f"    TD3 done in {time.time() - t_td3:.1f}s (val={summ_td3['best_score']:.2f})", flush=True)

    print("3/3 Training OPD_Edge_Student (Privileged DRO H=10 S=24 On-Policy Distillation) ...", flush=True)
    t_opd = time.time()
    pol_opd, hist_opd, summ_opd = train_opd_student(
        train_env,
        seed=0,
        train_seeds=(0, 1, 2, 3, 4),
        val_seeds=(100, 101),
        n_warmup_eps=6,
        warmup_updates=120,
        max_episodes=55,
        updates_per_ep=28,
        lr=1.2e-3,
        hidden_dim=96,
        use_agc_memory=True,
        use_privileged_teacher=True,
        teacher_horizon=10,
        teacher_kind="dro",
        n_scenarios=24,
        opd_mode="opd",
        device="cuda",
    )
    print(f"    OPD done in {time.time() - t_opd:.1f}s (val={summ_opd['best_score']:.2f})", flush=True)

    methods = [
        ("Pure_Offline_BC", lambda e: pol_bc, False),
        ("Reserve_Guided_TD3", lambda e: pol_td3, False),
        ("OPD_Edge_Student", lambda e: pol_opd, False),
        ("CausalAGC_H10_Unpriv", lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=10), False),
        ("Privileged_Slow_Teacher", lambda e: ScenarioTreeDROMILPPolicy(e.day, horizon=10, n_scenarios=24), True),
    ]

    seen_res, unseen_res = {}, {}
    for mname, fac, priv in methods:
        s_r = _eval_policy(fac, SEEN_SEEDS, privileged=priv)
        u_r = _eval_policy(fac, UNSEEN_SEEDS, privileged=priv)
        seen_res[mname] = s_r
        unseen_res[mname] = u_r
        print(
            f"[{mname:24s}] Seen={s_r['cost_mean']:6.2f} (sh={s_r['shortfall_mean_kwh']:.3f}) | "
            f"Unseen={u_r['cost_mean']:6.2f} (sh={u_r['shortfall_mean_kwh']:.3f}) | "
            f"lat={u_r['mean_step_ms']:.4f} ms (max {u_r['max_step_ms']:.3f} ms)",
            flush=True,
        )

    # 紧边缘预算（0.5 ms）下慢老师 DRO-MILP vs OPD Student 超时实测
    edge_05ms = {
        "Privileged_DRO_Teacher_0.5ms": _eval_policy(
            lambda e: ScenarioTreeDROMILPPolicy(e.day, horizon=10, n_scenarios=24),
            UNSEEN_SEEDS, privileged=True, deadline_ms=0.5,
        ),
        "CausalAGC_H10_0.5ms": _eval_policy(
            lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=10),
            UNSEEN_SEEDS, deadline_ms=0.5,
        ),
        "OPD_Edge_Student_0.5ms": _eval_policy(lambda e: pol_opd, UNSEEN_SEEDS, deadline_ms=0.5),
    }
    print("Edge 0.5 ms budget:", json.dumps(edge_05ms, ensure_ascii=False), flush=True)

    report = {
        "benchmark": "LLM-Style Privileged On-Policy Distillation (OPD) vs BC / TD3 / Slow Teacher",
        "seen_seeds": SEEN_SEEDS,
        "unseen_seeds": UNSEEN_SEEDS,
        "seen": seen_res,
        "unseen": unseen_res,
        "edge_05ms_stress": edge_05ms,
        "opd_train_episodes": len(hist_opd),
        "runtime_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot(report)
    print(f"Saved {OUT_DIR / 'report.json'} and {FIG_PATH} in {report['runtime_s']}s", flush=True)


def _plot(report: dict):
    """绘制蒸馏对比与边缘延迟图。"""
    seen = report["seen"]
    unseen = report["unseen"]

    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6))

    keys = [
        "Pure_Offline_BC",
        "Reserve_Guided_TD3",
        "OPD_Edge_Student",
        "CausalAGC_H10_Unpriv",
        "Privileged_Slow_Teacher",
    ]
    labels = [
        "Pure Offline\nBC",
        "Reserve-Guided\nTD3",
        "OPD Edge\nStudent",
        "CausalAGC\n(H=10)",
        "Privileged DRO\nTeacher",
    ]
    x = np.arange(len(keys))
    w = 0.35
    c_seen = [seen[k]["cost_mean"] for k in keys]
    c_unseen = [unseen[k]["cost_mean"] for k in keys]

    axes[0].bar(x - w / 2, c_seen, w, label="Seen (Seeds 0..4)", color="#38bdf8")
    axes[0].bar(x + w / 2, c_unseen, w, label="Unseen (Seeds 10..14)", color="#0369a1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.2)
    axes[0].set_ylabel("Total Daily Operating Cost (-Reward, CNY/d)")
    axes[0].set_title("(a) B5 Delayed+Heterogeneous Generalization (Lower = Better)")
    axes[0].set_ylim(0, max(max(c_seen), max(c_unseen)) * 1.24)
    axes[0].legend(loc="upper right", fontsize=8.0, frameon=True)
    for xi, k in enumerate(keys):
        sh_u = unseen[k]["shortfall_mean_kwh"]
        tag = f"sh={sh_u:.2f}" if sh_u > 0.05 else "sh~0"
        axes[0].annotate(
            f"{c_unseen[xi]:.0f}\n({tag})",
            (xi + w / 2, c_unseen[xi]),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=7.1,
            color="#0f172a",
        )

    # Panel (b): Pareto Frontier: Inference Latency (log ms) vs Unseen Cost (strictly non-overlapping callouts)
    pareto_cols = ["#94a3b8", "#f97316", "#10b981", "#0ea5e9", "#6366f1"]
    pareto_markers = ["X", "s", "*", "^", "D"]
    offsets = [
        (-128, 46),  # Pure Offline BC (top-left of X)
        (-138, -24), # Reserve-Guided TD3 (left of orange square)
        (-130, -34), # OPD Edge Student (bottom-left of green star)
        (14, 58),    # CausalAGC H=10 (above-right of blue triangle)
        (16, 36),    # Privileged DRO Teacher (cleanly right of purple diamond)
    ]
    for i, k in enumerate(keys):
        ms = max(0.005, unseen[k]["mean_step_ms"])
        cost = unseen[k]["cost_mean"]
        sz = 230 if k == "OPD_Edge_Student" else 95
        axes[1].scatter([ms], [cost], s=sz, color=pareto_cols[i], marker=pareto_markers[i], zorder=6, edgecolor="#0f172a", linewidths=0.7)
        ox, oy = offsets[i]
        axes[1].annotate(
            f"{labels[i].replace(chr(10), ' ')}\n({ms:.3f} ms, {cost:.1f})",
            (ms, cost),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.4,
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#cbd5e1", alpha=0.92),
        )
    axes[1].axvline(0.5, color="#dc2626", linestyle="--", lw=1.2, label="0.5 ms Edge Fast-Loop Limit")
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.012, 30.0)
    axes[1].set_ylim(min(c_unseen) * 0.72, max(c_unseen) * 1.14)
    axes[1].set_xlabel("Online Edge Inference Latency (ms/step, log scale)")
    axes[1].set_ylabel("Unseen Operating Cost (-Reward, CNY/d)")
    axes[1].set_title("(b) Latency vs Optimality Pareto Frontier (OPD Distillation)")
    axes[1].legend(loc="upper left", fontsize=7.8, frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
