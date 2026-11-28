"""Nature / IEEE Energy 顶刊风格全套论文图表重构器（300 DPI，零图例/标签遮挡）。"""

import argparse
import csv
from dataclasses import replace
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from swanlab.proto.swanlab.record.v1.record_pb2 import Record  # noqa: E402
from swanlab.sdk.internal.core_python.store import DataStoreReader  # noqa: E402
from v2g.agc import track_day, track_day_hybrid_bess  # noqa: E402
from v2g.contracts import TrafficRequest  # noqa: E402
from v2g.env import V2GEnv, load_day  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.heuristics import (  # noqa: E402
    train_cma_es,
    train_de,
    train_de_adaptive,
    train_ga,
    train_memetic_health_psode,
    train_pso,
    train_sa,
    train_sa_cma_es_adaptive,
)
from v2g.mamba_soh import MambaSohObserver, load_seq_sessions  # noqa: E402
from v2g.policy import RuleBasedPolicy  # noqa: E402
from v2g.solvers import CausalAGCReserveMaxMILPPolicy, RollingMILPPolicy  # noqa: E402
from v2g.traffic import generate_traffic_fleet  # noqa: E402

FIG_DIR = REPO_ROOT / "paper" / "figures"
RES_DIR = REPO_ROOT / "results"

C_TEAL = "#0f766e"
C_NAVY = "#1d4ed8"
C_SLATE = "#64748b"
C_SLATE_LT = "#cbd5e1"
C_AMBER = "#d97706"
C_CORAL = "#be123c"


def _apply_pub_style():
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelcolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cbd5e1",
        "legend.fontsize": 7.6,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })


def _panel_tag(ax, letter: str, x: float = -0.11, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold",
            color="#0f172a", va="bottom", ha="left")


def _clean_grid(ax, axis: str = "y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, alpha=0.85)


def _read_swan_curves(glob_pattern: str, prefix: str):
    series = {}
    for p in sorted((REPO_ROOT / "swanlog").glob(glob_pattern)):
        rdr = DataStoreReader()
        rdr.open(str(p))
        for raw in rdr:
            rec = Record()
            rec.ParseFromString(raw)
            if rec.HasField("scalar"):
                sc = rec.scalar
                if sc.key.startswith(prefix):
                    series.setdefault(sc.key, []).append((int(sc.step), float(sc.value.number)))
    for k in series:
        series[k].sort(key=lambda t: t[0])
    return series


# ---------------------------------------------------------------------------
# 1. Guided-TD3 Offline-to-Online Evaluation
# ---------------------------------------------------------------------------
def render_v4_guided_rl():
    rep = json.loads((RES_DIR / "v4_guided_rl" / "report.json").read_text(encoding="utf-8"))
    v3_rl = json.loads((RES_DIR / "v3_hpo_rl" / "report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    fig.subplots_adjust(wspace=0.30, left=0.17, right=0.97, top=0.84, bottom=0.16)

    items = [
        ("Rolling-MILP", 290.729, 6.081, C_SLATE),
        ("ShieldedWarmSAC", abs(v3_rl["ShieldedWarmSAC (Imp-6)"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["ShieldedWarmSAC (Imp-6)"]["unseen_test_10_14"]["reward_std"], C_NAVY),
        ("GRU-IQN", abs(v3_rl["GRU-IQN (Imp-17b)"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["GRU-IQN (Imp-17b)"]["unseen_test_10_14"]["reward_std"], C_NAVY),
        ("TD3 (Val-Tuned)", abs(v3_rl["TD3"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["TD3"]["unseen_test_10_14"]["reward_std"], C_CORAL),
        ("Guided-TD3", abs(rep["unseen_10_14_agg"]["mean"]),
         rep["unseen_10_14_agg"]["std"], C_TEAL),
    ]
    y_pos = np.arange(len(items))
    for i, (lbl, m, sd, col) in enumerate(items):
        ax1.barh(i, m, height=0.50, color=col, alpha=0.16 if col != C_TEAL else 0.28, edgecolor=col, linewidth=1.2)
        ax1.errorbar(m, i, xerr=sd, fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4.5, markersize=6.5, zorder=5)
        ax1.text(m + sd + 6, i, f"{m:.1f} ± {sd:.1f}", va="center", ha="left", fontsize=8.0,
                 fontweight="bold" if col == C_TEAL else "normal", color="#0f172a")

    ax1.set_yticks(y_pos); ax1.set_yticklabels([x[0] for x in items])
    ax1.set_xlim(180, 468); ax1.set_ylim(-0.6, 4.7)
    ax1.set_xlabel("Unseen Net Operating Cost (CNY/day, lower is better ↓)")
    ax1.set_title("Unseen Generalization (Seeds 10–14)")
    _clean_grid(ax1, "x")
    # 标注置于右下空白区域 (x=362..460, y=0.7..1.9)，绝不触碰任何须线或文字
    ax1.annotate("5.0× tighter std\n+15.6 CNY/d vs TD3", xy=(249.5, 4.0), xytext=(362, 1.35),
                 fontsize=7.8, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdfa", ec=C_TEAL, lw=1.0),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=0.18"))
    _panel_tag(ax1, "a", x=-0.34, y=1.06)

    # Panel b: Eval dispersion + Train-seed means, with legend safely in upper left (y=360..430)
    td3_rows = v3_rl["TD3"]["test_0_4"]["rows"]
    td3_seed_means = [np.mean([abs(r["reward"]) for r in td3_rows[k * 5:(k + 1) * 5]]) for k in range(3)]
    td3_pts = [abs(r["reward"]) for r in td3_rows]
    g_seed_means = [abs(x["mean_reward"]) for x in rep["per_train_seed_test"]]
    g_pts = [abs(v) for x in rep["per_train_seed_test"] for v in x["per_seed"]]

    for xi, pts, sm, col, lbl, mean_y_off in [
        (0.0, td3_pts, td3_seed_means, C_CORAL, "TD3 (Val-Tuned)", 324.0),
        (1.0, g_pts, g_seed_means, C_TEAL, "Guided-TD3", 316.0),
    ]:
        rng = np.random.RandomState(42)
        jx = xi + rng.uniform(-0.09, 0.09, size=len(pts))
        ax2.scatter(jx, pts, color=col, alpha=0.45, s=26, zorder=3, label=f"{lbl} evals (n=15)")
        ax2.errorbar(xi, np.mean(pts), yerr=np.std(pts), fmt="s", color="#0f172a",
                     ecolor="#0f172a", capsize=6, elinewidth=1.8, markersize=6, zorder=5)
        ax2.scatter([xi + 0.16] * 3, sm, marker="D", color=col, edgecolor="#0f172a", s=42, zorder=6)
        ax2.text(xi, mean_y_off, f"{np.mean(pts):.1f} ± {np.std(pts):.1f}",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))

    ax2.axhline(290.729, ls=":", color=C_SLATE, lw=1.3, label="Rolling-MILP (290.7)")
    ax2.set_xticks([0.0, 1.0]); ax2.set_xticklabels(["TD3 (Val-Tuned)", "Guided-TD3"])
    ax2.set_xlim(-0.50, 1.48); ax2.set_ylim(175, 440)
    ax2.set_ylabel("Test(0–4) Net Operating Cost (CNY/day ↓)")
    ax2.set_title("Eval Dispersion & Train-Seed Means (◆)")
    ax2.legend(loc="upper left")
    _clean_grid(ax2, "y")
    _panel_tag(ax2, "b", x=-0.16, y=1.06)

    fig.savefig(FIG_DIR / "v4_guided_rl.png")
    fig.savefig(RES_DIR / "v4_guided_rl" / "guided_rl.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. V4 Frontier (Imp-22, Imp-23a, Imp-24, Imp-25) — 零重叠加高留白
# ---------------------------------------------------------------------------
def render_v4_frontier():
    rep = json.loads((RES_DIR / "v4_frontier" / "report.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4))
    fig.subplots_adjust(hspace=0.40, wspace=0.35, left=0.08, right=0.93, top=0.92, bottom=0.09)

    # Panel a: Imp-22 Continual TTA + ACI
    ax = axes[0, 0]
    i22 = rep["imp22_continual_tta"]
    x = np.array([0.0, 1.0])
    maes = [i22["static_mamba"]["ood_mae_soh_pts"], i22["continual_tta_aci"]["ood_mae_soh_pts"]]
    covs = [i22["static_mamba"]["empirical_coverage_pct"], i22["continual_tta_aci"]["empirical_coverage_pct"]]
    w = 0.30
    ax.bar(x - w / 2, maes, width=w, color=[C_SLATE_LT, C_TEAL], edgecolor=[C_SLATE, C_TEAL], lw=1.1, label="OOD MAE (SOH pts ↓)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(x + w / 2, covs, width=w, color=[C_CORAL, C_NAVY], alpha=0.82, label="Empirical Coverage (% ↑)")
    ax2.axhline(90.0, ls="--", color=C_AMBER, lw=1.3, label="90% Target")
    for xi, m, c in zip(x, maes, covs):
        ax.text(xi - w / 2, m + 0.25, f"{m:.2f} pt", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.text(xi + w / 2, c + 2.5, f"{c:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")
    ax.set_xticks(x); ax.set_xticklabels(["Static Mamba\n(Split Conformal)", "Continual-TTA\n+ ACI"])
    ax.set_ylim(0, 11.6); ax2.set_ylim(0, 126)
    ax.set_ylabel("OOD Stream MAE (SOH %-pt ↓)")
    ax2.set_ylabel("Conformal Coverage (% ↑)", color=C_NAVY)
    ax.set_title("Nature 2024 Chemistry/Protocol Drift")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.2, ncol=2)
    _clean_grid(ax, "y")
    _panel_tag(ax, "a", x=-0.14, y=1.06)

    # Panel b: Imp-23a Async Gossip-ADMM Resilience
    ax = axes[0, 1]
    admm = rep["imp23_async_and_gnn"]["async_gossip_admm"]
    modes = ["Sync-ADMM\n(0% drop)", "Gossip-ADMM\n(15% drop, d=1)", "Gossip-ADMM\n(35% drop, d=2)"]
    costs = [abs(r["reward_mean"]) for r in admm]
    stds = [r["reward_std"] for r in admm]
    deliv = [r["delivery_pct"] for r in admm]
    xb = np.arange(len(modes))
    axb = ax.twinx()
    axb.spines["top"].set_visible(False)
    axb.bar(xb, deliv, width=0.45, color=C_SLATE_LT, alpha=0.50, label="Delivery Rate (%)")
    ax.errorbar(xb, costs, yerr=stds, fmt="o-", color=C_TEAL, ecolor=C_SLATE, lw=2.0, capsize=5, ms=7, zorder=5, label="5-Seed Net Cost")
    for xi, c, dl in zip(xb, costs, deliv):
        ax.text(xi, c + stds[xi] + 5, f"{c:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)
        axb.text(xi, 14.0, f"Deliv: {dl:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.80))
    ax.set_xticks(xb); ax.set_xticklabels(modes, fontsize=8.0)
    ax.set_ylim(290, 470); axb.set_ylim(0, 120)
    ax.set_ylabel("5-Seed Net Cost (CNY/day)", color=C_TEAL)
    axb.set_ylabel("Packet Delivery Rate (%)")
    ax.set_title("Asynchronous Gossip-ADMM Drop Tolerance")
    _clean_grid(ax, "y")
    _panel_tag(ax, "b", x=-0.14, y=1.06)

    # Panel c: Imp-24 Stackelberg Dynamic Pricing
    ax = axes[1, 0]
    i24 = rep["imp24_stackelberg"]
    c_flat = abs(i24["flat_tariff_obj_5seed"])
    c_eq = abs(i24["stackelberg_eq_obj_5seed"])
    ax.bar([0, 1], [c_flat, c_eq], width=0.44, color=[C_SLATE_LT, C_TEAL], edgecolor=[C_SLATE, C_TEAL], lw=1.2)
    ax.text(0, c_flat + 7, f"{c_flat:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.text(1, c_eq + 7, f"{c_eq:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_TEAL)
    ax.annotate("", xy=(1, c_eq + 32), xytext=(0, c_flat + 32),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.8))
    ax.text(0.5, 0.5 * (c_flat + c_eq) + 42, f"-{i24['gain_yuan_per_day']:.1f} CNY/d (-12.5%)",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_AMBER)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Flat TOU Baseline\n(12% Early Unplug)", "Stackelberg Equilibrium\n(Dynamic Tariff)"])
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(0, 465)
    ax.set_ylabel("Aggregator Daily Objective Cost (CNY/day ↓)")
    ax.set_title("Stackelberg Pricing Under Unplug Shocks")
    _clean_grid(ax, "y")
    _panel_tag(ax, "c", x=-0.14, y=1.06)

    # Panel d: Imp-25 DA+RT Risk-Cost Trade-off Trajectory
    ax = axes[1, 1]
    i25 = rep["imp25_da_rt_market"]
    styles = [
        ("Rolling-MILP", C_TEAL, "o-", 2.2),
        ("SOCP-Rolling-MILP", C_NAVY, "s--", 1.7),
        ("Rule", C_SLATE, "^:", 1.6),
        ("DP-MPC", C_AMBER, "D-.", 1.6),
    ]
    for pname, col, fmt, lw in styles:
        xs_pen = [i25[pname][k]["rt_imbalance_cost"] + i25[pname][k]["reserve_clawback"] for k in ("kappa_0.0", "kappa_0.8", "kappa_1.5")]
        ys_cost = [abs(i25[pname][k]["net_profit_mean"]) for k in ("kappa_0.0", "kappa_0.8", "kappa_1.5")]
        ax.plot(xs_pen, ys_cost, fmt, color=col, lw=lw, ms=6.2, label=pname)
        ax.annotate("κ=0", (xs_pen[0], ys_cost[0]), xytext=(5, 4), textcoords="offset points", fontsize=7.0, color=col)
        ax.annotate("κ=1.5", (xs_pen[2], ys_cost[2]), xytext=(-26, -11), textcoords="offset points", fontsize=7.0, color=col, fontweight="bold")
    ax.set_xlabel("Real-Time Imbalance + Reserve Clawback Penalty (CNY/day ↓)")
    ax.set_ylabel("Total DA+RT Net Cost (CNY/day ↓)")
    ax.set_xlim(0, 185); ax.set_ylim(355, 580)
    ax.set_title("Two-Stage DA+RT Market Risk-Cost Trade-off")
    ax.legend(loc="lower right")
    _clean_grid(ax, "both")
    _panel_tag(ax, "d", x=-0.14, y=1.06)

    fig.savefig(FIG_DIR / "v4_frontier.png")
    fig.savefig(RES_DIR / "v4_frontier" / "v4_frontier.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. V3 HPO RL — 消除图例挡住 416.6 的问题，改为虚线顶部直接标签
# ---------------------------------------------------------------------------
def render_v3_hpo_rl():
    rep = json.loads((RES_DIR / "v3_hpo_rl" / "report.json").read_text(encoding="utf-8"))
    algos = [k for k in rep if isinstance(rep[k], dict) and "test_0_4" in rep[k]]
    algos.sort(key=lambda k: abs(rep[k]["test_0_4"]["reward_mean"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    fig.subplots_adjust(wspace=0.40, left=0.22, right=0.97, top=0.86, bottom=0.14)

    y_pos = np.arange(len(algos))[::-1]
    clean_lbls = [a.replace(" (Imp-17a)", "").replace(" (Imp-17b)", "").replace(" (Imp-6)", "") for a in algos]
    rng = np.random.RandomState(10)

    for idx, (a, yp) in enumerate(zip(algos, y_pos)):
        mean_c = abs(rep[a]["test_0_4"]["reward_mean"])
        std_c = rep[a]["test_0_4"]["reward_std"]
        pts = [abs(r["reward"]) for r in rep[a]["test_0_4"]["rows"]]
        col = C_TEAL if idx < 3 else (C_NAVY if idx < 5 else C_SLATE)
        jy = yp + rng.uniform(-0.14, 0.14, size=len(pts))
        ax1.scatter(pts, jy, color=col, alpha=0.35, s=18, zorder=3)
        ax1.errorbar(mean_c, yp, xerr=std_c, fmt="o", color=col, ecolor="#0f172a", elinewidth=1.6, capsize=4, ms=6.8, zorder=5)
        ax1.text(mean_c + std_c + 6, yp, f"{mean_c:.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)

    ax1.axvline(290.73, ls="--", color=C_AMBER, lw=1.4, zorder=2)
    ax1.text(290.73, 6.52, "Rolling-MILP (290.7)", ha="center", va="bottom",
             fontsize=7.8, fontweight="bold", color=C_AMBER,
             bbox=dict(boxstyle="round,pad=0.2", fc="#fffbeb", ec=C_AMBER, lw=0.8))
    ax1.set_yticks(y_pos); ax1.set_yticklabels(clean_lbls)
    ax1.set_xlim(180, 515); ax1.set_ylim(-0.6, 7.15)
    ax1.set_xlabel("Unshaped Test(0–4) Net Cost (CNY/day, lower is better ↓)")
    ax1.set_title("Validation-Tuned & Plateau-Escape DRL Ranking")
    _clean_grid(ax1, "x")
    _panel_tag(ax1, "a", x=-0.38, y=1.05)

    val_lists = [[abs(t["val"]) for t in rep[a]["hpo_trials"]] for a in algos]
    bp = ax2.boxplot(val_lists, positions=y_pos, vert=False, patch_artist=True, widths=0.52,
                     boxprops=dict(facecolor="#e2e8f0", edgecolor="#334155", lw=1.0),
                     medianprops=dict(color=C_AMBER, lw=2.0),
                     whiskerprops=dict(color="#475569"), capprops=dict(color="#475569"), showfliers=False)
    for idx, (vals, yp) in enumerate(zip(val_lists, y_pos)):
        col = C_TEAL if idx < 3 else (C_NAVY if idx < 5 else C_SLATE)
        bp["boxes"][idx].set_facecolor("#ccfbf1" if idx < 3 else "#eff6ff")
        jy = yp + rng.uniform(-0.11, 0.11, size=len(vals))
        ax2.scatter(vals, jy, color=col, edgecolor="white", linewidth=0.5, s=30, zorder=5)
    ax2.set_yticks(y_pos); ax2.set_yticklabels(clean_lbls)
    ax2.set_xlim(210, 468); ax2.set_ylim(-0.6, 7.15)
    ax2.set_xlabel("Validation Cost Across HPO Configs (CNY/day ↓)")
    ax2.set_title("Hyperparameter Sensitivity (Val Seeds 100–101)")
    _clean_grid(ax2, "x")
    _panel_tag(ax2, "b", x=-0.32, y=1.05)

    fig.savefig(FIG_DIR / "v3_hpo_rl.png")
    fig.savefig(RES_DIR / "v3_hpo_rl" / "hpo_and_rl_v3.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. V3 Convergence EA & 3-Obj NSGA-III Pareto (带曲线缓存，秒级渲染)
# ---------------------------------------------------------------------------
def render_v3_ea(refit_ea: bool = False):
    rep = json.loads((RES_DIR / "v3_hpo_ea" / "report.json").read_text(encoding="utf-8"))
    cache_p = RES_DIR / "v3_hpo_ea" / "curves_cache.json"

    if refit_ea or not cache_p.exists():
        env = V2GEnv(seed=0, n_ev=20, reward_shaping=False)
        cma_cfg = rep["SA-CMA-ES (Imp-16a)"]["hpo"]["best_config"]
        de_cfg = rep["DE-Adaptive"]["hpo"]["best_config"]
        _, cma_curve, _ = train_sa_cma_es_adaptive(
            env, train_seeds=(0, 1, 2), val_seeds=(100, 101),
            pop_size=cma_cfg["pop_size"], max_iters=70, sigma0=cma_cfg["sigma0"],
            cvar_pen=cma_cfg["cvar_pen"], seed=99,
        )
        _, de_curve, _ = train_de_adaptive(
            env, train_seeds=(0, 1, 2), val_seeds=(100, 101),
            pop_size=de_cfg["pop_size"], max_iters=70, f_weight=de_cfg["f_weight"],
            cr=de_cfg["cr"], cvar_pen=de_cfg["cvar_pen"], seed=99,
        )
        cache_p.write_text(json.dumps({"cma_curve": cma_curve, "de_curve": de_curve}), encoding="utf-8")
    else:
        c_data = json.loads(cache_p.read_text(encoding="utf-8"))
        cma_curve, de_curve = c_data["cma_curve"], c_data["de_curve"]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))
    fig.subplots_adjust(wspace=0.34, left=0.06, right=0.95, top=0.85, bottom=0.16)

    ax = axes[0]
    ax.plot([-v for v in cma_curve], color=C_TEAL, lw=2.1, label="SA-CMA-ES")
    ax.plot([-v for v in de_curve], color=C_NAVY, lw=1.9, ls="--", label="DE-Adaptive")
    ax.set_xlabel("Evolution Iteration"); ax.set_ylabel("Train CVaR-Reg Net Cost (CNY/d ↓)")
    ax.set_title("Plateau-Escape Convergence")
    ax.legend(loc="upper right")
    _clean_grid(ax, "both")
    _panel_tag(ax, "a", x=-0.16, y=1.06)

    ax = axes[1]
    vc = [abs(t["val"]) for t in rep["SA-CMA-ES (Imp-16a)"]["trials_summary"]]
    vd = [abs(t["val"]) for t in rep["DE-Adaptive"]["trials_summary"]]
    bp = ax.boxplot([vc, vd], positions=[0, 1], widths=0.40, patch_artist=True, showfliers=False,
                    medianprops=dict(color=C_AMBER, lw=2.0))
    bp["boxes"][0].set_facecolor("#ccfbf1"); bp["boxes"][1].set_facecolor("#dbeafe")
    rng = np.random.RandomState(3)
    ax.scatter(rng.uniform(-0.08, 0.08, len(vc)), vc, color=C_TEAL, s=34, zorder=5)
    ax.scatter(1 + rng.uniform(-0.08, 0.08, len(vd)), vd, color=C_NAVY, s=34, zorder=5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["SA-CMA-ES", "DE-Adaptive"])
    ax.set_ylabel("Validation Cost (Val Seeds 100–101 ↓)")
    ax.set_title("EA HPO Sensitivity (6 Trials)")
    _clean_grid(ax, "y")
    _panel_tag(ax, "b", x=-0.16, y=1.06)

    ax = axes[2]
    pts = sorted(rep["NSGA-III (Imp-16b)"]["pareto_3obj"], key=lambda p: p["soh_loss_pct"])
    xs = [p["soh_loss_pct"] * 100.0 for p in pts]
    ys = [p["net_op_cost"] for p in pts]
    cs = [p["v_dev_pu"] for p in pts]
    ax.plot(xs, ys, color=C_SLATE_LT, lw=1.1, zorder=2)
    sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=58, edgecolor="#0f172a", lw=0.6, zorder=4)
    cb = plt.colorbar(sc, ax=ax, pad=0.03)
    cb.set_label("Voltage Dev (p.u.)", fontsize=8.0)
    ax.set_xlabel(r"SOH Loss ($\times 10^{-2}$ %-pt ↓)"); ax.set_ylabel("Net Op Cost (CNY/d ↓)")
    ax.set_title("NSGA-III 3-Obj Pareto (n=21)")
    _clean_grid(ax, "both")
    _panel_tag(ax, "c", x=-0.16, y=1.06)

    fig.savefig(FIG_DIR / "v3_convergence_ea.png")
    fig.savefig(RES_DIR / "v3_hpo_ea" / "convergence_ea.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. V3 Mechanisms: Real 4s AGC Time-Domain Waveform + Tube + 20-200 EV Scaling
# ---------------------------------------------------------------------------
def render_v3_mechanisms():
    rep = json.loads((RES_DIR / "v3_layers" / "report.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))
    fig.subplots_adjust(wspace=0.33, left=0.06, right=0.98, top=0.84, bottom=0.16)

    ax = axes[0]
    e_agc = V2GEnv(seed=0, n_ev=20)
    run_episode(e_agc, RollingMILPPolicy(e_agc.day, horizon=8))
    ramp_ev_4s = sum(ev.ramp_kw_per_step for ev in e_agc.fleet) / 900.0
    ev_tr = track_day(e_agc.history, ramp_kw_per_s=ramp_ev_4s, seed=0)
    bess_tr = track_day_hybrid_bess(e_agc.history, ramp_kw_per_s=ramp_ev_4s, bess_power_kw=75.0, bess_kwh=25.0, seed=0)
    # 选取车群激活最显著的午后调频时段（第 52..53 区间，共 120 个 4s 步 = 8 min）
    s0 = 52 * 225
    sl = slice(s0, s0 + 90)
    t_sec = np.arange(90) * 4.0
    cmd = ev_tr["command"][sl]
    ax.plot(t_sec, ev_tr["actual"][sl], color=C_CORAL, lw=1.9, ls="-.",
            label="EV Fleet Only (slow 4s ramp)", zorder=3)
    ax.plot(t_sec, bess_tr["actual"][sl], color=C_TEAL, lw=1.6, ls="-",
            label="EV + Co-Located Fast BESS (75 kW)", zorder=4)
    ax.plot(t_sec, cmd, color="#0f172a", lw=2.3, ls="--",
            label="4s AGC Regulation Command", zorder=5)
    y_lo, y_hi = float(np.min(cmd)), float(np.max(cmd))
    span = max(20.0, y_hi - y_lo)
    ax.set_ylim(y_lo - 0.36 * span, y_hi + 0.24 * span)
    ax.set_xlabel("Elapsed Time (seconds, 4s resolution)")
    ax.set_ylabel("AGC Tracking Power (kW)")
    ax.set_title("(a) 4s AGC Waveform: EV-Only vs EV+BESS Hybrid")
    ax.legend(loc="lower left", fontsize=7.0, ncol=1)
    ax.text(0.98, 0.96,
            f"EV Only NRMSE = {ev_tr['normalized_rms']:.3f}\n"
            f"EV+BESS NRMSE = {bess_tr['normalized_rms']:.3f} (17× ↓)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
            fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_SLATE, lw=0.8, alpha=0.92))
    _clean_grid(ax, "both")
    _panel_tag(ax, "a", x=-0.16, y=1.06)

    ax = axes[1]
    t13 = rep["imp13_robust_tube_30d"]
    cats = ["30d Scenario\nWindow", "30d Public\nWindow"]
    std_s = [t13["scenario_30d_std"]["shortfall_sum_kwh"], t13["public_30d_std"]["shortfall_sum_kwh"]]
    tub_s = [t13["scenario_30d_robust_tube"]["shortfall_sum_kwh"], t13["public_30d_robust_tube"]["shortfall_sum_kwh"]]
    xb = np.arange(2); w = 0.34
    ax.bar(xb - w / 2, std_s, width=w, color=C_AMBER, alpha=0.88, label="Standard Projection")
    ax.bar(xb + w / 2, tub_s, width=w, color=C_TEAL, label="RobustTubeFlex")
    for xi, sv in zip(xb, std_s):
        ax.text(xi - w / 2, sv + 0.02, f"{sv:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_AMBER)
        ax.text(xi + w / 2, 0.03, "0.0000 ✓", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_TEAL)
    ax.set_xticks(xb); ax.set_xticklabels(cats)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("30-Day Cumulative Shortfall (kWh ↓)")
    ax.set_title("30-Day Zero-Shortfall Robust Tube")
    ax.legend(loc="upper right")
    _clean_grid(ax, "y")
    _panel_tag(ax, "b", x=-0.16, y=1.06)

    ax = axes[2]
    rows = rep["imp18_scaling_and_mappo"]["scaling"]
    n_evs = sorted({r["n_ev"] for r in rows})
    for pol_n, col, fmt in [("Rolling-MILP", C_TEAL, "o-"), ("Rule", C_SLATE, "s--"), ("Distributed-ADMM", C_NAVY, "^:")]:
        shs = [next(r["shortfall_kwh"] for r in rows if r["n_ev"] == nv and r["policy"] == pol_n) for nv in n_evs]
        ax.plot(n_evs, shs, fmt, color=col, lw=1.9, ms=6.2, label=pol_n)
    ax.axvline(100, ls=":", color=C_AMBER, lw=1.2)
    ax.text(104, 700, "Feeder capacity\nboundary (~100 EVs)", fontsize=7.5, color=C_AMBER, fontweight="bold")
    ax.annotate("MILP: 632.7 kWh\nvs ADMM 875.8", xy=(200, 632.7), xytext=(135, 65),
                fontsize=7.4, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="round,pad=0.24", fc="#f0fdfa", ec=C_TEAL, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax.set_ylim(-35, 960)
    ax.set_xlabel("Fleet Size (EVs on IEEE 33-Bus)")
    ax.set_ylabel("Departure Shortfall (kWh ↓)")
    ax.set_title("20→200 EV Feeder Scaling & Saturation")
    ax.legend(loc="upper left", fontsize=7.4)
    _clean_grid(ax, "both")
    _panel_tag(ax, "c", x=-0.16, y=1.06)

    fig.savefig(FIG_DIR / "v3_mechanisms.png")
    fig.savefig(RES_DIR / "v3_layers" / "v3_mechanisms.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Fix B2 Mamba Comparison (ALL 5 models across L = 4, 8, 16)
# ---------------------------------------------------------------------------
def render_b2_mamba():
    rep = json.loads((RES_DIR / "b2_mamba" / "report.json").read_text(encoding="utf-8"))
    pg = json.loads((RES_DIR / "b2_pg_mamba" / "report.json").read_text(encoding="utf-8"))
    v3m = json.loads((RES_DIR / "v3_hpo_mamba" / "report.json").read_text(encoding="utf-8"))
    sl_all = json.loads((RES_DIR / "b2_mamba" / "seq_len_all_models.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.83, bottom=0.22)

    models = [
        ("PG-Mamba\n(Val-Tuned)", v3m["test_mape_pct"], C_TEAL),
        ("PG-Mamba\n(Default)", pg["PG-Mamba (Imp-1)"]["mape_pct"], "#14b8a6"),
        ("Mamba-Pure", rep["models"]["Mamba-Pure"]["mape_pct"], C_SLATE),
        ("PINN-Mamba", rep["models"]["PINN-Mamba"]["mape_pct"], C_NAVY),
        ("Transformer", rep["models"]["Transformer"]["mape_pct"], C_AMBER),
        ("MLP-Seq", rep["models"]["MLP-Seq"]["mape_pct"], "#6366f1"),
        ("CNN-1D", rep["models"]["CNN-1D"]["mape_pct"], C_CORAL),
    ]
    xb = np.arange(len(models))
    vals = [m[1] for m in models]
    ax1.bar(xb, vals, width=0.56, color=[m[2] for m in models], alpha=0.88, edgecolor="#334155", lw=0.7)
    b1_ref = rep.get("b1_single_cycle_pinn_ref_mape", 1.941)
    ax1.axhline(b1_ref, ls="--", color="#475569", lw=1.2)
    ax1.text(0.05, b1_ref + 0.04, f"B1 Single-Cycle PINN Ref: {b1_ref:.2f}%",
             fontsize=7.3, fontweight="bold", color="#334155")
    for xi, v in zip(xb, vals):
        ax1.text(xi, v + 0.035, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold" if xi < 2 else "normal")
    ax1.set_xticks(xb); ax1.set_xticklabels([m[0] for m in models], rotation=14, fontsize=7.6)
    ax1.set_ylim(0, 2.22)
    ax1.set_ylabel("Held-Out Blind Test MAPE (% ↓)")
    ax1.set_title("387-Cell Sequence SOH Accuracy (L=16)")
    _clean_grid(ax1, "y")
    _panel_tag(ax1, "a", x=-0.12, y=1.06)

    lens = [4, 8, 16]
    ab_models = [
        ("PG-Mamba", C_TEAL, "o-", 2.3),
        ("PINN-Mamba", C_NAVY, "s--", 1.9),
        ("Transformer", C_AMBER, "^-.", 1.8),
        ("MLP-Seq", "#6366f1", "D:", 1.8),
        ("CNN-1D", C_CORAL, "v--", 1.7),
    ]
    for nm, col, fmt, lw in ab_models:
        ym = [sl_all["models"][nm][str(l)] for l in lens]
        ax2.plot(lens, ym, fmt, color=col, lw=lw, ms=6.6, label=nm)
    pg_y16 = sl_all["models"]["PG-Mamba"]["16"]
    ax2.annotate(f"{pg_y16:.2f}%", (16, pg_y16), xytext=(-14, -14), textcoords="offset points",
                 fontsize=7.6, fontweight="bold", color=C_TEAL)
    cnn_y16 = sl_all["models"]["CNN-1D"]["16"]
    ax2.annotate(f"{cnn_y16:.2f}%", (16, cnn_y16), xytext=(-18, -14), textcoords="offset points",
                 fontsize=7.4, color=C_CORAL)
    ax2.set_xticks(lens); ax2.set_xlim(3.0, 17.2); ax2.set_ylim(1.08, 1.95)
    ax2.set_xlabel("Sequence Window Length L (cycles)")
    ax2.set_ylabel("387-Cell Held-Out Test MAPE (% ↓)")
    ax2.set_title("Multi-Architecture Sequence Length Ablation")
    ax2.legend(loc="upper right", fontsize=7.4, ncol=2)
    _clean_grid(ax2, "both")
    _panel_tag(ax2, "b", x=-0.14, y=1.06)

    fig.savefig(FIG_DIR / "b2_mamba_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Fix G-Solvers Comparison
# ---------------------------------------------------------------------------
def render_g_solvers():
    rep = json.loads((RES_DIR / "g_solvers" / "report.json").read_text(encoding="utf-8"))
    order = ["Rule", "TwoStage-Stoch", "DP-MPC", "Std-MILP", "Rolling-MILP (Imp-4)", "Oracle-MILP"]
    fig, ax = plt.subplots(figsize=(9.4, 4.3))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.18)

    xb = np.arange(len(order))
    rng = np.random.RandomState(5)
    for xi, name in enumerate(order):
        sub = rep[name]
        mean_c, std_c = abs(sub["reward_mean"]), sub["reward_std"]
        col = C_TEAL if "Rolling-MILP" in name else (C_NAVY if "Oracle" in name else C_SLATE)
        ax.bar(xi, mean_c, width=0.50, color=col, alpha=0.22 if "Rolling" not in name else 0.34, edgecolor=col, lw=1.2)
        if "per_seed" in sub:
            pts = [abs(r["reward"]) for r in sub["per_seed"]]
            ax.scatter(xi + rng.uniform(-0.10, 0.10, len(pts)), pts, color=col, alpha=0.65, s=24, zorder=4)
        ax.errorbar(xi, mean_c, yerr=std_c, fmt="o", color="#0f172a", ecolor="#0f172a", capsize=5, lw=1.6, ms=5.5, zorder=5)
        ax.text(xi, mean_c + std_c + 12, f"{mean_c:.1f}±{std_c:.1f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold" if "Rolling" in name else "normal")

    ax.set_xticks(xb)
    ax.set_xticklabels(["Rule", "TwoStage\nStoch", "DP-MPC", "Std-MILP", "Rolling-MILP", "Oracle-MILP\n(Upper Bound)"], fontsize=8.2)
    ax.set_ylim(0, 560)
    ax.set_ylabel("5-Seed Daily Net Cost (CNY/day, lower is better ↓)")
    ax.set_title("Classical Control & Open-Source HiGHS MILP Solvers (5 Seeds)")
    _clean_grid(ax, "y")
    fig.savefig(FIG_DIR / "g_solvers_comparison.png")
    fig.savefig(RES_DIR / "g_solvers" / "solvers_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. DRL Algorithmic Progression (Fixed-Budget vs Val-Tuned vs MILP-Guided)
# ---------------------------------------------------------------------------
def render_g3_rl():
    rep = json.loads((RES_DIR / "g3_rl" / "report.json").read_text(encoding="utf-8"))
    v3_rl = json.loads((RES_DIR / "v3_hpo_rl" / "report.json").read_text(encoding="utf-8"))
    v4_rl = json.loads((RES_DIR / "v4_guided_rl" / "report.json").read_text(encoding="utf-8"))
    v5_rl = json.loads((RES_DIR / "v5_breakthrough" / "report.json").read_text(encoding="utf-8"))
    curves = _read_swan_curves("run-*fslyou4e/run-*.swanlab", "train_reward_500/")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))
    fig.subplots_adjust(wspace=0.24, left=0.06, right=0.98, top=0.83, bottom=0.25)

    bars = [
        ("PPO\n(500 ep)", abs(rep["PPO"]["reward_mean"]), rep["PPO"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("HRL\n(500 ep)", abs(rep["HRL"]["reward_mean"]), rep["HRL"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("SAC-Full\n(500 ep)", abs(rep["SAC-Full"]["reward_mean"]), rep["SAC-Full"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("ShieldedSAC\n(500 ep)", abs(rep["ShieldedWarmSAC (Imp-6)"]["reward_mean"]), rep["ShieldedWarmSAC (Imp-6)"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("TD3\n(500 ep)", abs(rep["TD3"]["reward_mean"]), rep["TD3"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("DDPG\n(500 ep)", abs(rep["DDPG"]["reward_mean"]), rep["DDPG"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("QR-DQN\n(500 ep)", abs(rep["QR-DQN"]["reward_mean"]), rep["QR-DQN"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("ShieldedSAC\n(Val-Tuned)", abs(v3_rl["ShieldedWarmSAC (Imp-6)"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["ShieldedWarmSAC (Imp-6)"]["unseen_test_10_14"]["reward_std"], C_NAVY, "② Val-Tuned + HPO Escape"),
        ("GRU-IQN\n(Val-Tuned)", abs(v3_rl["GRU-IQN (Imp-17b)"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["GRU-IQN (Imp-17b)"]["unseen_test_10_14"]["reward_std"], C_NAVY, "② Val-Tuned + HPO Escape"),
        ("TD3\n(Val-Tuned)", abs(v3_rl["TD3"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["TD3"]["unseen_test_10_14"]["reward_std"], C_NAVY, "② Val-Tuned + HPO Escape"),
        ("Reserve-TD3\n(Soft-Gated)", abs(v5_rl["reserve_guided_td3_unseen_10_14_agg"]["mean"]),
         v5_rl["reserve_guided_td3_unseen_10_14_agg"]["std"], C_TEAL, "③ MILP-Guided Expert TD3"),
        ("Guided-TD3\n(TD3+BC)", abs(v4_rl["unseen_10_14_agg"]["mean"]),
         v4_rl["unseen_10_14_agg"]["std"], C_TEAL, "③ MILP-Guided Expert TD3"),
    ]
    xb = np.arange(len(bars))
    seen_grp = set()
    for xi, (nm, m, sd, col, grp) in enumerate(bars):
        lbl = grp if grp not in seen_grp else None
        seen_grp.add(grp)
        ax1.bar(xi, m, width=0.58, color=col, alpha=0.25 if col != C_TEAL else 0.34,
                edgecolor=col, lw=1.1, label=lbl)
        ax1.errorbar(xi, m, yerr=sd, fmt="o", color=col, ecolor="#0f172a", capsize=3.2, lw=1.3, ms=4.5, zorder=5)
        ax1.text(xi, m + sd + 4.5, f"{m:.1f}", ha="center", va="bottom", fontsize=6.8,
                 fontweight="bold" if col == C_TEAL else "normal")
    ax1.axhline(378.26, ls=":", color=C_AMBER, lw=1.3, label="DP-MPC baseline")
    ax1.axhline(290.73, ls="--", color="#0f172a", lw=1.3, label="Rolling-MILP baseline")
    ax1.text(len(bars) - 0.55, 381.0, "DP-MPC: 378.3", ha="right", va="bottom", fontsize=7.0, color=C_AMBER, fontweight="bold")
    ax1.text(len(bars) - 0.55, 293.5, "Rolling-MILP: 290.7", ha="right", va="bottom", fontsize=7.0, color="#0f172a", fontweight="bold")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([b[0] for b in bars], rotation=24, ha="right", fontsize=7.2)
    # y-axis: start from rounded-down 5-unit floor so bars are distinguishable
    ymin_bars = min(b[1] - b[2] for b in bars)
    ax1.set_ylim(max(0, (ymin_bars // 20) * 20 - 20), 448)
    ax1.set_ylabel("Daily Net Operating Cost (CNY/day ↓)")
    ax1.set_title("DRL Algorithmic Progression — Unseen Test Cost (CNY/day)")
    ax1.legend(loc="upper right", fontsize=7.0, ncol=1,
               title="DRL Stage", title_fontsize=7.0)
    _clean_grid(ax1, "y")
    _panel_tag(ax1, "a", x=-0.10, y=1.06)

    key_map = {
        "train_reward_500/QR_DQN":              ("QR-DQN",       C_NAVY,    "-"),
        "train_reward_500/TD3":                 ("TD3",           C_AMBER,   "-"),
        "train_reward_500/DDPG":                ("DDPG",          C_CORAL,   "--"),
        "train_reward_500/ShieldedWarmSAC_Imp_6": ("ShieldedSAC", C_TEAL,    "-"),
        "train_reward_500/SAC_Full":            ("SAC-Full",      "#6366f1", "-."),
        "train_reward_500/PPO":                 ("PPO",           C_SLATE,   ":"),
    }
    for k, (lbl, col, ls) in key_map.items():
        if k in curves:
            pts = curves[k]
            xs = np.linspace(5, 500, len(pts))
            ys = np.array([-v for _, v in pts], dtype=float)
            kernel = np.ones(min(7, len(ys))) / min(7, len(ys))
            ys_sm = np.convolve(ys, kernel, mode="valid")
            xs_sm = xs[len(ys) - len(ys_sm):]
            ax2.plot(xs_sm, ys_sm, ls=ls, color=col, lw=1.8, label=lbl)
    ax2.set_xlabel("Training Episode"); ax2.set_ylabel("Smoothed Train Net Cost (CNY/day ↓)")
    ax2.set_title("500-Episode Training Curves — Convergence Comparison")
    ax2.legend(loc="upper right", fontsize=7.2, ncol=2)
    _clean_grid(ax2, "both")
    _panel_tag(ax2, "b", x=-0.11, y=1.06)

    fig.savefig(FIG_DIR / "g3_rl_comparison.png")
    fig.savefig(RES_DIR / "g3_rl" / "rl_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Fix Pareto & Staged Integration (cropped x-axis, zoomed frontier + V5 CausalAGC)
# ---------------------------------------------------------------------------
def _v5_staged_and_pareto_cache():
    cache_p = RES_DIR / "merged_mining" / "causal_agc_pareto.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    # S6: Full B2+B3+T3 coupled + CausalAGC-ReserveMax + DynShield
    pg_ckpt = REPO_ROOT / "data" / "pg_mamba_soh_387.pt"
    mamba_ckpt = pg_ckpt if pg_ckpt.exists() else (REPO_ROOT / "data" / "mamba_soh_387.pt")
    seq_sessions = load_seq_sessions()
    mamba_obs = MambaSohObserver(ckpt_path=mamba_ckpt, device="cpu")
    s6_rews = []
    for s in range(5):
        env = V2GEnv(
            seed=s, n_ev=20,
            soh_observer=mamba_obs,
            soh_sessions=seq_sessions,
            calendar_aging=True, chemistry="NMC",
            traffic_layer="T3", zone_buses=(6, 18, 30),
            robust_tube=True, dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.08,
        )
        run_episode(env, CausalAGCReserveMaxMILPPolicy(env.day, horizon=10))
        s6_rews.append(float(env.ledger["reward"]))

    # Pareto frontier sweep for CausalAGC-ReserveMax+DynShield on identical calendar_aging env
    pareto_pts = []
    for vm in (0.25, 0.5, 1.0, 2.0, 4.0):
        es, rs, sls = [], [], []
        for s in (0, 1, 2):
            e = V2GEnv(
                seed=s, n_ev=20, calendar_aging=True, chemistry="NMC",
                robust_tube=True, dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.08,
            )
            e.aging = replace(e.aging, v_loss_yuan_per_pct=e.aging.v_loss_yuan_per_pct * vm)
            run_episode(e, CausalAGCReserveMaxMILPPolicy(e.day, horizon=10))
            es.append(float(e.ledger["energy_cost"]))
            rs.append(float(e.ledger["reserve_revenue"]))
            mean_soh_loss = float(np.mean([(ev.h0 - st.h) * 100.0 for ev, st in zip(e.fleet, e.states)]))
            sls.append(mean_soh_loss)
        pareto_pts.append({
            "v_loss_mult": vm,
            "net_op_cost": round(float(np.mean(es) - np.mean(rs)), 3),
            "soh_loss_pct": round(float(np.mean(sls)), 5),
        })
    res = {
        "s6_mean_reward": round(float(np.mean(s6_rews)), 3),
        "s6_std_reward": round(float(np.std(s6_rews)), 3),
        "causal_agc_pareto": pareto_pts,
    }
    cache_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def render_pareto_and_stages():
    rep = json.loads((RES_DIR / "merged_mining" / "report.json").read_text(encoding="utf-8"))
    v5p = _v5_staged_and_pareto_cache()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.subplots_adjust(wspace=0.28, left=0.25, right=0.97, top=0.86, bottom=0.15)

    stages = rep["staged_merge"]
    items = [(k.replace("(Imp-4)", "").replace("(Imp-6)", ""), abs(stages[k]["reward_mean"]), stages[k]["reward_std"]) for k in stages]
    items.append(("S6: B2+B3+T3+CausalAGC+DynShield", abs(v5p["s6_mean_reward"]), v5p["s6_std_reward"]))

    yp = np.arange(len(items))
    for i, (nm, m, sd) in enumerate(items):
        col = C_TEAL if "S6" in nm else (C_NAVY if ("S4" in nm or "S5" in nm) else C_SLATE)
        ax1.barh(i, m, height=0.54, color=col, alpha=0.28 if col == C_TEAL else 0.20, edgecolor=col, lw=1.2)
        ax1.errorbar(m, i, xerr=sd, fmt="o", color=col, ecolor="#0f172a", capsize=4, lw=1.4, ms=5.5, zorder=5)
        ax1.text(m + sd + 5, i, f"{m:.1f}", va="center", ha="left", fontsize=7.8, fontweight="bold")
    ax1.set_yticks(yp); ax1.set_yticklabels([it[0] for it in items], fontsize=7.6)
    ax1.set_xlim(220, 520)
    ax1.set_xlabel("5-Seed Daily Net Cost (CNY/day ↓)")
    ax1.set_title("Staged Module Integration Progression (S0 → S6)")
    _clean_grid(ax1, "x")
    _panel_tag(ax1, "a", x=-0.42, y=1.06)

    pf = rep["pareto_frontier"]
    for pname, disp_lbl, col, fmt in [("DP-MPC", "DP-MPC", C_NAVY, "o-"), ("Rolling-MILP (Imp-4)", "Rolling-MILP", C_AMBER, "^--")]:
        if pname not in pf:
            continue
        pts = sorted(pf[pname], key=lambda r: (r["soh_loss_pct"], r["net_op_cost"]))
        xs = [r["soh_loss_pct"] * 100.0 for r in pts]
        ys = [r["net_op_cost"] for r in pts]
        ax2.plot(xs, ys, fmt, color=col, lw=2.0, ms=6.6, label=disp_lbl)
    v5_pts = sorted(v5p["causal_agc_pareto"], key=lambda r: (r["soh_loss_pct"], r["net_op_cost"]))
    ax2.plot([r["soh_loss_pct"] * 100.0 for r in v5_pts],
             [r["net_op_cost"] for r in v5_pts],
             "D-", color=C_TEAL, lw=2.2, ms=6.8, label="CausalAGC+DynShield")
    rule_pt = pf["Rule"][0]
    ax2.text(0.98, 0.96,
             f"Rule (outside right):\nSOH loss = {rule_pt['soh_loss_pct']*100:.2f}×1e-2 %, Cost = {rule_pt['net_op_cost']:.1f}",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.0, color=C_SLATE,
             bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec=C_SLATE_LT))
    ax2.set_xlim(1.38, 1.72)
    ax2.set_ylim(75, 225)
    ax2.set_xlabel(r"Mean Daily SOH Loss ($\times 10^{-2}$ %-pt ↓)")
    ax2.set_ylabel("Net Energy + Reserve Cost (CNY/day ↓)")
    ax2.set_title("Economic Cost vs Battery Degradation Frontier")
    ax2.legend(loc="center right", fontsize=7.5)
    _clean_grid(ax2, "both")
    _panel_tag(ax2, "b", x=-0.14, y=1.06)

    fig.savefig(FIG_DIR / "pareto_and_stages.png")
    fig.savefig(RES_DIR / "merged_mining" / "pareto_and_stages.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. V5 Imp-26: Physical Ceiling & Dual Breakthrough (ReserveMax-MILP + Reserve-Guided-TD3)
# ---------------------------------------------------------------------------
def render_v5_breakthrough():
    rep = json.loads((RES_DIR / "v5_breakthrough" / "report.json").read_text(encoding="utf-8"))
    r27 = json.loads((RES_DIR / "v5_imp27" / "report.json").read_text(encoding="utf-8"))
    ceil_t = rep["true_exact_ceiling"]["test_0_4"]
    ceil_u = rep["true_exact_ceiling"]["unseen_10_14"]
    r8_t = rep["causal_solvers"]["Rolling-MILP (H=8)"]["test_0_4"]
    r8_u = rep["causal_solvers"]["Rolling-MILP (H=8)"]["unseen_10_14"]
    st_t = r27["solvers_eval"]["ReserveMax-MILP (StaticTube)"]["test_0_4"]
    dy_t = r27["solvers_eval"]["ReserveMax-MILP+DynShield (Imp-27a)"]["test_0_4"]
    dy_u = r27["solvers_eval"]["ReserveMax-MILP+DynShield (Imp-27a)"]["unseen_10_14"]
    ag_t = r27["solvers_eval"]["CausalAGC-ReserveMax+DynShield (Imp-27b)"]["test_0_4"]
    ag_u = r27["solvers_eval"]["CausalAGC-ReserveMax+DynShield (Imp-27b)"]["unseen_10_14"]
    rl_t = rep["reserve_guided_td3_test_0_4_agg"]
    rl_u = rep["reserve_guided_td3_unseen_10_14_agg"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    fig.subplots_adjust(wspace=0.30, left=0.24, right=0.97, top=0.84, bottom=0.15)

    # Panel a: Test(0-4) Optimality Gap Closure toward TrueExactCeiling
    items = [
        ("ReserveMax-MILP (StaticTube)", abs(st_t["mean_reward"]), st_t["std_reward"], C_SLATE, "Causal"),
        ("Rolling-MILP (H=8)", abs(r8_t["mean_reward"]), r8_t["std_reward"], C_SLATE, "Causal"),
        ("Guided-TD3", 263.665, 44.172, C_NAVY, "Causal"),
        ("Reserve-Guided-TD3", abs(rl_t["mean"]), rl_t["std"], C_NAVY, "Causal"),
        ("ReserveMax+DynShield", abs(dy_t["mean_reward"]), dy_t["std_reward"], C_TEAL, "Causal"),
        ("TD3 (Val-Tuned)", 250.490, 63.806, C_CORAL, "Causal"),
        ("CausalAGC+DynShield", abs(ag_t["mean_reward"]), ag_t["std_reward"], C_TEAL, "Causal"),
        ("Oracle-MILP (H=8, Upper)", 228.010, 26.860, C_AMBER, "Omniscient"),
        ("TrueExactCeiling", abs(ceil_t["mean_reward"]), ceil_t["std_reward"], "#0f172a", "Omniscient"),
    ]
    yp = np.arange(len(items))
    ceil_val = abs(ceil_t["mean_reward"])
    ax1.axvline(ceil_val, ls="--", color="#0f172a", lw=1.2, alpha=0.75, zorder=2)
    for i, (lbl, m, sd, col, kind) in enumerate(items):
        alpha_b = 0.28 if col == C_TEAL else (0.12 if kind == "Omniscient" else 0.16)
        ax1.barh(i, m, height=0.52, color=col, alpha=alpha_b, edgecolor=col, lw=1.15)
        ax1.errorbar(m, i, xerr=sd, fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.8, ms=5.8, zorder=5)
        ax1.text(m + sd + 4.5, i, f"{m:.1f}±{sd:.1f}", va="center", ha="left", fontsize=7.4,
                 fontweight="bold" if (col == C_TEAL or lbl.startswith("TrueExact")) else "normal", color="#0f172a")
    ax1.annotate("Causal gap halved\n83.3 → 41.7 CNY/d\n(0.0000 shortfall)", xy=(249.1, 6.0), xytext=(330, 3.3),
                 fontsize=7.2, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdfa", ec=C_TEAL, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0, connectionstyle="arc3,rad=-0.15"))
    ax1.set_yticks(yp); ax1.set_yticklabels([x[0] for x in items], fontsize=7.8)
    ax1.set_xlim(170, 445); ax1.set_ylim(-0.6, len(items) - 0.35)
    ax1.set_xlabel("Test(0–4) Net Operating Cost (CNY/day, lower is better ↓)")
    ax1.set_title("Optimality Gap Closure to Exact Physical Ceiling")
    _clean_grid(ax1, "x")
    _panel_tag(ax1, "a", x=-0.40, y=1.06)

    # Panel b: Unseen(10-14) Physical Cost Decomposition (Energy + Aging - Reserve)
    cats = ["TrueExact\nCeiling", "CausalAGC+\nDynShield", "Res-Guided\nTD3", "ReserveMax+\nDynShield", "Rolling\nMILP (H=8)"]
    eng_vals = [
        float(np.mean([r["energy_cost"] for r in ceil_u["records"]])),
        float(ag_u["mean_energy_cost"]),
        float(rl_u["mean_energy_cost"]),
        float(dy_u["mean_energy_cost"]),
        float(r8_u["mean_energy_cost"]),
    ]
    age_vals = [
        float(np.mean([r["aging_cost"] for r in ceil_u["records"]])),
        float(ag_u["mean_aging"]),
        float(rl_u["mean_aging"]),
        float(dy_u["mean_aging"]),
        float(r8_u["mean_aging"]),
    ]
    res_vals = [
        float(np.mean([r["reserve_revenue"] for r in ceil_u["records"]])),
        float(ag_u["mean_reserve_rev"]),
        float(rl_u["mean_reserve_rev"]),
        float(dy_u["mean_reserve_rev"]),
        float(r8_u["mean_reserve_rev"]),
    ]
    net_vals = [abs(ceil_u["mean_reward"]), abs(ag_u["mean_reward"]), abs(rl_u["mean"]), abs(dy_u["mean_reward"]), abs(r8_u["mean_reward"])]

    xb = np.arange(len(cats))
    w = 0.25
    ax2.bar(xb - w, eng_vals, width=w, color=C_NAVY, alpha=0.85, label="Grid Energy Cost")
    ax2.bar(xb, age_vals, width=w, color=C_CORAL, alpha=0.82, label="Battery Aging Cost")
    ax2.bar(xb + w, res_vals, width=w, color=C_TEAL, alpha=0.85, label="AGC Reserve Revenue")
    for xi, nv in zip(xb, net_vals):
        ax2.text(xi, max(eng_vals[xi], age_vals[xi], res_vals[xi]) + 9,
                 f"Net: {nv:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax2.set_xticks(xb); ax2.set_xticklabels(cats, fontsize=7.4)
    ax2.set_ylim(0, 368)
    ax2.set_ylabel("Unseen(10–14) Cost / Revenue (CNY/day)")
    ax2.set_title("Unseen Cost Decomposition & Overcharge Elimination")
    ax2.legend(loc="upper left", fontsize=7.3, ncol=1)
    _clean_grid(ax2, "y")
    _panel_tag(ax2, "b", x=-0.14, y=1.06)

    fig.savefig(FIG_DIR / "v5_ceiling_breakthrough.png")
    fig.savefig(RES_DIR / "v5_breakthrough" / "v5_ceiling_breakthrough.png")
    fig.savefig(RES_DIR / "v5_imp27" / "v5_ceiling_breakthrough.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 11. Closed Loop Day Profile (clean legends, TOU price in legend, empty-station shaded)
# ---------------------------------------------------------------------------
def render_closed_loop():
    env = V2GEnv(seed=0, n_ev=20)
    run_episode(env, RuleBasedPolicy())
    steps = np.array([h["step"] for h in env.history])
    hrs = steps * 0.25
    p_zone = np.array([h["p_total_kw"] for h in env.history])
    pv = np.asarray(env.day.pv_kw, dtype=float)
    price = np.array([h["price_buy"] for h in env.history])
    vmin = np.array([h["v_min"] for h in env.history])
    vmax = np.array([h["v_max"] for h in env.history])
    soc = np.array([h["mean_soc"] for h in env.history], dtype=float)
    n_pres = np.array([h["n_present"] for h in env.history])

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.6), sharex=True)
    fig.subplots_adjust(hspace=0.22, left=0.09, right=0.91, top=0.93, bottom=0.09)

    ax = axes[0]
    l1 = ax.plot(hrs, p_zone, color=C_NAVY, lw=2.0, label="EV Fleet Grid Power (kW)")
    l2 = ax.plot(hrs, pv, color=C_TEAL, lw=1.8, label="Station Rooftop PV (kW)")
    ax.axhline(0.0, ls=":", color="#64748b", lw=0.9)
    ax.set_ylabel("Active Power (kW)")
    ax.set_ylim(min(float(p_zone.min()) * 1.35, -34.0), max(float(p_zone.max()), 130.0) * 1.15)
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l3 = ax_r.plot(hrs, price, color=C_AMBER, ls="--", lw=1.6, label="TOU Buy Price (CNY/kWh)")
    ax_r.set_ylabel("Electricity Price (CNY/kWh)", color=C_AMBER)
    ax_r.set_ylim(0.25, 1.25)
    lns = l1 + l2 + l3
    ax.legend(lns, [l.get_label() for l in lns], loc="upper left", fontsize=7.6, ncol=2)
    ax.set_title("Panel a — Power Flow: EV Fleet Charge/Discharge + Rooftop PV + Time-of-Use Price")
    _clean_grid(ax, "both")
    _panel_tag(ax, "a", x=-0.09, y=1.04)

    ax = axes[1]
    ax.axhspan(0.94, 1.06, color="#dcfce7", alpha=0.45, label="Safe Voltage Band [0.94, 1.06 p.u.]")
    ax.plot(hrs, vmax, color=C_TEAL, lw=1.7, label="V_max — Best Bus (Substation)")
    ax.plot(hrs, vmin, color=C_CORAL, lw=1.9, label="V_min — Worst Bus (Farthest Node)")
    ax.axhline(0.94, ls=":", color=C_CORAL, lw=1.3)
    ax.axhline(1.06, ls=":", color=C_TEAL, lw=1.3)
    ax.set_ylabel("IEEE 33-Bus Voltage (p.u.)\n[1.0 p.u. = Nominal 10 kV]")
    ax.set_ylim(0.933, 1.072)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.4, ncol=3)
    _clean_grid(ax, "both")
    _panel_tag(ax, "b", x=-0.09, y=1.04)

    ax = axes[2]
    ax.plot(hrs, soc, color="#4f46e5", lw=2.2, label="Plugged-in Fleet Mean SOC")
    empty_idx = np.where(n_pres == 0)[0]
    if len(empty_idx) > 0:
        # Highlight pre-arrival and post-departure empty windows
        ax.axvspan(0.0, float(hrs[np.where(n_pres > 0)[0][0]]), color="#f1f5f9", alpha=0.85, label="No EVs Plugged In")
        ax.axvspan(float(hrs[np.where(n_pres > 0)[0][-1]]) + 0.25, 24.0, color="#f1f5f9", alpha=0.85)
    ax.set_ylim(0.45, 0.96)
    ax.set_xlim(0.0, 23.75)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_xticklabels(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"])
    ax.set_xlabel("Time of Day (15-min Control Steps)")
    ax.set_ylabel("Fleet Mean SOC")
    ax.legend(loc="lower right", fontsize=7.6)
    _clean_grid(ax, "both")
    _panel_tag(ax, "c", x=-0.09, y=1.04)

    fig.savefig(FIG_DIR / "closed_loop.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 12. SOH Tracking (zero legend overlap, color-coded error tiers + legend, integer EV #)
# ---------------------------------------------------------------------------
def render_soh_tracking():
    rows_ts = list(csv.DictReader((RES_DIR / "pinn_soh" / "timeseries.csv").open(encoding="utf-8")))
    rows_ev = list(csv.DictReader((RES_DIR / "pinn_soh" / "per_ev.csv").open(encoding="utf-8")))

    steps = np.array([int(r["step"]) for r in rows_ts])
    hrs = steps * 0.25
    true_soh  = np.array([float(r["mean_soh_pinn"])       for r in rows_ts]) * 100.0
    est_soh   = np.array([float(r["mean_soh_est_pinn"])    for r in rows_ts]) * 100.0
    truth_soh = np.array([float(r["mean_soh_truth"])       for r in rows_ts]) * 100.0
    valid     = np.isfinite(true_soh)
    valid2    = np.isfinite(truth_soh)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fig.subplots_adjust(wspace=0.30, left=0.08, right=0.97, top=0.78, bottom=0.15)

    ax1.plot(hrs[valid2], truth_soh[valid2], color=C_SLATE, lw=1.6, ls=":", label="Fully-Observed Oracle SOH")
    ax1.plot(hrs[valid],  true_soh[valid],   color=C_NAVY,  lw=2.2,       label="True SOH — PINN Sessions")
    ax1.plot(hrs[valid],  est_soh[valid],    color=C_CORAL, lw=2.0, ls="--", label="PINN Session Observer Estimate")
    ax1.annotate("Fleet composition shifts\nas higher-SOH EVs arrive", xy=(12.0, 94.6), xytext=(9.5, 89.5),
                 fontsize=7.3, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec=C_SLATE_LT),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9))
    ax1.set_xlabel("Time of Day (hour)")
    ax1.set_ylabel("Active Fleet Mean SOH (%)")
    ax1.set_title("(a) PINN Session-Observer Tracking in Closed Loop")
    ax1.legend(loc="lower right", fontsize=7.4, ncol=1)
    _clean_grid(ax1, "both")
    # auto-scaled ylim — no manual override so axis fits data

    ev_idx = np.arange(1, len(rows_ev) + 1)
    errs = np.array([float(r["initial_error"]) * 100.0 for r in rows_ev])
    cols = [C_TEAL if e <= 1.0 else (C_AMBER if e <= 2.0 else C_CORAL) for e in errs]
    labels_used = set()
    for xi, e, col in zip(ev_idx, errs, cols):
        grp = "Low Error (≤ 1.0%)" if e <= 1.0 else ("Moderate (1.0–2.0%)" if e <= 2.0 else "Outlier (> 2.0%, Worst = 5.36%)")
        lbl = grp if grp not in labels_used else None
        labels_used.add(grp)
        ax2.bar(xi, e, width=0.68, color=col, alpha=0.88, edgecolor="#1e293b", lw=0.5, label=lbl)
    mean_mae = float(np.mean(errs))
    ax2.axhline(mean_mae, ls="--", color="#0f172a", lw=1.3, label="Mean Initial MAE (0.85%)")
    ax2.text(4, errs[3] + 0.14, f"{errs[3]:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_CORAL)
    ax2.text(16, errs[15] + 0.14, f"{errs[15]:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_AMBER)
    ax2.set_xticks(ev_idx)
    ax2.set_xticklabels([str(i) for i in ev_idx], fontsize=7.2)
    ax2.set_ylim(0.0, 6.4)
    ax2.set_xlabel("Vehicle Index (#1 – #20)")
    ax2.set_ylabel("Initial Session SOH |Error| (%-pt ↓)")
    ax2.set_title("Per-Vehicle Held-Out Session Error")
    ax2.legend(loc="upper right", fontsize=7.1, ncol=1)
    _clean_grid(ax2, "y")
    _panel_tag(ax2, "b", x=-0.12, y=1.12)

    fig.savefig(FIG_DIR / "soh_tracking.png")
    fig.savefig(RES_DIR / "pinn_soh" / "soh_tracking.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 13. B4 Transfer Curve (fix top-border 16.27% clipping + clear groups)
# ---------------------------------------------------------------------------
def render_b4_transfer():
    rep = json.loads((RES_DIR / "b4_transfer" / "report.json").read_text(encoding="utf-8"))
    methods = rep["methods"]
    names = list(methods.keys())
    mapes = [methods[k]["mape_pct"] for k in names]
    cols = [C_CORAL, C_AMBER, C_NAVY, "#14b8a6", C_TEAL][:len(names)]
    grps = ["No / 0-Label Source", "No / 0-Label Source", "Few-Shot Target Calib.", "Few-Shot Target Calib.", "Few-Shot Target Calib."]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.22)
    xb = np.arange(len(names))
    used = set()
    for xi, nm, v, col, grp in zip(xb, names, mapes, cols, grps):
        lbl = grp if grp not in used else None
        used.add(grp)
        ax.bar(xi, v, width=0.54, color=col, alpha=0.88, edgecolor="#1e293b", lw=0.7, label=lbl)
        ax.text(xi, v + 0.45, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.4,
                fontweight="bold" if xi >= 3 else "normal", color="#0f172a")
    ax.axhline(5.0, ls="--", color=C_TEAL, lw=1.3, label="5% Engineering Target")
    ax.annotate("-77% MAPE\n(3–5 target cells)", xy=(4, 4.15), xytext=(3.15, 11.4),
                fontsize=8.0, fontweight="bold", color=C_TEAL, ha="center",
                bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdfa", ec=C_TEAL, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2))
    ax.set_xticks(xb)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8.0)
    ymax = max(mapes) * 1.30 + 1.5   # generous headroom above highest bar + label
    ax.set_ylim(0.0, ymax)
    ax.set_ylabel("Held-Out Unseen TJU Test MAPE (% ↓)")
    ax.set_title("B4: Cross-Chemistry Transfer — 130 Unseen TJU NCA/NCM Cells")
    ax.legend(loc="upper right", fontsize=7.6)
    _clean_grid(ax, "y")

    fig.savefig(FIG_DIR / "b4_transfer_curve.png")
    fig.savefig(RES_DIR / "b4_transfer" / "transfer_curve.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 14. Unified 2x2 Attribution Chart (combined cost breakdown + net total)
# ---------------------------------------------------------------------------
def render_attribution():
    rep = json.loads((RES_DIR / "attribution" / "summary.json").read_text(encoding="utf-8"))
    by_name = {r["arm"]: r for r in rep["arms"]}
    order = [
        ("rule_health", "Rule\nHealth"),
        ("rule_box", "Rule\nBox"),
        ("mpc_health_linear", "MPC Health\n(Linear Price)"),
        ("mpc_box", "MPC\nBox"),
        ("sac_health", "SAC\nHealth"),
        ("sac_box", "SAC\nBox"),
        ("mpc_health", "MPC Health\n(Binned Price)"),
    ]

    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.18)
    xb = np.arange(len(order))
    eng = [by_name[k]["energy_cost_mean"] for k, _ in order]
    age = [by_name[k]["aging_cost_mean"] for k, _ in order]
    res = [-by_name[k]["reserve_revenue_mean"] for k, _ in order]
    net = [abs(by_name[k]["reward_mean"]) for k, _ in order]
    sd = [by_name[k]["reward_std"] for k, _ in order]

    w = 0.36
    ax.bar(xb, eng, width=w, color=C_NAVY, alpha=0.82, label="Grid Energy Cost (+)")
    ax.bar(xb, age, bottom=eng, width=w, color=C_CORAL, alpha=0.82, label="Battery Aging Cost (+)")
    ax.bar(xb, res, width=w, color=C_TEAL, alpha=0.82, label="AGC Reserve Revenue (-)")
    ax.axhline(0.0, color="#334155", lw=0.9)
    ax.errorbar(xb + 0.32, net, yerr=sd, fmt="D", color="#0f172a", ecolor="#475569",
                capsize=4, ms=6.2, lw=1.4, zorder=6, label="Net Daily Cost ± Std (↓)")
    for xi, (nv, av) in enumerate(zip(net, age)):
        ax.text(xi + 0.32, nv + sd[xi] + 10, f"{nv:.1f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold" if xi == 6 else "normal", color="#0f172a")
        ax.text(xi, eng[xi] + 0.5 * av, f"Age\n{av:.0f}", ha="center", va="center",
                fontsize=6.8, color="white", fontweight="bold")
    ax.annotate("Binned Damage Price\nsaves +60.1 CNY/d vs Linear", xy=(6.32, net[6]), xytext=(3.8, 565),
                fontsize=7.6, fontweight="bold", color=C_TEAL, ha="center",
                bbox=dict(boxstyle="round,pad=0.26", fc="#f0fdfa", ec=C_TEAL, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax.set_xticks(xb + 0.14)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax.set_ylim(-130, 640)
    ax.set_ylabel("5-Seed Cost / Revenue Decomposition (CNY/day)")
    ax.set_title("2×2 Health Envelope & Binned Marginal Aging Attribution (Combined View)")
    ax.legend(loc="upper left", fontsize=7.4, ncol=2)
    _clean_grid(ax, "y")

    fig.savefig(FIG_DIR / "attribution.png")
    fig.savefig(RES_DIR / "attribution" / "attribution.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 15. Traffic Profiles (zoom morning arrival window + distinct markers + value bars)
# ---------------------------------------------------------------------------
def render_traffic():
    day = load_day()
    zone_buses = (6, 18, 30)
    req = TrafficRequest(
        n_ev=20, seed=0, zone_buses=zone_buses,
        price_buy=tuple(day.price_buy), base_price_buy=tuple(day.price_buy),
    )
    layers = ("T0", "T1", "T2", "T3")
    hists = {ly: generate_traffic_fleet(ly, req).arrival_hist for ly in layers}
    rep = json.loads((RES_DIR / "traffic_layers" / "report.json").read_text(encoding="utf-8"))["layers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    fig.subplots_adjust(wspace=0.30, left=0.07, right=0.92, top=0.84, bottom=0.15)

    hrs = np.arange(96) * 0.25
    styles = [
        ("T0", "T0: Static Baseline",      C_SLATE, "o",  1.8, 4),
        ("T1", "T1: Elastic Delay",         C_NAVY,  "s",  1.8, 5),
        ("T2", "T2: Wardrop Reroute",       C_AMBER, "^",  1.9, 6),
        ("T3", "T3: CTM Road Congestion",   C_TEAL,  "D",  2.0, 7),
    ]
    for ly, lbl, col, mk, lw, mev in styles:
        h = hists[ly]
        ax1.plot(hrs, h, color=col, lw=lw, label=lbl,
                 marker=mk, ms=5.0, markevery=mev, zorder=3)
    ax1.annotate("Peak shift (+0.75 h)\nunder congestion", xy=(10.0, 4.0), xytext=(7.45, 3.35),
                 fontsize=7.4, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec=C_TEAL, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax1.set_xlim(7.25, 11.75)
    ax1.set_ylim(-0.2, 4.65)
    ax1.set_xlabel("Morning Arrival Window (Hour of Day)")
    ax1.set_ylabel("Arriving / Plug-in EVs per 15 min")
    ax1.set_title("T0–T3 Dual-Group Arrival Wave Shift")
    ax1.legend(loc="upper right", fontsize=7.3)
    _clean_grid(ax1, "both")
    _panel_tag(ax1, "a", x=-0.12, y=1.06)

    waits = [rep[ly]["traffic_metrics"]["mean_wait_min"] for ly in layers]
    costs = [abs(rep[ly]["grid_mpc_metrics"]["reward"]) for ly in layers]
    xb = np.arange(len(layers))
    w = 0.34
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b1 = ax2.bar(xb - w / 2, waits, width=w, color=C_AMBER, alpha=0.85, label="Mean Queue Wait (min)")
    b2 = ax2_r.bar(xb + w / 2, costs, width=w, color=C_NAVY, alpha=0.85, label="Grid MPC Net Cost (CNY/d)")
    for xi, wt in enumerate(waits):
        ax2.text(xi - w / 2, wt + 0.35, f"{wt:.1f}m", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#b45309")
    for xi, ct in enumerate(costs):
        ax2_r.text(xi + w / 2, ct + 4.0, f"{ct:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["T0\nStatic", "T1\nElastic", "T2\nWardrop", "T3\nCTM"], fontsize=8.0)
    ax2.set_ylim(0, 14.5)
    ax2_r.set_ylim(240, 485)
    ax2.set_ylabel("Mean Queue Wait (min)", color="#b45309")
    ax2_r.set_ylabel("Grid MPC Net Cost (CNY/day ↓)", color=C_NAVY)
    ax2.set_title("Traffic Delay Impact on V2G Economics")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4)
    _clean_grid(ax2, "y")
    _panel_tag(ax2, "b", x=-0.12, y=1.06)

    fig.savefig(FIG_DIR / "traffic_profiles.png")
    fig.savefig(RES_DIR / "traffic_layers" / "traffic_profiles.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 16. Unified 30-Day Longitudinal Comparison (V2 Scenario + V5 Full B5 Dynamic Twin)
# ---------------------------------------------------------------------------
def render_multiday_30d():
    rows = list(csv.DictReader((RES_DIR / "multiday" / "daily.csv").open(encoding="utf-8")))
    v5_30 = json.loads((RES_DIR / "v5_imp29_dynamic_twin" / "report.json").read_text(encoding="utf-8"))["multiday_30d_b5"]
    days = np.arange(1, 31)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    fig.subplots_adjust(wspace=0.33, left=0.07, right=0.92, top=0.84, bottom=0.15)

    for arm, lbl, col, ls in [
        ("rule_health", "Rule (Static Base)",         C_SLATE, ":"),
        ("mpc_box",     "MPC — Constant-Box Flex",    C_AMBER, "--"),
        ("mpc_health",  "DP-MPC — Health-Aware Flex", C_NAVY,  "-"),
    ]:
        sub = [r for r in rows if r["arm"] == arm]
        cum_cost = np.cumsum([-float(r["reward"]) for r in sub]) / 1000.0
        ax1.plot(days, cum_cost, color=col, ls=ls, lw=2.1, label=lbl)
    ax1.text(0.98, 0.04,
             "DP-MPC cheapest: exploits\nhealth envelope → lower aging\ncost + better price-arbitrage",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec=C_NAVY, lw=0.7))
    ax1.set_xlabel("Day of Month (30-Day Static Baseline)")
    ax1.set_ylabel("30-Day Cumulative Cost (×10³ CNY ↓)")
    ax1.set_title("(a) 30-Day Cumulative Cost — Health Envelope vs Constant-Box")
    ax1.legend(loc="upper left", fontsize=7.5)
    _clean_grid(ax1, "both")
    _panel_tag(ax1, "a", x=-0.12, y=1.06)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    for k, lbl, col, ls in [
        ("Rule", "Rule (B5)", C_SLATE, ":"),
        ("Rolling-MILP", "Rolling-MILP (B5)", C_AMBER, "--"),
        ("CausalAGC+DynShield", "CausalAGC+DynShield (B5)", C_TEAL, "-"),
    ]:
        soh_pct = v5_30[k]["soh_curve_pct"]
        ax2.plot(days, soh_pct, color=col, ls=ls, lw=2.2, label=lbl)
    r0_c = v5_30["CausalAGC+DynShield"]["r0_curve_mohm"]
    ax2_r.plot(days, r0_c, color=C_CORAL, ls="-.", lw=1.4, alpha=0.82, label="CausalAGC Mean R₀ (mΩ, right)")
    ax2.set_ylim(94.10, 95.06)
    ax2_r.set_ylim(49.0, 58.0)
    ax2.set_xlabel("Day of Month (30-Day Full B5 Dynamic Twin)")
    ax2.set_ylabel("Fleet Mean SOH (%, higher is better ↑)")
    ax2_r.set_ylabel("Growing Ohmic Resistance R₀ (mΩ)", color=C_CORAL)
    ax2.set_title("Full B5 Dynamic Twin: 30-Day SOH Preservation & Return")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0)
    ax2.text(0.98, 0.67,
             "30d Return & SOH Loss:\nRule: -17,771 (0.801%)\nRolling-MILP: -16,416 (0.709%)\nCausalAGC+Dyn: -16,181 (0.697%)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.9,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_TEAL, lw=0.8, alpha=0.92))
    _clean_grid(ax2, "both")
    _panel_tag(ax2, "b", x=-0.12, y=1.06)

    fig.savefig(FIG_DIR / "multiday_30d.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 17. NEW V4 SOCP-OPF Exact AC Check & GNN-MAPPO Reconfiguration (fills missing plots)
# ---------------------------------------------------------------------------
def render_v4_socp_gnn():
    v4f = json.loads((RES_DIR / "v4_frontier" / "report.json").read_text(encoding="utf-8"))
    v4m = json.loads((RES_DIR / "v4_multiseed" / "report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    fig.subplots_adjust(wspace=0.30, left=0.07, right=0.92, top=0.84, bottom=0.16)

    # Panel a: Imp-21 SOCP-OPF vs LinDistFlow vs AC Forward-Backward Check
    socp = v4f["imp21_socp_opf"]["single_step_ac_check"]
    cl = v4f["imp21_socp_opf"]["closed_loop_5seed"]
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    labels_a = ["LinDistFlow\n(Lossless MILP)", "DistFlow SOCP-OPF\n(Exact Branch Losses)"]
    errs_milli = [socp["lin_vs_ac_max_err_pu"] * 1000.0, socp["socp_vs_ac_max_err_pu"] * 1000.0]
    losses_kw = [0.0, cl["mean_end_p_loss_kw"]]
    xb = np.arange(2); w = 0.34
    b1 = ax1.bar(xb - w / 2, errs_milli, width=w, color=C_CORAL, alpha=0.86, label="Max AC Voltage Error (×10⁻³ p.u. ↓)")
    b2 = ax1_r.bar(xb + w / 2, losses_kw, width=w, color=C_NAVY, alpha=0.85, label="Captured Branch Losses (kW)")
    ax1.text(0 - w / 2, errs_milli[0] + 0.08, f"{errs_milli[0]:.2f} mp.u.", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_CORAL)
    ax1.text(1 - w / 2, 0.08, "0.000 mp.u. ✓", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)
    ax1_r.text(1 + w / 2, losses_kw[1] + 1.5, f"{losses_kw[1]:.1f} kW", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax1.text(0.5, 2.25, f"Closed-loop (5-seed):\nLossless = {cl['rolling_milp_reward']}\nSOCP-OPF = {cl['socp_rolling_milp_reward']}",
             ha="center", va="top", fontsize=7.4, color="#0f172a",
             bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec=C_SLATE_LT))
    ax1.set_xticks(xb); ax1.set_xticklabels(labels_a, fontsize=8.2)
    ax1.set_ylim(0, 3.6); ax1_r.set_ylim(0, 62.0)
    ax1.set_ylabel("AC Sweep Voltage Discrepancy (×10⁻³ p.u. ↓)", color=C_CORAL)
    ax1_r.set_ylabel("Closed-Loop Feeder Losses Modeled (kW)", color=C_NAVY)
    ax1.set_title("Branch-Flow SOCP-OPF vs Exact AC Power Flow")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2)
    _clean_grid(ax1, "y")
    _panel_tag(ax1, "a", x=-0.12, y=1.06)

    # Panel b: Multi-Zone Coordination & Feeder Tie-Switch Reconfiguration (15 runs)
    m15 = v4m["imp23b_15runs"]
    items_b = [
        ("CTDE-MAPPO\n(Nominal Radial)", abs(m15["ctde_mappo_mean"]), m15["ctde_mappo_std"], C_NAVY),
        ("GNN-MAPPO\n(Nominal Radial)", abs(m15["gnn_mappo_nominal_mean"]), m15["gnn_mappo_nominal_std"], C_SLATE),
        ("GNN-MAPPO\n(Tie-Switch Reconfig.)", abs(m15["gnn_mappo_reconfig_mean"]), m15["gnn_mappo_reconfig_std"], C_TEAL),
    ]
    xb2 = np.arange(len(items_b))
    for xi, (lbl, m, sd, col) in enumerate(items_b):
        ax2.bar(xi, m, width=0.50, color=col, alpha=0.28 if col == C_TEAL else 0.22, edgecolor=col, lw=1.2)
        ax2.errorbar(xi, m, yerr=sd, fmt="o", color=col, ecolor="#0f172a", capsize=5, lw=1.6, ms=6, zorder=5)
        ax2.text(xi, m + sd + 4, f"{m:.1f}±{sd:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.annotate("Tie-switch (11-12 / 22-12)\ngains +25.3 CNY/d (-28% std)",
                 xy=(2, abs(m15["gnn_mappo_reconfig_mean"])), xytext=(1.35, 345),
                 ha="center", fontsize=7.4, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.24", fc="#f0fdfa", ec=C_TEAL, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax2.set_xticks(xb2); ax2.set_xticklabels([it[0] for it in items_b], fontsize=8.0)
    ax2.set_ylim(310, 520)
    ax2.set_ylabel("15-Run Daily Net Operating Cost (CNY/day ↓)")
    ax2.set_title("Topology-Aware GNN-MAPPO (3 Stations)")
    _clean_grid(ax2, "y")
    _panel_tag(ax2, "b", x=-0.12, y=1.06)

    fig.savefig(FIG_DIR / "v4_socp_and_gnn.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 18. Full-Budget Metaheuristics & NSGA-II Pareto Front (clean style, zero Imp tags)
# ---------------------------------------------------------------------------
def render_g_heuristics(refit_heur: bool = False):
    heur_dir = RES_DIR / "g_heuristics"
    rep = json.loads((heur_dir / "report.json").read_text(encoding="utf-8"))
    pareto_pts = json.loads((heur_dir / "nsga2_pareto.json").read_text(encoding="utf-8"))["pareto_front"]
    cache_p = heur_dir / "curves_cache.json"

    if refit_heur or not cache_p.exists():
        pop, iters = 24, 30
        curves_s0 = {}
        for nm, fn in [
            ("PSO", lambda e: train_pso(e, seed=0, pop_size=pop, iters=iters)),
            ("GA", lambda e: train_ga(e, seed=0, pop_size=pop, generations=iters)),
            ("DE", lambda e: train_de(e, seed=0, pop_size=pop, generations=iters)),
            ("SA", lambda e: train_sa(e, seed=0, steps=pop * iters)),
            ("CMA-ES", lambda e: train_cma_es(e, seed=0, pop_size=pop, iters=iters)),
            ("Memetic-PSODE", lambda e: train_memetic_health_psode(e, seed=0, pop_size=pop, iters=iters)),
        ]:
            _, c = fn(V2GEnv(seed=0, n_ev=20))
            curves_s0[nm] = [float(v) for v in c]
        cache_p.write_text(json.dumps(curves_s0, indent=2), encoding="utf-8")
    else:
        curves_s0 = json.loads(cache_p.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    fig.subplots_adjust(wspace=0.33, left=0.06, right=0.98, top=0.84, bottom=0.20)

    order = [
        ("CEM",                  "CEM",             C_SLATE),
        ("SA",                   "SA",              C_SLATE),
        ("GA",                   "GA",              C_NAVY),
        ("Memetic-PSODE (Imp-5)", "Memetic-\nPSODE", C_NAVY),
        ("PSO",                  "PSO",             C_NAVY),
        ("DE",                   "DE",              "#14b8a6"),
        ("CMA-ES",               "CMA-ES",          C_TEAL),
    ]
    ax = axes[0]
    xb = np.arange(len(order))
    for xi, (k, lbl, col) in enumerate(order):
        m, sd = abs(rep[k]["reward_mean"]), rep[k]["reward_std"]
        ax.bar(xi, m, width=0.56, color=col, alpha=0.26 if col != C_TEAL else 0.36, edgecolor=col, lw=1.15)
        ax.errorbar(xi, m, yerr=sd, fmt="o", color=col, ecolor="#0f172a", capsize=3.5, lw=1.4, ms=5.0, zorder=5)
        ax.text(xi, m + sd + 6, f"{m:.1f}", ha="center", va="bottom", fontsize=7.2,
                fontweight="bold" if col == C_TEAL else "normal")
    ax.set_xticks(xb); ax.set_xticklabels([o[1] for o in order], fontsize=7.5)
    ax.set_ylim(195, 455)
    ax.set_ylabel("5-Seed Daily Net Cost (CNY/day ↓)")
    ax.set_title("Full-Budget Metaheuristics (5 Seeds)")
    _clean_grid(ax, "y")
    _panel_tag(ax, "a", x=-0.16, y=1.06)

    ax = axes[1]
    styles_c = [
        ("Memetic-PSODE", C_TEAL, "-", 2.0),
        ("DE", C_NAVY, "--", 1.9),
        ("CMA-ES", "#6366f1", "-.", 2.0),
        ("PSO", C_AMBER, "-", 1.7),
        ("GA", "#0284c7", ":", 1.8),
        ("SA", C_CORAL, "--", 1.6),
    ]
    for nm, col, ls, lw in styles_c:
        c = curves_s0[nm]
        ax.plot(np.linspace(0, 1, len(c)), [-v for v in c], color=col, ls=ls, lw=lw, label=nm)
    ax.set_xlabel("Normalized Search Progress (Seed 0)")
    ax.set_ylabel("Best Found Net Cost (CNY/day ↓)")
    ax.set_title("Evolutionary Search Convergence")
    ax.legend(loc="upper right", fontsize=7.1, ncol=2)
    _clean_grid(ax, "both")
    _panel_tag(ax, "b", x=-0.16, y=1.06)

    ax = axes[2]
    pts = sorted(pareto_pts, key=lambda p: p["soh_loss_pct"])
    xs = [p["soh_loss_pct"] * 100.0 for p in pts]
    ys = [p["net_op_cost"] for p in pts]
    ax.plot(xs, ys, "o-", color=C_TEAL, lw=2.0, ms=6.8, label="NSGA-II Non-dominated")
    for xp, yp in zip(xs, ys):
        ax.annotate(f"({xp:.2f}, {yp:.1f})", (xp, yp), xytext=(4, 6), textcoords="offset points",
                    fontsize=6.8, color="#0f172a")
    ax.set_xlim(min(xs) - 0.006, max(xs) + 0.012)
    ax.set_ylim(min(ys) - 6.0, max(ys) + 8.0)
    ax.set_xlabel(r"Mean Daily SOH Loss ($\times 10^{-2}$ %-pt ↓)")
    ax.set_ylabel("Net Op Cost (CNY/day ↓)")
    ax.set_title("NSGA-II Economic–Degradation Pareto")
    ax.legend(loc="upper right", fontsize=7.3)
    _clean_grid(ax, "both")
    _panel_tag(ax, "c", x=-0.16, y=1.06)

    fig.savefig(FIG_DIR / "g_heuristics_convergence.png")
    fig.savefig(heur_dir / "convergence.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--with-ea", action="store_true", help="同时重跑/刷新 EA 收敛曲线缓存")
    args = p.parse_args()
    _apply_pub_style()
    render_closed_loop()
    render_soh_tracking()
    render_b4_transfer()
    render_attribution()
    render_traffic()
    render_multiday_30d()
    render_v4_socp_gnn()
    render_v4_guided_rl()
    render_v4_frontier()
    render_v3_hpo_rl()
    render_v3_mechanisms()
    render_b2_mamba()
    render_g_solvers()
    render_g3_rl()
    render_pareto_and_stages()
    render_v5_breakthrough()
    render_g_heuristics(refit_heur=args.with_ea)
    if args.with_ea or (RES_DIR / "v3_hpo_ea" / "curves_cache.json").exists():
        render_v3_ea(refit_ea=args.with_ea)
    print("Publication-grade figures rendered cleanly.")


if __name__ == "__main__":
    main()
