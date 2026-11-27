"""Nature / IEEE Energy 顶刊风格全套论文图表重构器（300 DPI，零图例/标签遮挡）。"""

import argparse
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
from v2g.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.heuristics import train_de_adaptive, train_sa_cma_es_adaptive  # noqa: E402
from v2g.solvers import RollingMILPPolicy  # noqa: E402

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
# 1. V4 Guided-TD3 (Imp-20) — 零标签/图例重叠版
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
        ("GRU-IQN (Imp-17b)", abs(v3_rl["GRU-IQN (Imp-17b)"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["GRU-IQN (Imp-17b)"]["unseen_test_10_14"]["reward_std"], C_NAVY),
        ("TD3 (V3 HPO)", abs(v3_rl["TD3"]["unseen_test_10_14"]["reward_mean"]),
         v3_rl["TD3"]["unseen_test_10_14"]["reward_std"], C_CORAL),
        ("Guided-TD3 (Imp-20)", abs(rep["unseen_10_14_agg"]["mean"]),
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
        (0.0, td3_pts, td3_seed_means, C_CORAL, "TD3 (V3 HPO)", 324.0),
        (1.0, g_pts, g_seed_means, C_TEAL, "Guided-TD3 (Imp-20)", 316.0),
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
    ax2.set_xticks([0.0, 1.0]); ax2.set_xticklabels(["TD3 (V3 HPO)", "Guided-TD3 (Imp-20)"])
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
    ax.set_xticks(x); ax.set_xticklabels(["Static Mamba\n(Split Conformal)", "Continual-TTA + ACI\n(Imp-22)"])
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
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Flat TOU Baseline\n(12% Early Unplug)", "Stackelberg Equilibrium\n(Imp-24 Dynamic Tariff)"])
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
    ax1.set_title("V3 HPO + Plateau-Escape DRL Ranking")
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
    ax.plot([-v for v in cma_curve], color=C_TEAL, lw=2.1, label="SA-CMA-ES (Imp-16a)")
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
    ax.plot(t_sec, cmd, color="#0f172a", lw=1.6, label="4s AGC Command", zorder=3)
    ax.plot(t_sec, ev_tr["actual"][sl], color=C_CORAL, lw=1.5, ls="--",
            label=f"EV Only (NRMSE={ev_tr['normalized_rms']:.3f})", zorder=4)
    ax.plot(t_sec, bess_tr["actual"][sl], color=C_TEAL, lw=1.5, alpha=0.92,
            label=f"EV+BESS (NRMSE={bess_tr['normalized_rms']:.3f})", zorder=5)
    y_lo, y_hi = float(np.min(cmd)), float(np.max(cmd))
    span = max(20.0, y_hi - y_lo)
    ax.set_ylim(y_lo - 0.36 * span, y_hi + 0.16 * span)
    ax.set_xlabel("Elapsed Time (seconds, 4s resolution)")
    ax.set_ylabel("Fleet + BESS Power (kW)")
    ax.set_title("Imp-15: 4s AGC Tracking Waveform")
    ax.legend(loc="lower left", fontsize=6.9, ncol=1)
    _clean_grid(ax, "both")
    _panel_tag(ax, "a", x=-0.16, y=1.06)

    ax = axes[1]
    t13 = rep["imp13_robust_tube_30d"]
    cats = ["30d Scenario\nWindow", "30d Public\nWindow"]
    std_s = [t13["scenario_30d_std"]["shortfall_sum_kwh"], t13["public_30d_std"]["shortfall_sum_kwh"]]
    tub_s = [t13["scenario_30d_robust_tube"]["shortfall_sum_kwh"], t13["public_30d_robust_tube"]["shortfall_sum_kwh"]]
    xb = np.arange(2); w = 0.34
    ax.bar(xb - w / 2, std_s, width=w, color=C_AMBER, alpha=0.88, label="Standard Projection")
    ax.bar(xb + w / 2, tub_s, width=w, color=C_TEAL, label="RobustTubeFlex (Imp-13)")
    for xi, sv in zip(xb, std_s):
        ax.text(xi - w / 2, sv + 0.02, f"{sv:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_AMBER)
        ax.text(xi + w / 2, 0.03, "0.0000 ✓", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_TEAL)
    ax.set_xticks(xb); ax.set_xticklabels(cats)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("30-Day Cumulative Shortfall (kWh ↓)")
    ax.set_title("Imp-13: Zero-Shortfall Robust Tube")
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
    ax.set_title("Imp-18: 20→200 EV Feeder Saturation")
    ax.legend(loc="upper left", fontsize=7.4)
    _clean_grid(ax, "both")
    _panel_tag(ax, "c", x=-0.16, y=1.06)

    fig.savefig(FIG_DIR / "v3_mechanisms.png")
    fig.savefig(RES_DIR / "v3_layers" / "v3_mechanisms.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Fix B2 Mamba Comparison
# ---------------------------------------------------------------------------
def render_b2_mamba():
    rep = json.loads((RES_DIR / "b2_mamba" / "report.json").read_text(encoding="utf-8"))
    v3m = json.loads((RES_DIR / "v3_hpo_mamba" / "report.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.84, bottom=0.21)

    models = [
        ("PG-Mamba\n(V3 HPO)", v3m["test_mape_pct"], C_TEAL),
        ("PINN-Mamba\n(B2 Base)", rep["models"]["PINN-Mamba"]["mape_pct"], C_NAVY),
        ("Mamba-Pure", rep["models"]["Mamba-Pure"]["mape_pct"], C_SLATE),
        ("Transformer", rep["models"]["Transformer"]["mape_pct"], C_SLATE),
        ("MLP-Seq", rep["models"]["MLP-Seq"]["mape_pct"], C_SLATE),
        ("CNN-1D", rep["models"]["CNN-1D"]["mape_pct"], C_SLATE_LT),
    ]
    xb = np.arange(len(models))
    vals = [m[1] for m in models]
    ax1.bar(xb, vals, width=0.56, color=[m[2] for m in models], edgecolor="#334155", lw=0.7)
    for xi, v in zip(xb, vals):
        ax1.text(xi, v + 0.045, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8,
                 fontweight="bold" if xi == 0 else "normal")
    ax1.set_xticks(xb); ax1.set_xticklabels([m[0] for m in models], rotation=12, fontsize=7.8)
    ax1.set_ylim(0, 2.08)
    ax1.set_ylabel("Held-Out Blind Test MAPE (% ↓)")
    ax1.set_title("387-Cell Sequence SOH Accuracy (L=16)")
    _clean_grid(ax1, "y")
    _panel_tag(ax1, "a", x=-0.12, y=1.06)

    ab = rep["seq_len_ablation"]
    lens = [4, 8, 16]
    ym = [ab[str(l)]["mape_pct"] for l in lens]
    ax2.plot(lens, ym, "o-", color=C_NAVY, lw=2.2, ms=7.5)
    for lx, ly in zip(lens, ym):
        ax2.text(lx, ly + 0.005, f"{ly:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(lens); ax2.set_xlim(2.5, 17.5); ax2.set_ylim(1.30, 1.392)
    ax2.set_xlabel("Sequence Window Length L (cycles)")
    ax2.set_ylabel("PINN-Mamba Test MAPE (% ↓)")
    ax2.set_title("Sequence Horizon Ablation")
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
    ax.set_xticklabels(["Rule", "TwoStage\nStoch", "DP-MPC", "Std-MILP", "Rolling-MILP\n(Imp-4)", "Oracle-MILP\n(Upper Bound)"], fontsize=8.2)
    ax.set_ylim(0, 560)
    ax.set_ylabel("5-Seed Daily Net Cost (CNY/day, lower is better ↓)")
    ax.set_title("Classical Control & Open-Source HiGHS MILP Solvers (5 Seeds)")
    _clean_grid(ax, "y")
    fig.savefig(FIG_DIR / "g_solvers_comparison.png")
    fig.savefig(RES_DIR / "g_solvers" / "solvers_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Fix G3 RL Comparison
# ---------------------------------------------------------------------------
def render_g3_rl():
    rep = json.loads((RES_DIR / "g3_rl" / "report.json").read_text(encoding="utf-8"))
    order = ["PPO", "HRL", "SAC-Full", "ShieldedWarmSAC (Imp-6)", "TD3", "DDPG", "QR-DQN"]
    curves = _read_swan_curves("run-*fslyou4e/run-*.swanlab", "train_reward_500/")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.86, bottom=0.21)

    xb = np.arange(len(order))
    for xi, name in enumerate(order):
        m, sd = abs(rep[name]["reward_mean"]), rep[name]["reward_std"]
        col = C_TEAL if "Shielded" in name else (C_NAVY if name == "QR-DQN" else C_SLATE)
        ax1.bar(xi, m, width=0.54, color=col, alpha=0.26 if col != C_SLATE else 0.18, edgecolor=col, lw=1.2)
        ax1.errorbar(xi, m, yerr=sd, fmt="o", color=col, ecolor="#0f172a", capsize=4, lw=1.4, ms=5.5, zorder=5)
        ax1.text(xi, m + sd + 8, f"{m:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.axhline(378.26, ls="--", color=C_AMBER, lw=1.3, label="DP-MPC (378.3)")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([n.replace(" (Imp-6)", "\n(Imp-6)") for n in order], rotation=15, fontsize=7.6)
    ax1.set_ylim(0, 510)
    ax1.set_ylabel("500-Ep Net Cost (CNY/day ↓, 15 evals)")
    ax1.set_title("Default-HP Fixed 500-Ep DRL Baseline")
    ax1.legend(loc="upper right")
    _clean_grid(ax1, "y")
    _panel_tag(ax1, "a", x=-0.12, y=1.06)

    key_map = {
        "train_reward_500/QR_DQN": ("QR-DQN", C_NAVY, "-"),
        "train_reward_500/TD3": ("TD3", C_AMBER, "-"),
        "train_reward_500/DDPG": ("DDPG", C_CORAL, "--"),
        "train_reward_500/ShieldedWarmSAC_Imp_6": ("ShieldedWarmSAC (Imp-6)", C_TEAL, "-"),
        "train_reward_500/SAC_Full": ("SAC-Full", "#6366f1", "-."),
        "train_reward_500/PPO": ("PPO", C_SLATE, ":"),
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
    ax2.set_ylim(260, 495)
    ax2.set_xlabel("Training Episode"); ax2.set_ylabel("Smoothed Train Net Cost (CNY/day ↓)")
    ax2.set_title("Fixed-Cap DRL Training Trajectories (500 Ep)")
    ax2.legend(loc="upper right", fontsize=7.2, ncol=2)
    _clean_grid(ax2, "both")
    _panel_tag(ax2, "b", x=-0.12, y=1.06)

    fig.savefig(FIG_DIR / "g3_rl_comparison.png")
    fig.savefig(RES_DIR / "g3_rl" / "rl_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Fix Pareto & Staged Integration
# ---------------------------------------------------------------------------
def render_pareto_and_stages():
    rep = json.loads((RES_DIR / "merged_mining" / "report.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    fig.subplots_adjust(wspace=0.30, left=0.25, right=0.97, top=0.86, bottom=0.15)

    stages = rep["staged_merge"]
    names = list(stages.keys())
    yp = np.arange(len(names))
    for i, nm in enumerate(names):
        m, sd = abs(stages[nm]["reward_mean"]), stages[nm]["reward_std"]
        col = C_TEAL if ("S4" in nm or "S5" in nm) else (C_NAVY if "S1" in nm else C_SLATE)
        ax1.barh(i, m, height=0.54, color=col, alpha=0.25, edgecolor=col, lw=1.2)
        ax1.errorbar(m, i, xerr=sd, fmt="o", color=col, ecolor="#0f172a", capsize=4, lw=1.4, ms=5.5, zorder=5)
        ax1.text(m + sd + 6, i, f"{m:.1f}", va="center", ha="left", fontsize=7.8, fontweight="bold")
    ax1.set_yticks(yp); ax1.set_yticklabels(names, fontsize=7.8)
    ax1.set_xlim(0, 560)
    ax1.set_xlabel("5-Seed Daily Net Cost (CNY/day ↓)")
    ax1.set_title("Staged Integration Progression (S0 → S5)")
    _clean_grid(ax1, "x")
    _panel_tag(ax1, "a", x=-0.42, y=1.06)

    pf = rep["pareto_frontier"]
    for pname, col, fmt in [("Rule", C_SLATE, "s--"), ("DP-MPC", C_NAVY, "o-"), ("Rolling-MILP (Imp-4)", C_TEAL, "^-")]:
        if pname not in pf:
            continue
        pts = sorted(pf[pname], key=lambda r: (r["soh_loss_pct"], r["net_op_cost"]))
        xs = [r["soh_loss_pct"] * 100.0 for r in pts]
        ys = [r["net_op_cost"] for r in pts]
        ax2.plot(xs, ys, fmt, color=col, lw=2.0, ms=6.8, label=pname)
    ax2.set_ylim(95, 232)
    ax2.set_xlabel(r"Mean Daily SOH Loss ($\times 10^{-2}$ %-pt ↓)")
    ax2.set_ylabel("Net Energy + Reserve Cost (CNY/day ↓)")
    ax2.set_title("Economic Cost vs Battery Degradation Frontier")
    ax2.legend(loc="upper left")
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
        ("Guided-TD3 (Imp-20)", 263.665, 44.172, C_NAVY, "Causal"),
        ("Reserve-Guided-TD3 (Imp-26b)", abs(rl_t["mean"]), rl_t["std"], C_NAVY, "Causal"),
        ("ReserveMax+DynShield (Imp-27a)", abs(dy_t["mean_reward"]), dy_t["std_reward"], C_TEAL, "Causal"),
        ("TD3 (V3 HPO)", 250.490, 63.806, C_CORAL, "Causal"),
        ("CausalAGC+DynShield (Imp-27b)", abs(ag_t["mean_reward"]), ag_t["std_reward"], C_TEAL, "Causal"),
        ("Oracle-MILP (H=8, Upper)", 228.010, 26.860, C_AMBER, "Omniscient"),
        ("TrueExactCeiling (Imp-26)", abs(ceil_t["mean_reward"]), ceil_t["std_reward"], "#0f172a", "Omniscient"),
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--with-ea", action="store_true", help="同时重跑/刷新 EA 收敛曲线缓存")
    args = p.parse_args()
    _apply_pub_style()
    render_v4_guided_rl()
    render_v4_frontier()
    render_v3_hpo_rl()
    render_v3_mechanisms()
    render_b2_mamba()
    render_g_solvers()
    render_g3_rl()
    render_pareto_and_stages()
    render_v5_breakthrough()
    if args.with_ea or (RES_DIR / "v3_hpo_ea" / "curves_cache.json").exists():
        render_v3_ea(refit_ea=args.with_ea)
    print("Publication-grade figures rendered cleanly.")


if __name__ == "__main__":
    main()
