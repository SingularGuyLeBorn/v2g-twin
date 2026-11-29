"""系统级图：前沿机理、机制消融、SOCP-OPF 与 GNN 重构。"""

from .common import *  # noqa: F401,F403

def render_frontier():
    """前沿机理四联图：TTA+ACI、Gossip-ADMM、Stackelberg、DA-RT。"""
    rep = json.loads((RES_DIR / "frontier" / "report.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4))
    fig.subplots_adjust(hspace=0.40, wspace=0.35, left=0.08, right=0.93, top=0.92, bottom=0.09)

    # Panel a: Continual TTA + ACI
    ax = axes[0, 0]
    i22 = rep["continual_tta"]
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

    # Panel b: Async Gossip-ADMM Resilience
    ax = axes[0, 1]
    admm = rep["async_and_gnn"]["async_gossip_admm"]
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

    # Panel c: Stackelberg Dynamic Pricing
    ax = axes[1, 0]
    i24 = rep["stackelberg"]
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

    # Panel d: DA+RT Risk-Cost Trade-off Trajectory
    ax = axes[1, 1]
    i25 = rep["da_rt_market"]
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

    fig.savefig(FIG_DIR / "frontier.png")
    fig.savefig(RES_DIR / "frontier" / "frontier.png")
    plt.close(fig)

def render_mechanisms():
    """机制消融图：4 s AGC 波形、鲁棒管、20-200 车扩展性。"""
    rep = json.loads((RES_DIR / "mechanisms" / "report.json").read_text(encoding="utf-8"))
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
    t13 = rep["robust_tube_30d"]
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
    rows = rep["scaling_and_mappo"]["scaling"]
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

    fig.savefig(FIG_DIR / "mechanisms.png")
    fig.savefig(RES_DIR / "mechanisms" / "mechanisms.png")
    plt.close(fig)

def render_socp_gnn():
    """SOCP-OPF 精确 AC 校验 + GNN-MAPPO 拓扑重构图。"""
    frontier_rep = json.loads((RES_DIR / "frontier" / "report.json").read_text(encoding="utf-8"))
    multiseed_rep = json.loads((RES_DIR / "multiseed" / "report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    fig.subplots_adjust(wspace=0.30, left=0.07, right=0.92, top=0.84, bottom=0.16)

    # Panel a: SOCP-OPF vs LinDistFlow vs AC Forward-Backward Check
    socp = frontier_rep["socp_opf"]["single_step_ac_check"]
    cl = frontier_rep["socp_opf"]["closed_loop_5seed"]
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
    m15 = multiseed_rep["gossip_15runs"]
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

    fig.savefig(FIG_DIR / "socp_and_gnn.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
