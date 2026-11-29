"""场景图：2x2 归因、交通剖面、30 天长周期对比。"""

from .common import *  # noqa: F401,F403

def render_attribution():
    """2×2 归因图：健康包络 × 损伤定价的成本分解。"""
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

def render_traffic():
    """交通层剖面图：到站窗口、排队与拥堵指标。"""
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

def render_multiday_30d():
    """30 天长周期对比图：累计收益与 SOH 衰减轨迹。"""
    rows = list(csv.DictReader((RES_DIR / "multiday" / "daily.csv").open(encoding="utf-8")))
    b5_30d = json.loads((RES_DIR / "dynamic_twin" / "report.json").read_text(encoding="utf-8"))["multiday_30d_b5"]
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
        soh_pct = b5_30d[k]["soh_curve_pct"]
        ax2.plot(days, soh_pct, color=col, ls=ls, lw=2.2, label=lbl)
    r0_c = b5_30d["CausalAGC+DynShield"]["r0_curve_mohm"]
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
