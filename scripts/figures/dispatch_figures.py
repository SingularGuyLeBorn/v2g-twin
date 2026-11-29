"""调度与突破图：闭环日曲线、求解器对比、物理上限突破、帕累托 staged。"""

from .common import *  # noqa: F401,F403

def render_closed_loop():
    """闭环日曲线图：价格/功率/SOC/电压四联面板。"""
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

def render_solvers():
    """求解器家族对比图：收益-缺口散点与耗时。"""
    rep = json.loads((RES_DIR / "solvers" / "report.json").read_text(encoding="utf-8"))
    order = ["Rule", "TwoStage-Stoch", "DP-MPC", "Std-MILP", "Rolling-MILP", "Oracle-MILP"]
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
    fig.savefig(FIG_DIR / "solvers_comparison.png")
    fig.savefig(RES_DIR / "solvers" / "solvers_comparison.png")
    plt.close(fig)

def render_breakthrough():
    """物理上限与因果突破对比图（天花板 vs 各因果控制器）。"""
    rep = json.loads((RES_DIR / "breakthrough" / "report.json").read_text(encoding="utf-8"))
    r27 = json.loads((RES_DIR / "causal_shield" / "report.json").read_text(encoding="utf-8"))
    ceil_t = rep["true_exact_ceiling"]["test_0_4"]
    ceil_u = rep["true_exact_ceiling"]["unseen_10_14"]
    r8_t = rep["causal_solvers"]["Rolling-MILP (H=8)"]["test_0_4"]
    r8_u = rep["causal_solvers"]["Rolling-MILP (H=8)"]["unseen_10_14"]
    st_t = r27["solvers_eval"]["ReserveMax-MILP (StaticTube)"]["test_0_4"]
    dy_t = r27["solvers_eval"]["ReserveMax-MILP+DynShield"]["test_0_4"]
    dy_u = r27["solvers_eval"]["ReserveMax-MILP+DynShield"]["unseen_10_14"]
    ag_t = r27["solvers_eval"]["CausalAGC-ReserveMax+DynShield"]["test_0_4"]
    ag_u = r27["solvers_eval"]["CausalAGC-ReserveMax+DynShield"]["unseen_10_14"]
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

    fig.savefig(FIG_DIR / "ceiling_breakthrough.png")
    fig.savefig(RES_DIR / "breakthrough" / "ceiling_breakthrough.png")
    fig.savefig(RES_DIR / "causal_shield" / "ceiling_breakthrough.png")
    plt.close(fig)


# ---------------------------------------------------------------------------

def _staged_and_pareto_cache():
    """读取/构建 staged 集成与 Pareto 前沿的缓存数据。"""
    cache_p = RES_DIR / "causal_pareto" / "causal_agc_pareto.json"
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
    """Pareto 前沿 + 分阶段集成收益图。"""
    rep = json.loads((RES_DIR / "causal_pareto" / "report.json").read_text(encoding="utf-8"))
    v5p = _staged_and_pareto_cache()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.subplots_adjust(wspace=0.28, left=0.25, right=0.97, top=0.86, bottom=0.15)

    stages = rep["staged_merge"]
    items = [(k.replace("", "").replace("", ""), abs(stages[k]["reward_mean"]), stages[k]["reward_std"]) for k in stages]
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
    for pname, disp_lbl, col, fmt in [("DP-MPC", "DP-MPC", C_NAVY, "o-"), ("Rolling-MILP", "Rolling-MILP", C_AMBER, "^--")]:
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
    fig.savefig(RES_DIR / "causal_pareto" / "pareto_and_stages.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
