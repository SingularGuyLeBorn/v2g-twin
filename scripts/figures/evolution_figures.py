"""进化算法图：EA 收敛与 NSGA-III 帕累托、元启发式全预算对比。"""

from .common import *  # noqa: F401,F403

def render_ea_convergence(refit_ea: bool = False):
    """进化算法收敛曲线 + NSGA-III 三目标 Pareto 图。"""
    rep = json.loads((RES_DIR / "hpo_ea" / "report.json").read_text(encoding="utf-8"))
    cache_p = RES_DIR / "hpo_ea" / "curves_cache.json"

    if refit_ea or not cache_p.exists():
        env = V2GEnv(seed=0, n_ev=20, reward_shaping=False)
        cma_cfg = rep["SA-CMA-ES"]["hpo"]["best_config"]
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
    vc = [abs(t["val"]) for t in rep["SA-CMA-ES"]["trials_summary"]]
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
    pts = sorted(rep["NSGA-III"]["pareto_3obj"], key=lambda p: p["soh_loss_pct"])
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

    fig.savefig(FIG_DIR / "convergence_ea.png")
    fig.savefig(RES_DIR / "hpo_ea" / "convergence_ea.png")
    plt.close(fig)

def render_heuristics(refit_heur: bool = False):
    """元启发式全预算对比图（PSO/GA/DE/SA/CMA-ES 等）。"""
    heur_dir = RES_DIR / "heuristics"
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
        ("Memetic-PSODE", "Memetic-\nPSODE", C_NAVY),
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

    fig.savefig(FIG_DIR / "heuristics_convergence.png")
    fig.savefig(heur_dir / "convergence.png")
    plt.close(fig)
