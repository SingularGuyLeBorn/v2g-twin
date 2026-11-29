"""强化学习图：算法演进、Guided-TD3、HPO 收敛。"""

from .common import *  # noqa: F401,F403

def render_rl():
    """RL 算法演进图：固定预算 vs 验证调参 vs MILP 引导。"""
    rep = json.loads((RES_DIR / "rl" / "report.json").read_text(encoding="utf-8"))
    hpo_rl_rep = json.loads((RES_DIR / "hpo_rl" / "report.json").read_text(encoding="utf-8"))
    guided_rep = json.loads((RES_DIR / "guided_rl" / "report.json").read_text(encoding="utf-8"))
    breakthrough_rep = json.loads((RES_DIR / "breakthrough" / "report.json").read_text(encoding="utf-8"))
    curves = _read_swan_curves("run-*fslyou4e/run-*.swanlab", "train_reward_500/")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))
    fig.subplots_adjust(wspace=0.24, left=0.06, right=0.98, top=0.83, bottom=0.25)

    bars = [
        ("PPO\n(500 ep)", abs(rep["PPO"]["reward_mean"]), rep["PPO"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("HRL\n(500 ep)", abs(rep["HRL"]["reward_mean"]), rep["HRL"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("SAC-Full\n(500 ep)", abs(rep["SAC-Full"]["reward_mean"]), rep["SAC-Full"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("ShieldedSAC\n(500 ep)", abs(rep["ShieldedWarmSAC"]["reward_mean"]), rep["ShieldedWarmSAC"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("TD3\n(500 ep)", abs(rep["TD3"]["reward_mean"]), rep["TD3"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("DDPG\n(500 ep)", abs(rep["DDPG"]["reward_mean"]), rep["DDPG"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("QR-DQN\n(500 ep)", abs(rep["QR-DQN"]["reward_mean"]), rep["QR-DQN"]["reward_std"], C_SLATE, "① Fixed 500-Ep Baselines"),
        ("ShieldedSAC\n(Val-Tuned)", abs(hpo_rl_rep["ShieldedWarmSAC"]["unseen_test_10_14"]["reward_mean"]),
         hpo_rl_rep["ShieldedWarmSAC"]["unseen_test_10_14"]["reward_std"], C_NAVY, "② Val-Tuned + HPO Escape"),
        ("GRU-IQN\n(Val-Tuned)", abs(hpo_rl_rep["GRU-IQN"]["unseen_test_10_14"]["reward_mean"]),
         hpo_rl_rep["GRU-IQN"]["unseen_test_10_14"]["reward_std"], C_NAVY, "② Val-Tuned + HPO Escape"),
        ("TD3\n(Val-Tuned)", abs(hpo_rl_rep["TD3"]["unseen_test_10_14"]["reward_mean"]),
         hpo_rl_rep["TD3"]["unseen_test_10_14"]["reward_std"], C_NAVY, "② Val-Tuned + HPO Escape"),
        ("Reserve-TD3\n(Soft-Gated)", abs(breakthrough_rep["reserve_guided_td3_unseen_10_14_agg"]["mean"]),
         breakthrough_rep["reserve_guided_td3_unseen_10_14_agg"]["std"], C_TEAL, "③ MILP-Guided Expert TD3"),
        ("Guided-TD3\n(TD3+BC)", abs(guided_rep["unseen_10_14_agg"]["mean"]),
         guided_rep["unseen_10_14_agg"]["std"], C_TEAL, "③ MILP-Guided Expert TD3"),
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

    fig.savefig(FIG_DIR / "rl_comparison.png")
    fig.savefig(RES_DIR / "rl" / "rl_comparison.png")
    plt.close(fig)

def render_guided_rl():
    """Guided-TD3 离线到在线评估图。"""
    rep = json.loads((RES_DIR / "guided_rl" / "report.json").read_text(encoding="utf-8"))
    hpo_rl_rep = json.loads((RES_DIR / "hpo_rl" / "report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    fig.subplots_adjust(wspace=0.30, left=0.17, right=0.97, top=0.84, bottom=0.16)

    items = [
        ("Rolling-MILP", 290.729, 6.081, C_SLATE),
        ("ShieldedWarmSAC", abs(hpo_rl_rep["ShieldedWarmSAC"]["unseen_test_10_14"]["reward_mean"]),
         hpo_rl_rep["ShieldedWarmSAC"]["unseen_test_10_14"]["reward_std"], C_NAVY),
        ("GRU-IQN", abs(hpo_rl_rep["GRU-IQN"]["unseen_test_10_14"]["reward_mean"]),
         hpo_rl_rep["GRU-IQN"]["unseen_test_10_14"]["reward_std"], C_NAVY),
        ("TD3 (Val-Tuned)", abs(hpo_rl_rep["TD3"]["unseen_test_10_14"]["reward_mean"]),
         hpo_rl_rep["TD3"]["unseen_test_10_14"]["reward_std"], C_CORAL),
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
    td3_rows = hpo_rl_rep["TD3"]["test_0_4"]["rows"]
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

    fig.savefig(FIG_DIR / "guided_rl.png")
    fig.savefig(RES_DIR / "guided_rl" / "guided_rl.png")
    plt.close(fig)

def render_hpo_rl():
    """RL 超参搜索与最优收敛曲线图。"""
    rep = json.loads((RES_DIR / "hpo_rl" / "report.json").read_text(encoding="utf-8"))
    algos = [k for k in rep if isinstance(rep[k], dict) and "test_0_4" in rep[k]]
    algos.sort(key=lambda k: abs(rep[k]["test_0_4"]["reward_mean"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    fig.subplots_adjust(wspace=0.40, left=0.22, right=0.97, top=0.86, bottom=0.14)

    y_pos = np.arange(len(algos))[::-1]
    clean_lbls = [a.replace("", "").replace("", "").replace("", "") for a in algos]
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

    fig.savefig(FIG_DIR / "hpo_rl.png")
    fig.savefig(RES_DIR / "hpo_rl" / "hpo_and_rl_v3.png")
    plt.close(fig)
