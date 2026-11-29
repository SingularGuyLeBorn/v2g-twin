"""SOH 观测与迁移图：跟踪、跨体系迁移、序列模型对比。"""

from .common import *  # noqa: F401,F403

def render_soh_tracking():
    """SOH 跟踪图：估计值 vs 真值 + 误差分层着色。"""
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

def render_transfer():
    """跨化学体系迁移曲线：零样本/少样本 MAPE 随标定数变化。"""
    rep = json.loads((RES_DIR / "transfer" / "report.json").read_text(encoding="utf-8"))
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

    fig.savefig(FIG_DIR / "transfer_curve.png")
    fig.savefig(RES_DIR / "transfer" / "transfer_curve.png")
    plt.close(fig)


# ---------------------------------------------------------------------------

def render_mamba_seq():
    """序列模型对比图：Mamba/Transformer/CNN/MLP 在不同 L 下的 MAPE。"""
    rep = json.loads((RES_DIR / "mamba_seq" / "report.json").read_text(encoding="utf-8"))
    pg = json.loads((RES_DIR / "pg_mamba" / "report.json").read_text(encoding="utf-8"))
    hpo_mamba_rep = json.loads((RES_DIR / "hpo_mamba" / "report.json").read_text(encoding="utf-8"))
    sl_all = json.loads((RES_DIR / "mamba_seq" / "seq_len_all_models.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.83, bottom=0.22)

    models = [
        ("PG-Mamba\n(Val-Tuned)", hpo_mamba_rep["test_mape_pct"], C_TEAL),
        ("PG-Mamba\n(Default)", pg["PG-Mamba"]["mape_pct"], "#14b8a6"),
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

    fig.savefig(FIG_DIR / "mamba_seq_comparison.png")
    plt.close(fig)
