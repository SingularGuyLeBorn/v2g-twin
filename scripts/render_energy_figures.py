"""渲染 Energy 期刊投稿级 300 DPI 全部 7 张插图（英文图面标注，中文代码注释）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from v2g.core.paths import DATA_DIR

ROOT = DATA_DIR.parent
RES_DIR = ROOT / "results" / "energy_paper"
FIG_DIR = ROOT / "paper" / "figures"

# Elsevier / Energy 期刊统一排版字号与网格样式
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

COLORS = {
    "Safe-RL": "#1f5a99",
    "GNN-MAPPO": "#178a68",
    "KF-Rolling": "#d95f02",
    "AE-Kalman": "#d95f02",
    "G-MPC": "#7570b3",
    "SSD": "#e7298a",
    "ARO": "#a6761d",
    "Vanilla-SAC": "#c0392b",
    "No-Kalman": "#7f8c8d",
}


def fig1_architecture():
    """图 1：全年三时间尺度健康感知车–算–网协同架构示意图。"""
    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    ax.set_xlim(-0.55, 11.15)
    ax.set_ylim(0.0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.20, title, ha="center", va="top", fontsize=9.3, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top", fontsize=8.0, color="#222", linespacing=1.34)

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, rad=0.0, color="#333"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=1.4,
                            connectionstyle=f"arc3,rad={rad}"),
        )
        if label:
            mx = (x1 + x2) / 2 if lx is None else lx
            my = (y1 + y2) / 2 if ly is None else ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.6, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    ax.text(5.55, 5.42, "Three-Timescale Full-Year (365-Day) Health-Aware EV–Edge-Service–Grid Architecture",
            ha="center", va="top", fontsize=11.5, fontweight="bold", color="#102a43")

    # Slow Annual Loop (top left)
    box(0.35, 3.85, 4.75, 1.22,
        "Slow Annual Loop (d = 1 ... 365 Days, 4 Seasons)",
        "• Shenzhen UrbanEV (181 d measured) + 365 d Open-Meteo (4.7–36.9 °C)\n"
        "• Battery Digital Twin: ECM + Dual-EKF + PINN/PG-Mamba SOH\n"
        "• XJTU Cycle Aging + Stanford Arrhenius Calendar Aging (No Reset)",
        "#eef6fc", "#1f5a99", "#102a43")

    # Upper Day-Ahead Layer (top right)
    box(6.15, 3.85, 4.80, 1.22,
        "Mid-Scale Upper Layer: Day-Ahead CVaR Health Envelope",
        "• Forecast-Centered Residual Scenarios + Health/Thermal Derating\n"
        "• CVaR (alpha = 0.90) + Kalman-Filtered Cooperative PSO Search\n"
        "• Publishes ZEA Corridor u^DA (Refs, Reserves, Migration, V2G Bounds)",
        "#fef7ec", "#d95f02", "#7c2d12")

    # Lower Real-Time Safe-RL Layer (middle left)
    box(0.35, 1.78, 4.75, 1.48,
        "Fast Lower Layer: Real-Time Safe-RL / GNN-MAPPO Rolling",
        "• Noisy ZEA Telemetry -> Kalman + Dual-EKF Belief State x_hat\n"
        "• Centralized CVaR-SAC (16-Quantile) & Distributed GNN-MAPPO\n"
        "• Graph Message Passing over IEEE 33-Bus Feeder Adjacency\n"
        "• Fast Online Inference (~2.0–2.7 ms/slot; 4× faster than G-MPC)",
        "#ecf9f3", "#178a68", "#064e3b")

    # Two-Stage Hard Safety Layer (middle right)
    box(6.15, 1.78, 4.80, 1.48,
        "Two-Stage Hard Safety Layer & AC Power-Flow Audit",
        "• Stage 1: Analytical Projection onto Published ZEA Corridor u^DA\n"
        "  & Battery Thermal/SOC Shield + Shared Feeder Limit U_tot\n"
        "• Stage 2: LinDistFlow Check + Voltage-Sensitivity HiGHS Relief LP\n"
        "• Offline Audit: 8,760-h Exact Forward–Backward Sweep AC Flow",
        "#f6f0fb", "#7570b3", "#3b0764")

    # Physical Plant (bottom full width)
    box(0.35, 0.15, 10.60, 1.05,
        "Physical Urban Plant: 10–20 ZEAs on Modified 20 kV IEEE 33-Bus Distribution Feeder",
        "Bidirectional EV/V2G Hubs (SOH, SOC, T_cell, R_0)  +  Edge-Service Units (FDL, BDL Backlog Q_B, IDL Migration, VFC)  ->  Single-Source Ledger",
        "#f8fafc", "#475569", "#0f172a")

    arrow(5.10, 4.46, 6.15, 4.46, "SOH h_d,\nT_amb, R_0", lx=5.62, ly=4.74, color="#1f5a99")
    arrow(8.55, 3.85, 8.55, 3.26, "Envelope u^DA", lx=9.30, ly=3.56, color="#d95f02")
    arrow(6.15, 3.92, 5.10, 3.18, "Anchors\nu^DA, x_bar", lx=5.62, ly=3.55, color="#d95f02")
    arrow(5.10, 2.52, 6.15, 2.52, "Raw Action\na_tilde", lx=5.62, ly=2.82, color="#178a68")
    arrow(8.55, 1.78, 8.55, 1.20, "Admissible u^set", lx=9.38, ly=1.49, color="#7570b3")
    arrow(2.72, 1.20, 2.72, 1.78, "Noisy Obs y_t", lx=3.45, ly=1.49, color="#475569")
    # Clean far-left vertical feedback line outside all boxes
    ax.plot([0.35, -0.18, -0.18, 0.35], [0.68, 0.68, 4.46, 4.46], color="#b91c1c", lw=1.5)
    ax.annotate("", xy=(0.35, 4.46), xytext=(0.15, 4.46),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="#b91c1c", lw=1.5))
    ax.text(-0.32, 2.58, "365-Day SOH & R_0 Feedback", ha="center", va="center", rotation=90,
            fontsize=8.0, color="#b91c1c", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "energy_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig2_seasonal_envelopes(ca):
    """图 2：夏季热浪与冬季典型日日前包络及实时需求–实发轨迹对比。"""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), sharex=True)
    hours = np.arange(24)
    d_sum = str(ca["rep_days"]["Summer"])
    d_win = str(ca["rep_days"]["Winter"])

    panels = [
        (axes[0, 0], d_sum, "ev", "(a) Summer Heatwave Day: EV / V2G (kW)"),
        (axes[0, 1], d_sum, "svc", "(b) Summer Heatwave Day: Edge Service (unit/h)"),
        (axes[1, 0], d_win, "ev", "(c) Winter Day (Measured 181 d): EV / V2G (kW)"),
        (axes[1, 1], d_win, "svc", "(d) Winter Day (Measured 181 d): Edge Service"),
    ]
    for ax, dk, kind, title in panels:
        tr_s = ca["traces_safe_rl"][dk]
        tr_a = ca["traces_ae"][dk]
        if kind == "ev":
            ax.fill_between(hours, tr_s["ev_lo"], tr_s["ev_hi"], color="#cfe2f3", alpha=0.55, label="DA Health Envelope")
            ax.plot(hours, tr_s["ev_req"], "--", color="#555", lw=1.2, label="Realized Request")
            ax.plot(hours, tr_s["ev_ref"], ":", color="#1f5a99", lw=1.2, label="DA Reference")
            ax.plot(hours, tr_a["ev_served"], "-s", ms=3.0, lw=1.3, color=COLORS["KF-Rolling"], label="KF-Rolling Served")
            net_safe = np.array(tr_s["ev_served"]) - np.array(tr_s["ev_v2g"])
            ax.plot(hours, net_safe, "-o", ms=3.2, lw=1.6, color=COLORS["Safe-RL"], label="Safe-RL Net Power")
            ax.set_ylabel("Power (kW)")
        else:
            ax.fill_between(hours, np.maximum(0, np.array(tr_s["svc_ref"]) * 0.65), tr_s["svc_hi"],
                            color="#d5f0e5", alpha=0.55, label="DA Service Corridor")
            ax.plot(hours, tr_s["svc_req"], "--", color="#555", lw=1.2, label="Realized Workload")
            ax.plot(hours, tr_s["svc_ref"], ":", color="#178a68", lw=1.2, label="DA Reference")
            ax.plot(hours, tr_a["svc_served"], "-s", ms=3.0, lw=1.3, color=COLORS["KF-Rolling"], label="KF-Rolling Served")
            ax.plot(hours, tr_s["svc_served"], "-o", ms=3.2, lw=1.6, color=COLORS["Safe-RL"], label="Safe-RL Served")
            ax.set_ylabel("Workload (unit/h)")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([0, 4, 8, 12, 16, 20, 23])

    axes[1, 0].set_xlabel("Hour of Day (h)")
    axes[1, 1].set_xlabel("Hour of Day (h)")
    axes[0, 0].legend(loc="upper left", ncol=2, frameon=True, framealpha=0.88)
    axes[0, 1].legend(loc="upper left", ncol=2, frameon=True, framealpha=0.88)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_a_seasonal_envelopes.png", bbox_inches="tight")
    plt.close(fig)


def fig3_annual_365d(ca):
    """图 3：全年 12 个月运行成本、深圳实测气温及循环/Arrhenius 日历 SOH 退化拆分。"""
    m = ca["monthly"]
    months = [x["month"] for x in m]
    x = np.arange(len(months))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # (a) Monthly Cost + Ambient Temperature
    w = 0.27
    ax1.bar(x - w, [r["ae_cost_kcny"] for r in m], width=w, color=COLORS["KF-Rolling"], alpha=0.88, label="KF-Rolling")
    ax1.bar(x, [r["marl_cost_kcny"] for r in m], width=w, color=COLORS["GNN-MAPPO"], alpha=0.88, label="GNN-MAPPO")
    ax1.bar(x + w, [r["safe_cost_kcny"] for r in m], width=w, color=COLORS["Safe-RL"], alpha=0.92, label="Safe-RL (Proposed)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(months)
    ax1.set_ylim(0, 7900)
    ax1.set_ylabel("Monthly Operating Cost (kCNY)")
    ax1.set_title("(a) Monthly Cost & Shenzhen Ambient Temperature", fontweight="bold")

    ax1t = ax1.twinx()
    ax1t.spines["top"].set_visible(False)
    ax1t.plot(x, [r["temp_mean_c"] for r in m], "-o", color="#c0392b", lw=1.7, ms=4.0, label="Mean Ambient Temp (°C)")
    ax1t.set_ylabel("Mean Ambient Temp (°C)", color="#c0392b")
    ax1t.tick_params(axis="y", labelcolor="#c0392b")
    ax1t.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, ncol=2, frameon=True, framealpha=0.9)

    # (b) Monthly Cycle vs Calendar Fade + Cumulative SOH Curve
    cyc_s = np.array([r["safe_soh_cycle_pt"] for r in m])
    cal_s = np.array([r["safe_soh_cal_pt"] for r in m])
    ax2.bar(x, cyc_s, width=0.52, color="#3b82f6", alpha=0.85, label="Safe-RL Cycle Fade (pt/mo)")
    ax2.bar(x, cal_s, width=0.52, bottom=cyc_s, color="#f59e0b", alpha=0.85, label="Safe-RL Calendar Fade (pt/mo)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(months)
    ax2.set_ylabel("Monthly SOH Fade (SOH pt)")
    ax2.set_title("(b) 365-Day SOH Evolution (Cycle vs. Arrhenius Calendar)", fontweight="bold")

    ax2t = ax2.twinx()
    ax2t.spines["top"].set_visible(False)
    ax2t.plot(x, [r["ae_soh_end"] * 100 for r in m], "--s", color=COLORS["KF-Rolling"], lw=1.5, ms=3.5, label="KF-Rolling Fleet SOH (%)")
    ax2t.plot(x, [r["safe_soh_end"] * 100 for r in m], "-o", color=COLORS["Safe-RL"], lw=1.8, ms=4.0, label="Safe-RL Fleet SOH (%)")
    ax2t.set_ylabel("Fleet Mean SOH (%)")
    ax2t.grid(False)
    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2t.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_a_annual_365d.png", bbox_inches="tight")
    plt.close(fig)


def fig4_spatiotemporal(ca):
    """图 4：10 个零排放区（ZEA）24 小时时空负荷注入与跟踪误差热力图。"""
    dk = str(ca["rep_days"]["Summer"])
    req = np.array(ca["traces_safe_rl"][dk]["p_req_zone"]).T  # (10, 24)
    inj_ae = np.array(ca["traces_ae"][dk]["p_inj_zone"]).T
    inj_sf = np.array(ca["traces_safe_rl"][dk]["p_inj_zone"]).T
    err_ae = np.abs(req - inj_ae)
    err_sf = np.abs(req - inj_sf)
    vmax_err = float(max(err_ae.max(), err_sf.max()))

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), sharey=True)
    im0 = axes[0].imshow(req, aspect="auto", cmap="viridis", origin="lower")
    axes[0].set_title("(a) Requested Zonal Injection (kW)", fontweight="bold")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(err_ae, aspect="auto", cmap="magma", origin="lower", vmin=0, vmax=vmax_err)
    axes[1].set_title(f"(b) KF-Rolling Mismatch (MAE={err_ae.mean():.1f} kW)", fontweight="bold")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(err_sf, aspect="auto", cmap="magma", origin="lower", vmin=0, vmax=vmax_err)
    axes[2].set_title(f"(c) Safe-RL Mismatch (MAE={err_sf.mean():.1f} kW)", fontweight="bold")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xlabel("Hour of Day (h)")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.grid(False)
    axes[0].set_yticks(np.arange(10))
    axes[0].set_yticklabels([f"ZEA {i+1}" for i in range(10)])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_a_spatiotemporal_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def fig5_sensitivity(cb):
    """图 5：CVaR 置信度 alpha、电池折寿单价 V_loss 与 ICT 量测噪声三组敏感度曲线。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))

    # (a) CVaR alpha
    sa = cb["sensitivity_alpha"]
    al = [r["alpha"] for r in sa]
    axes[0].plot(al, [r["mean_daily_cost"] for r in sa], "-o", color=COLORS["Safe-RL"], lw=1.8, label="Mean Cost (CNY/d)")
    axes[0].plot(al, [r["cvar90_daily_cost"] for r in sa], "--s", color="#c0392b", lw=1.6, label="CVaR_0.90 (CNY/d)")
    axes[0].set_xlabel(r"CVaR Confidence Level $\alpha$")
    axes[0].set_ylabel("Daily Cost (CNY/day)")
    axes[0].set_title(r"(a) Risk Confidence $\alpha$ Trade-off", fontweight="bold")
    axes[0].legend(loc="best", fontsize=7.8)

    # (b) V_loss
    sv = cb["sensitivity_vloss"]
    vm = [r["v_loss_mult"] for r in sv]
    axes[1].plot(vm, [r["ae_mean_cost"] for r in sv], "--s", color=COLORS["KF-Rolling"], lw=1.6, label="KF-Rolling Cost")
    axes[1].plot(vm, [r["safe_mean_cost"] for r in sv], "-o", color=COLORS["Safe-RL"], lw=1.8, label="Safe-RL Cost")
    axes[1].set_xlabel(r"Degradation Valuation Multiplier ($V_{\mathrm{loss}}$)")
    axes[1].set_ylabel("Daily Cost (CNY/day)")
    axes[1].set_title("(b) Battery Aging Valuation Sweep", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=7.8)

    # (c) Observation noise
    sn = cb["sensitivity_noise"]
    ns = [r["noise_scale"] for r in sn]
    axes[2].plot(ns, [r["no_kalman_cost"] for r in sn], ":^", color=COLORS["No-Kalman"], lw=1.6, label="No-Filter")
    axes[2].plot(ns, [r["ae_kalman_cost"] for r in sn], "--s", color=COLORS["KF-Rolling"], lw=1.6, label="KF-Rolling")
    axes[2].plot(ns, [r["safe_rl_cost"] for r in sn], "-o", color=COLORS["Safe-RL"], lw=1.8, label="Belief + Safe-RL")
    axes[2].set_xlabel(r"Observation Noise Scale ($\sigma_{\mathrm{obs}}$)")
    axes[2].set_ylabel("Daily Cost (CNY/day)")
    axes[2].set_title("(c) ICT Measurement Noise Robustness", fontweight="bold")
    axes[2].legend(loc="center right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_b_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def fig6_benchmarks(cc):
    """图 6：夏季极端压力日多基准逐小时对比轨迹与多随机种子 RL 收敛曲线。"""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4))
    hours = np.arange(24)
    tr = cc["stress_traces"]
    methods = ["SSD", "ARO", "AE-Kalman", "G-MPC", "Vanilla-SAC", "GNN-MAPPO", "Safe-RL"]

    for m in methods:
        lbl = "KF-Rolling" if m == "AE-Kalman" else m
        ls = "-" if m in ("Safe-RL", "GNN-MAPPO") else "--"
        lw = 1.9 if m == "Safe-RL" else (1.6 if m == "GNN-MAPPO" else 1.2)
        axes[0, 0].plot(hours, tr[m]["ev_unserved"], ls, lw=lw, color=COLORS[m], label=lbl)
        axes[0, 1].plot(hours, tr[m]["bdl_backlog"], ls, lw=lw, color=COLORS[m], label=lbl)
        axes[1, 0].plot(hours, np.cumsum(tr[m]["slot_cost"]) / 1000.0, ls, lw=lw, color=COLORS[m], label=lbl)

    axes[0, 0].set_title("(a) Hourly EV Unserved Demand (Summer Stress Day)", fontweight="bold")
    axes[0, 0].set_ylabel("Unserved EV (kWh)")
    axes[0, 1].set_title("(b) Hourly Mean BDL Service Backlog", fontweight="bold")
    axes[0, 1].set_ylabel("BDL Backlog (unit)")
    axes[1, 0].set_title("(c) Cumulative Daily Operating Cost", fontweight="bold")
    axes[1, 0].set_ylabel("Cumulative Cost (kCNY)")
    axes[1, 0].set_xlabel("Hour of Day (h)")

    # (d) Multi-seed RL Training Curves
    tc = cc["train_curves"]
    for m_key, label in [("Vanilla-SAC", "Vanilla-SAC (Unshielded)"), ("GNN-MAPPO", "GNN-MAPPO (Distributed)"), ("Safe-RL", "Safe-RL (Centralized)")]:
        runs = tc[m_key]
        xs = np.array([pt["episode"] for pt in runs[0]])
        ys = np.array([[pt["daily_cost"] / 1000.0 for pt in r] for r in runs])
        mean_y = ys.mean(axis=0)
        std_y = ys.std(axis=0)
        axes[1, 1].plot(xs, mean_y, "-o", ms=2.8, lw=1.7, color=COLORS[m_key], label=label)
        axes[1, 1].fill_between(xs, mean_y - std_y, mean_y + std_y, color=COLORS[m_key], alpha=0.18)

    axes[1, 1].set_title("(d) Multi-Seed RL Convergence (Mean ± 1 SD)", fontweight="bold")
    axes[1, 1].set_xlabel("Training Episode")
    axes[1, 1].set_ylabel("Episode Cost (kCNY)")
    axes[1, 1].legend(loc="upper right", fontsize=7.8)

    axes[0, 0].legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_c_benchmarks.png", bbox_inches="tight")
    plt.close(fig)


def fig7_scalability_ac(cd):
    """图 7：ZEA 规模扩展在线耗时、云–边通信丢包韧性与精确 AC 潮流电压偏差审计。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))

    sc = cd["scaling"]
    zs = [r["n_zones"] for r in sc]
    axes[0].semilogy(zs, [r["gmpc_online_ms"] for r in sc], "--^", color=COLORS["G-MPC"], lw=1.6, label="G-MPC (HiGHS)")
    axes[0].semilogy(zs, [r["ae_online_ms"] for r in sc], "--s", color=COLORS["KF-Rolling"], lw=1.5, label="KF-Rolling")
    axes[0].semilogy(zs, [r["gnn_mappo_online_ms"] for r in sc], "-d", color=COLORS["GNN-MAPPO"], lw=1.7, label="GNN-MAPPO")
    axes[0].semilogy(zs, [r["safe_rl_online_ms"] for r in sc], "-o", color=COLORS["Safe-RL"], lw=1.8, label="Safe-RL")
    axes[0].set_xlabel("Number of ZEAs ($Z$)")
    axes[0].set_ylabel("Online Latency (ms / slot, log)")
    axes[0].set_title("(a) Online Latency vs. ZEA Scale", fontweight="bold")
    axes[0].set_xticks(zs)
    axes[0].legend(loc="upper left", fontsize=7.6)

    # (b) Communication packet-drop resilience
    pd = cd["packet_drop"]
    drops = [r["packet_drop_pct"] for r in pd]
    axes[1].plot(drops, [r["ae_cost"] / 1000.0 for r in pd], "--s", color=COLORS["KF-Rolling"], lw=1.5, label="KF-Rolling")
    axes[1].plot(drops, [r["safe_rl_cost"] / 1000.0 for r in pd], "-o", color=COLORS["Safe-RL"], lw=1.8, label="Safe-RL (Centralized)")
    axes[1].plot(drops, [r["gnn_mappo_cost"] / 1000.0 for r in pd], "-d", color=COLORS["GNN-MAPPO"], lw=1.8, label="GNN-MAPPO (Distributed)")
    axes[1].set_xlabel("WAN Communication Packet Drop (%)")
    axes[1].set_ylabel("Mean Daily Cost (kCNY/day)")
    axes[1].set_title("(b) Packet-Drop Resilience ($Z=10$)", fontweight="bold")
    axes[1].set_xticks(drops)
    axes[1].set_ylim(162, 196)
    axes[1].legend(loc="center right", fontsize=7.6)

    # (c) Exact AC power-flow audit voltage diff (milli-p.u.)
    x = np.arange(len(zs))
    w = 0.35
    axes[2].bar(x - w / 2, [r["safe_rl_ac_max_diff"] * 1000.0 for r in sc], width=w, color=COLORS["Safe-RL"], alpha=0.9, label="Safe-RL")
    axes[2].bar(x + w / 2, [r["gnn_mappo_ac_max_diff"] * 1000.0 for r in sc], width=w, color=COLORS["GNN-MAPPO"], alpha=0.9, label="GNN-MAPPO")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([str(z) for z in zs])
    axes[2].set_xlabel("Number of ZEAs ($Z$)")
    axes[2].set_ylabel("Max |V_AC - V_LinDistFlow| (milli-p.u.)")
    axes[2].set_title("(c) Exact AC Power-Flow Voltage Audit", fontweight="bold")
    axes[2].set_ylim(0, 2.75)
    axes[2].legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_d_scalability_ac.png", bbox_inches="tight")
    plt.close(fig)


def render_all():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ca = json.loads((RES_DIR / "case_a.json").read_text(encoding="utf-8"))
    cb = json.loads((RES_DIR / "case_b.json").read_text(encoding="utf-8"))
    cc = json.loads((RES_DIR / "case_c.json").read_text(encoding="utf-8"))
    cd = json.loads((RES_DIR / "case_d.json").read_text(encoding="utf-8"))

    fig1_architecture()
    fig2_seasonal_envelopes(ca)
    fig3_annual_365d(ca)
    fig4_spatiotemporal(ca)
    fig5_sensitivity(cb)
    fig6_benchmarks(cc)
    fig7_scalability_ac(cd)
    print("ALL 7 300-DPI FIGURES RENDERED TO:", FIG_DIR)


if __name__ == "__main__":
    render_all()
