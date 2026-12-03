"""P1 电池数字孪生 6 张科研论文级图表渲染器（仅读取 JSON/CSV，支持 --lang en|zh）。

设计规范：
1. 科研色盲友好配色 + 线型/空心实心点形正交组合（markevery 稀疏采样不糊）；
2. 图例零数字、零遮挡，统一符号语言；
3. E3 轨迹采用「主轨迹 + 残差 ΔSOH」上下配对子图彻底拉开重叠曲线；
4. E3 帕累托图显式绘制非支配前沿阶梯线；E4 采用三面板展示精度/覆盖率/区间宽度。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from v2g_v2.core import RESULTS_DIR

STYLES: Dict[str, Dict[str, Any]] = {
    "PG-Mamba":             {"c": "#C0392B", "ls": "-",  "m": "o", "fill": False, "ms": 5.2, "z": 6},
    "PG-Mamba+MonoFilter":  {"c": "#922B21", "ls": "-",  "m": "o", "fill": True,  "ms": 5.2, "z": 7},
    "Mamba-Pure":           {"c": "#E67E22", "ls": "--", "m": "^", "fill": False, "ms": 5.2, "z": 5},
    "SeqGRU-LSTM":          {"c": "#8E44AD", "ls": "-.", "m": "s", "fill": True,  "ms": 4.6, "z": 5},
    "SeqLSTM":              {"c": "#D35400", "ls": "-",  "m": "v", "fill": True,  "ms": 4.8, "z": 5},
    "SeqGRU":               {"c": "#27AE60", "ls": "--", "m": "p", "fill": False, "ms": 4.8, "z": 4},
    "SeqTCN":               {"c": "#2E86C1", "ls": "-.", "m": "h", "fill": False, "ms": 4.8, "z": 4},
    "SeqTransformer":       {"c": "#2980B9", "ls": ":",  "m": "D", "fill": False, "ms": 4.6, "z": 4},
    "SeqCNN1D":             {"c": "#16A085", "ls": "--", "m": "<", "fill": True,  "ms": 4.6, "z": 3},
    "SeqMLP":               {"c": "#7F8C8D", "ls": "-.", "m": "P", "fill": False, "ms": 4.8, "z": 2},
    "Ridge-HI":             {"c": "#5D6D7E", "ls": ":",  "m": "X", "fill": True,  "ms": 4.6, "z": 2},
    "PINN-387cell":         {"c": "#00897B", "ls": "-.", "m": "X", "fill": True,  "ms": 4.8, "z": 4},
    "PINN-24cell":          {"c": "#95A5A6", "ls": ":",  "m": "d", "fill": False, "ms": 4.4, "z": 1},
    "Mamba-387-shipped":    {"c": "#34495E", "ls": "-",  "m": "p", "fill": True,  "ms": 5.2, "z": 5},
    "PG-Mamba-387-shipped": {"c": "#8E1B1B", "ls": "-",  "m": "*", "fill": True,  "ms": 7.0, "z": 7},
    "DualEKF-Voltage":      {"c": "#C0392B", "ls": "-",  "m": "o", "fill": False, "ms": 5.0, "z": 6},
    "EKF-Voltage":          {"c": "#2980B9", "ls": "--", "m": "s", "fill": False, "ms": 4.8, "z": 4},
    "WaveformR0-Voltage":   {"c": "#16A085", "ls": "-.", "m": "^", "fill": True,  "ms": 4.8, "z": 5},
}


def _style_kw(name: str, markevery: int = 1) -> Dict[str, Any]:
    s = STYLES[name]
    return {
        "color": s["c"],
        "linestyle": s["ls"],
        "marker": s["m"],
        "markersize": s["ms"],
        "markerfacecolor": s["c"] if s["fill"] else "white",
        "markeredgecolor": s["c"],
        "markeredgewidth": 1.1,
        "markevery": markevery,
        "linewidth": 1.6,
        "zorder": s["z"],
    }


def setup_style(lang: str) -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.2,
    })
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


def _save(fig: plt.Figure, out_dir: Path, name: str, rect: Tuple[float, float, float, float] = (0, 0, 1, 0.90)) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def render_e1(data_dir: Path, out_dir: Path, lang: str) -> None:
    p = data_dir / "e1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    ex, sc = d["example"], d["scatter"]
    steps = np.arange(len(ex["soc_true"])) * 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    ax = axes[0]
    h_true, = ax.plot(steps, ex["soc_true"], color="#111111", lw=2.1, zorder=7,
                      label="True State" if lang == "en" else "真实物理值")
    handles = [h_true]
    for k in ("DualEKF-Voltage", "EKF-Voltage", "WaveformR0-Voltage"):
        h, = ax.plot(steps, ex[f"soc_{k}"], **_style_kw(k, markevery=8), label=k)
        handles.append(h)
    all_soc = np.concatenate([ex["soc_true"]] + [ex[f"soc_{k}"] for k in ("DualEKF-Voltage", "EKF-Voltage", "WaveformR0-Voltage")])
    pad_soc = max(0.03, 0.08 * (float(all_soc.max()) - float(all_soc.min())))
    ax.set_ylim(float(all_soc.min()) - pad_soc, min(1.03, float(all_soc.max()) + pad_soc))
    ax.set_xlabel("Time (h)" if lang == "en" else "驻留时间 (h)")
    ax.set_ylabel("SOC")
    ax.set_title("(a) SOC Tracking (12°C, σV=0.15 V)" if lang == "en" else "(a) SOC 在线跟踪（12°C，σV=0.15 V）")

    ax = axes[1]
    ax.plot(steps, np.array(ex["r0_true"]) * 1000, color="#111111", lw=2.1, zorder=7)
    for k in ("DualEKF-Voltage", "EKF-Voltage", "WaveformR0-Voltage"):
        ax.plot(steps, np.array(ex[f"r0_{k}"]) * 1000, **_style_kw(k, markevery=8))
    ax.set_xlabel("Time (h)" if lang == "en" else "驻留时间 (h)")
    ax.set_ylabel("R0 (mΩ)")
    ax.set_title("(b) Ohmic Resistance R0 Tracking" if lang == "en" else "(b) 欧姆内阻 R0 在线跟踪")

    ax = axes[2]
    r_true = np.array(sc["r0_true"]) * 1000
    lo, hi = float(r_true.min()) * 0.90, float(r_true.max()) * 1.12
    ax.plot([lo, hi], [lo, hi], color="#444444", ls="--", lw=1.1, zorder=1)
    corr_lines = []
    for k in ("DualEKF-Voltage", "EKF-Voltage", "WaveformR0-Voltage"):
        s = STYLES[k]
        r_est = np.array(sc[f"r0_{k}"]) * 1000
        ax.scatter(r_true, r_est, s=36, marker=s["m"],
                   facecolors=s["c"] if s["fill"] else "white", edgecolors=s["c"],
                   linewidths=1.1, alpha=0.85, zorder=s["z"])
        corr_lines.append(f"{k}: r = {d['r0_identification_corr'][k]:.3f}")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("True R0 (mΩ)" if lang == "en" else "真实 R0 (mΩ)")
    ax.set_ylabel("Estimated R0 (mΩ)" if lang == "en" else "估计 R0 (mΩ)")
    ax.set_title("(c) Cross-Cell R0 Identification" if lang == "en" else "(c) 跨电芯个体差异 R0 盲辨识")
    ax.text(0.04, 0.95, "\n".join(corr_lines), transform=ax.transAxes, va="top", ha="left",
            fontsize=7.8, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))

    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    _save(fig, out_dir, "e1_dual_ekf_tracking", rect=(0, 0, 1, 0.90))


def render_e3(data_dir: Path, out_dir: Path, lang: str) -> None:
    p = data_dir / "e3.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))

    # 1. 训练曲线（9 个神经网络模型）
    hist_dir = data_dir / "history"
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    handles = []
    train_names = ("PG-Mamba", "Mamba-Pure", "SeqGRU-LSTM", "SeqLSTM", "SeqGRU",
                   "SeqTCN", "SeqTransformer", "SeqCNN1D", "SeqMLP")
    for name in train_names:
        csv_p = hist_dir / f"e3_{name}.csv"
        if csv_p.exists():
            rows = list(csv.DictReader(open(csv_p, encoding="utf-8")))
            ep = [float(r["epoch"]) for r in rows]
            loss = [float(r["train_loss"]) for r in rows]
            mape = [float(r["val_mape_pct"]) for r in rows]
        else:
            rows = d.get("training_curves", {}).get(name, [])
            if not rows:
                continue
            ep = [r["epoch"] for r in rows]
            loss = [r["train_loss"] for r in rows]
            mape = [r["val_mape_pct"] for r in rows]
        h, = axes[0].plot(ep, loss, **_style_kw(name, markevery=1), label=name)
        axes[1].plot(ep, mape, **_style_kw(name, markevery=1))
        handles.append(h)

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss (log)" if lang == "en" else "训练损失（对数）")
    axes[0].set_title("(a) Training Loss Convergence" if lang == "en" else "(a) 训练损失收敛过程")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation MAPE (%)" if lang == "en" else "验证集 MAPE (%)")
    axes[1].set_title("(b) Validation SOH MAPE (%)" if lang == "en" else "(b) 验证集 SOH 误差收敛")
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.99))
    _save(fig, out_dir, "e3_soh_training_curves", rect=(0, 0, 1, 0.88))

    # 2. 4 实验室：主轨迹 + 残差 ΔSOH (%) 双层配对图，彻底分开重叠曲线
    traj = d.get("trajectories_4labs", {})
    if traj:
        fig = plt.figure(figsize=(12.2, 10.4))
        outer_gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.18)
        show_models = ("PG-Mamba", "SeqGRU-LSTM", "SeqTransformer", "PINN-387cell")
        handles = []
        for idx_lab, (lab, info) in enumerate(sorted(traj.items())):
            inner = outer_gs[idx_lab // 2, idx_lab % 2].subgridspec(2, 1, height_ratios=[2.1, 1.15], hspace=0.10)
            ax_top = fig.add_subplot(inner[0])
            ax_res = fig.add_subplot(inner[1], sharex=ax_top)

            cyc = np.asarray(info["cycle"])
            y_true = np.asarray(info["true"])
            me = max(12, len(cyc) // 9)

            h_t, = ax_top.plot(cyc, y_true, color="#111111", lw=2.2, zorder=7,
                               label="True (Lab Ah)" if lang == "en" else "真实容量（实验室 Ah）")
            if idx_lab == 0:
                handles.append(h_t)
            ax_res.axhline(0.0, color="#111111", lw=1.0, ls="--", zorder=2)

            all_vals = [y_true]
            all_err = []
            for m in show_models:
                if m not in info["pred"]:
                    continue
                pred = np.asarray(info["pred"][m])
                all_vals.append(pred)
                err_pct = (pred - y_true) * 100.0
                all_err.append(err_pct)
                h, = ax_top.plot(cyc, pred, **_style_kw(m, markevery=me), alpha=0.92, label=m)
                ax_res.plot(cyc, err_pct, **_style_kw(m, markevery=me), alpha=0.90)
                if idx_lab == 0:
                    handles.append(h)

            y_cat = np.concatenate(all_vals)
            pad_y = max(0.012, 0.08 * (float(y_cat.max()) - float(y_cat.min())))
            ax_top.set_ylim(float(y_cat.min()) - pad_y, float(y_cat.max()) + pad_y)
            ax_top.set_title(f"{lab.replace(' data', '')} ({info['cell'].split('/')[-1]})")
            ax_top.set_ylabel("SOH")
            plt.setp(ax_top.get_xticklabels(), visible=False)

            e_cat = np.concatenate(all_err)
            e_lim = max(2.5, min(6.5, float(np.percentile(np.abs(e_cat), 98)) * 1.25))
            ax_res.set_ylim(-e_lim, e_lim)
            ax_res.set_ylabel("ΔSOH (%)" if lang == "en" else "误差 (%)", fontsize=8.5)
            ax_res.set_xlabel("Cycle" if lang == "en" else "循环次数")

        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.99))
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.subplots_adjust(top=0.92, bottom=0.06, left=0.07, right=0.98)
        fig.savefig(out_dir / "e3_soh_trajectories_4labs.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / "e3_soh_trajectories_4labs.pdf", bbox_inches="tight")
        plt.close(fig)

    # 3. 精度 vs 延迟帕累托前沿（统一符号：实心圆=同口径重训，实心菱形=已发布权重）+ 帕累托阶梯线 + MVR
    models = d["models"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    ax = axes[0]

    # 计算并绘制精确非支配帕累托前沿（按延迟从小到大排序，保留 MAPE 严格递减的点）
    pts = [(float(m["latency_cpu_ms"]), float(m["mape_pct"]), name)
           for name, m in models.items() if name != "PINN-24cell"]
    pts.sort(key=lambda t: t[0])
    pareto: List[Tuple[float, float, str]] = []
    best_mape = float("inf")
    for lat, mape, name in pts:
        if mape < best_mape - 1e-6:
            pareto.append((lat, mape, name))
            best_mape = mape
    px = [p[0] for p in pareto]
    py = [p[1] for p in pareto]
    h_pf, = ax.step(px, py, where="post", color="#C0392B", ls="--", lw=1.6, alpha=0.85, zorder=3,
                    label="Pareto Frontier" if lang == "en" else "帕累托前沿")

    offsets = {
        "Ridge-HI":             (10, -4),
        "PINN-387cell":         (-66, -12),
        "SeqMLP":               (14, -14),
        "SeqCNN1D":             (10, 8),
        "SeqLSTM":              (-56, -20),
        "SeqTCN":               (-54, 14),
        "SeqTransformer":       (12, 10),
        "SeqGRU":               (10, -14),
        "SeqGRU-LSTM":          (-74, -16),
        "PG-Mamba-387-shipped": (-120, -16),
        "Mamba-387-shipped":    (-110, 14),
        "Mamba-Pure":           (8, 12),
        "PG-Mamba":             (10, -12),
        "PG-Mamba+MonoFilter":  (10, 6),
    }
    for lat, mape, name in pts:
        m = models[name]
        s = STYLES.get(name, {"c": "#555555"})
        is_shipped = "shipped" in m["source"]
        marker = "D" if is_shipped else "o"
        is_pf = any(p[2] == name for p in pareto)
        ax.scatter(lat, mape, s=95 if is_pf else 58, marker=marker,
                   facecolors=s["c"], edgecolors="#111111" if is_pf else "white",
                   linewidths=1.2 if is_pf else 0.7, zorder=6 if is_pf else 5)
        dx, dy = offsets.get(name, (8, 6))
        ax.annotate(name, (lat, mape), textcoords="offset points", xytext=(dx, dy), fontsize=7.5,
                    fontweight="bold" if is_pf else "normal",
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65))

    p24 = models["PINN-24cell"]
    note_24 = (f"Outlier baseline (not shown): PINN-24cell MAPE = {p24['mape_pct']:.1f}%"
               if lang == "en" else f"离群基线（超出纵轴）：PINN-24cell MAPE = {p24['mape_pct']:.1f}%")
    ax.text(0.03, 0.97, note_24, transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9F9", edgecolor="#BDC3C7"))

    h_tr = ax.scatter([], [], s=65, marker="o", facecolors="#333333", edgecolors="white",
                      label="Trained Here (12 ep)" if lang == "en" else "同口径重训")
    h_sh = ax.scatter([], [], s=65, marker="D", facecolors="#333333", edgecolors="white",
                      label="Shipped Checkpoint" if lang == "en" else "已发布权重")
    ax.legend(handles=[h_pf, h_tr, h_sh], loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax.set_xscale("log")
    ax.set_xlim(0.0007, 6.0)
    ax.set_ylim(0.92, 2.85)
    ax.set_xlabel("CPU Single-Window Latency (ms, log)" if lang == "en" else "CPU 单窗口推理耗时（ms，对数）")
    ax.set_ylabel("Held-out Test MAPE (%)" if lang == "en" else "留出测试集 MAPE (%)")
    ax.set_title("(a) Accuracy–Latency Pareto Frontier" if lang == "en" else "(a) SOH 精度–推理延迟帕累托前沿")

    ax = axes[1]
    items = sorted(models.items(), key=lambda kv: kv[1]["mvr_pct"])
    names = [k for k, _ in items]
    mvrs = [v["mvr_pct"] for _, v in items]
    colors = [STYLES.get(k, {"c": "#666666"})["c"] for k in names]
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, mvrs, color=colors, alpha=0.88, edgecolor="#333333", linewidth=0.5)
    for b, val in zip(bars, mvrs):
        ax.text(val + 0.7, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.5)
    ax.set_xlim(0, max(mvrs) * 1.18)
    ax.set_yticks(y_pos, names)
    ax.set_xlabel("Monotonic Violation Rate MVR (%)" if lang == "en" else "非物理单调违约率 MVR (%)")
    ax.set_title("(b) Physical Monotonicity Compliance" if lang == "en" else "(b) 退化轨迹物理单调合规性")
    _save(fig, out_dir, "e3_soh_accuracy_vs_speed", rect=(0, 0, 1, 0.96))


def render_e4(data_dir: Path, out_dir: Path, lang: str) -> None:
    p = data_dir / "e4.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    labs = sorted(d["labs"].keys())
    short = [l.replace(" data", "") for l in labs]
    x = np.arange(len(labs))

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))

    # (a) 零样本 vs 持续 TTA MAPE
    ax = axes[0]
    w = 0.25
    zs = [d["labs"][l]["frozen_stream_mape_pct"] for l in labs]
    t_l2 = [d["labs"][l]["variants"]["tta_l2sp"]["online_mape_pct"] for l in labs]
    t_0 = [d["labs"][l]["variants"]["tta_no_anchor"]["online_mape_pct"] for l in labs]
    b1 = ax.bar(x - w, zs, w, color="#7F8C8D", edgecolor="#333333", lw=0.6,
                label="Zero-Shot Frozen" if lang == "en" else "零样本冻结")
    b2 = ax.bar(x, t_l2, w, color="#C0392B", edgecolor="#333333", lw=0.6,
                label="TTA (L2-SP)" if lang == "en" else "持续 TTA（L2-SP）")
    b3 = ax.bar(x + w, t_0, w, color="#E67E22", edgecolor="#333333", lw=0.6, hatch="//",
                label="TTA (No Anchor)" if lang == "en" else "持续 TTA（无锚点）")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_ylim(0, max(zs) * 1.18)
    ax.set_xticks(x, short)
    ax.set_ylabel("Online Stream MAPE (%)" if lang == "en" else "目标域在线流 MAPE (%)")
    ax.set_title("(a) Leave-One-Lab-Out Continual TTA" if lang == "en" else "(a) 留一实验室在线持续适配误差")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # (b) 覆盖率对比（含 0% 崩塌标注与 90% / 95% 目标线）
    ax = axes[1]
    cov_s = [d["labs"][l]["split_conformal"]["coverage"] * 100.0 for l in labs]
    cov_a90 = [d["labs"][l]["variants"]["tta_l2sp"]["aci_coverage"] * 100.0 for l in labs]
    cov_a95 = [d["labs"][l]["variants"].get("tta_l2sp_95", {}).get("aci_coverage", 0.95) * 100.0 for l in labs]
    bs = ax.bar(x - w, cov_s, w, color="#2980B9", edgecolor="#333333", lw=0.6,
                label="Split Conformal (90%)" if lang == "en" else "静态 Split (90%)")
    ba90 = ax.bar(x, cov_a90, w, color="#16A085", edgecolor="#333333", lw=0.6,
                  label="ACI (90% Target)" if lang == "en" else "ACI (90% 目标)")
    ba95 = ax.bar(x + w, cov_a95, w, color="#27AE60", edgecolor="#333333", lw=0.6, hatch="..",
                  label="ACI (95% Target)" if lang == "en" else "ACI (95% 目标)")
    h90 = ax.axhline(90.0, color="#16A085", ls="--", lw=1.1)
    h95 = ax.axhline(95.0, color="#27AE60", ls=":", lw=1.2)
    for bars in (bs, ba90, ba95):
        for b in bars:
            h = b.get_height()
            lbl = "0%" if h < 0.5 else f"{h:.0f}%"
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom",
                    fontsize=6.8, color="#C0392B" if h < 0.5 else "#111111",
                    fontweight="bold" if h < 0.5 else "normal")
    ax.set_xticks(x, short)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Empirical Coverage (%)" if lang == "en" else "实际区间覆盖率 (%)")
    ax.set_title("(b) Coverage Under Domain Shift" if lang == "en" else "(b) 跨域漂移下区间覆盖率")
    ax.legend(handles=[bs, ba90, ba95], loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5)

    # (c) 平均区间宽度对比（覆盖率 vs 紧致度权衡）
    ax = axes[2]
    w_s = [d["labs"][l]["split_conformal"]["width"] for l in labs]
    w_a90 = [d["labs"][l]["variants"]["tta_l2sp"]["aci_mean_width"] for l in labs]
    w_a95 = [d["labs"][l]["variants"].get("tta_l2sp_95", {}).get("aci_mean_width", 0.0) for l in labs]
    bws = ax.bar(x - w, w_s, w, color="#2980B9", edgecolor="#333333", lw=0.6,
                 label="Split (90%)" if lang == "en" else "静态 Split (90%)")
    bwa90 = ax.bar(x, w_a90, w, color="#16A085", edgecolor="#333333", lw=0.6,
                   label="ACI (90%)" if lang == "en" else "ACI (90%)")
    bwa95 = ax.bar(x + w, w_a95, w, color="#27AE60", edgecolor="#333333", lw=0.6, hatch="..",
                   label="ACI (95%)" if lang == "en" else "ACI (95%)")
    for bars in (bws, bwa90, bwa95):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.002, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x, short)
    ax.set_ylim(0, max(w_a95 + w_a90 + w_s) * 1.24)
    ax.set_ylabel("Mean Interval Width (SOH)" if lang == "en" else "平均区间宽度 (SOH)")
    ax.set_title("(c) Interval Width vs Target Level" if lang == "en" else "(c) 区间紧致度权衡（宽度）")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5)
    _save(fig, out_dir, "e4_transfer_and_conformal", rect=(0, 0, 1, 0.96))


def render_e5(data_dir: Path, out_dir: Path, lang: str) -> None:
    p = data_dir / "e5.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    soc = np.array(d["soc_grid"])
    temp = np.array(d["temp_grid_c"])
    cal_nmc = np.array(d["calendar_loss_pct_365d_surface"]["NMC"])
    c_deg = np.array(d["cycle_c_deg_cny_kwh_surface"])
    fl = d["fleet_365d"]
    soh = np.array(fl["soh"])
    days = np.arange(1, len(soh) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    T_grid, S_grid = np.meshgrid(temp, soc)

    im0 = axes[0].imshow(cal_nmc, origin="lower", aspect="auto", cmap="YlOrRd",
                         extent=[temp[0], temp[-1], soc[0], soc[-1]])
    cs0 = axes[0].contour(T_grid, S_grid, cal_nmc, levels=5, colors="#222222", linewidths=0.7, alpha=0.65)
    axes[0].clabel(cs0, fmt="%.1f", fontsize=7)
    fig.colorbar(im0, ax=axes[0], label="365d Loss (%)" if lang == "en" else "365 天日历损失 (%)")
    axes[0].set_xlabel("Temperature (°C)" if lang == "en" else "温度 (°C)")
    axes[0].set_ylabel("SOC")
    axes[0].set_title("(a) Stanford Calendar Loss (NMC)" if lang == "en" else "(a) Stanford 日历老化曲面 (NMC)")

    im1 = axes[1].imshow(c_deg, origin="lower", aspect="auto", cmap="cividis",
                         extent=[temp[0], temp[-1], soc[0], soc[-1]])
    cs1 = axes[1].contour(T_grid, S_grid, c_deg, levels=5, colors="white", linewidths=0.7, alpha=0.75)
    axes[1].clabel(cs1, fmt="%.2f", fontsize=7)
    fig.colorbar(im1, ax=axes[1], label="c_deg (CNY/kWh)")
    axes[1].set_xlabel("Temperature (°C)" if lang == "en" else "温度 (°C)")
    axes[1].set_ylabel("SOC")
    axes[1].set_title("(b) Marginal Degradation Price" if lang == "en" else "(b) 边际循环折寿单价曲面")

    ax = axes[2]
    me = 30
    h1, = ax.plot(days, soh.mean(axis=1), color="#2980B9", ls="-", marker="o", markersize=4.8,
                  markerfacecolor="white", markeredgecolor="#2980B9", markevery=me, lw=2.0,
                  label="10-ZEA Mean" if lang == "en" else "10 区均值")
    h2, = ax.plot(days, soh.min(axis=1), color="#C0392B", ls="--", marker="v", markersize=4.5,
                  markevery=me, lw=1.3, label="Worst Zone" if lang == "en" else "最重负荷区")
    h3, = ax.plot(days, soh.max(axis=1), color="#16A085", ls="-.", marker="^", markersize=4.5,
                  markevery=me, lw=1.3, label="Lightest Zone" if lang == "en" else "最轻负荷区")
    ax.fill_between(days, soh.min(axis=1), soh.max(axis=1), color="#2980B9", alpha=0.14)
    ax.set_xlabel("Day" if lang == "en" else "运行天数")
    ax.set_ylabel("Fleet SOH")
    ax.set_title("(c) 365-Day Aggregate Fleet SOH" if lang == "en" else "(c) 10 区聚合车队全年 SOH 演化")
    ax.legend(handles=[h1, h2, h3], loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD")
    _save(fig, out_dir, "e5_aging_365d_surface", rect=(0, 0, 1, 0.96))


def main() -> None:
    p = argparse.ArgumentParser(description="渲染 P1 电池实验图表")
    p.add_argument("--lang", default="zh", choices=["en", "zh"])
    p.add_argument("--dir", default=str(RESULTS_DIR / "v2" / "p1_battery"))
    args = p.parse_args()
    data_dir = Path(args.dir)
    out_dir = data_dir / "figures" / args.lang
    setup_style(args.lang)
    render_e1(data_dir, out_dir, args.lang)
    render_e3(data_dir, out_dir, args.lang)
    render_e4(data_dir, out_dir, args.lang)
    render_e5(data_dir, out_dir, args.lang)
    print(f"[render:{args.lang}] 图表已输出至 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
