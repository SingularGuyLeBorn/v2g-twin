"""P3 全家族调度算法对比与零样本跨尺度论文图渲染脚本。"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v2g_v2.core.paths import RESULTS_DIR

RES_DIR = RESULTS_DIR / "v2" / "p3_dispatch"
FIG_DIR = RES_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_all_p3_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    e1 = json.loads((RES_DIR / "p3_e1_annual_106d.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES_DIR / "p3_e2_scaling_and_cases.json").read_text(encoding="utf-8"))
    e3 = json.loads((RES_DIR / "p3_e3_single_station.json").read_text(encoding="utf-8"))

    # --- 图 1: 全年未见 106 天日均成本 / CVaR90 对比 + 成本-耗时 Pareto 权衡 ---
    all_rows = sorted(e1["rows"], key=lambda x: x["mean_daily_cost"])
    openloop_row = next((r for r in all_rows if r["policy"] == "OpenLoop"), None)
    rows = [r for r in all_rows if r["policy"] != "OpenLoop"]
    names = [r["policy"] for r in rows]
    means = [r["mean_daily_cost"] / 1000.0 for r in rows]
    cvars = [r["cvar90_daily_cost"] / 1000.0 for r in rows]
    lat_ms = [max(r["policy_ms_mean"], 1e-3) for r in rows]
    colors = [
        "#e7298a" if r.get("uses_privileged_info") else ("#2c7fb8" if r["style"] == "projected" else "#d95f02")
        for r in rows
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=220)
    y = np.arange(len(names))
    axes[0].barh(y - 0.18, means, height=0.36, color=colors, label="日均总成本 (kCNY)")
    axes[0].barh(y + 0.18, cvars, height=0.36, color="#9e9ac8", alpha=0.85, label="CVaR90 尾部成本 (kCNY)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8.5)
    axes[0].invert_yaxis()
    lo_x = max(0.0, min(means) * 0.90)
    hi_x = max(cvars) * 1.05
    axes[0].set_xlim(lo_x, hi_x)
    axes[0].set_xlabel("成本 (千元/天, kCNY/day)")
    ol_note = f" | 注: OpenLoop={openloop_row['mean_daily_cost']/1000:.0f} kCNY/d" if openloop_row else ""
    axes[0].set_title(f"Case B 未见 106 天对比（蓝=护盾，橙=内嵌，粉=Oracle{ol_note}）", fontsize=9.4)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[0].grid(axis="x", alpha=0.25)

    # 右图：智能避让标注，并把重点聚焦到主流算法聚簇（若存在离群点在副标题注明）
    y_cap = min(max(means) * 1.04, 240.0) if sum(1 for m in means if m <= 240.0) >= 8 else max(means) * 1.05
    in_rows = [(m, l, n, c) for m, l, n, c in zip(means, lat_ms, names, colors) if m <= y_cap]
    out_rows = [(n, m) for m, n in zip(means, names) if m > y_cap]
    offsets = [
        (8, -14), (8, 8), (8, 12), (8, -14), (8, 10), (-58, 14),
        (8, 10), (-52, -16), (8, -14), (-64, 14), (8, 10), (8, 12),
    ]
    for idx, (m, l, n, c) in enumerate(sorted(in_rows, key=lambda x: x[1])):
        axes[1].scatter(l, m, color=c, s=75, edgecolors="#111111", linewidths=0.7, zorder=3)
        dx, dy = offsets[idx % len(offsets)]
        axes[1].annotate(n, (l, m), textcoords="offset points", xytext=(dx, dy), fontsize=7.5,
                         arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6))
    axes[1].set_xscale("log")
    axes[1].set_ylim(min(m for m, *_ in in_rows) - 3.0, y_cap + 2.0)
    axes[1].set_xlabel("纯策略推理耗时（ms/步，log 尺度）")
    axes[1].set_ylabel("日均总成本 (kCNY/day)")
    out_note = (" | 超界: " + ", ".join(f"{n}={m:.0f}" for n, m in out_rows)) if out_rows else ""
    axes[1].set_title(f"经济性–实时推理耗时 Pareto 权衡（越靠左下越优{out_note}）", fontsize=9.8)
    axes[1].grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p3_f1_annual_106d_benchmark.png")
    plt.close(fig)

    # --- 图 2: GNN-MAPPO 零样本跨区域缩放 + Case A/B/C 分层对照 ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=220)
    zs = e2["z_scaling"]
    z_vals = [x["n_zones"] for x in zs]
    kf_c = [x["kf_mean_cost"] / 1000.0 for x in zs]
    gnn_c = [x["gnn_mean_cost"] / 1000.0 for x in zs]
    x = np.arange(len(z_vals))
    axes[0].bar(x - 0.18, kf_c, width=0.36, color="#7f8c8d", label="KF-Rolling")
    axes[0].bar(x + 0.18, gnn_c, width=0.36, color="#1b9e77", label="GNN-MAPPO (Z=10 训练零样本迁移)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Z={zv}" for zv in z_vals])
    axes[0].set_ylabel("日均总成本 (kCNY/day)")
    axes[0].set_title("跨区域规模零样本泛化 (Z ∈ {4, 10, 15, 20}, 0 越限)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    cases = e2["cases"]
    c_names = list(cases.keys())
    xc = np.arange(len(c_names))
    w = 0.25
    axes[1].bar(xc - w, [cases[c]["KF-Rolling"]["mean_daily_cost"] / 1000.0 for c in c_names], width=w, color="#7f8c8d", label="KF-Rolling")
    axes[1].bar(xc, [cases[c]["CVaR-SAC"]["mean_daily_cost"] / 1000.0 for c in c_names], width=w, color="#2c7fb8", label="CVaR-SAC")
    axes[1].bar(xc + w, [cases[c]["GNN-MAPPO"]["mean_daily_cost"] / 1000.0 for c in c_names], width=w, color="#1b9e77", label="GNN-MAPPO")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(["Case A\n(无V2G/无健康)", "Case B\n(全能力基线)", "Case C\n(高噪+15%丢包)"])
    axes[1].set_ylabel("日均总成本 (kCNY/day)")
    axes[1].set_title("同 ProblemSpec 下各 Case 分表性能对比")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p3_f2_zero_shot_and_cases.png")
    plt.close(fig)

    # --- 图 3: 单站 15 min 全家族对照 + 训练曲线 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=220)
    r3 = sorted(e3["rows"], key=lambda x: x["mean_reward"], reverse=True)
    n3 = [r["policy"] for r in r3]
    rew3 = [r["mean_reward"] for r in r3]
    col3 = ["#e7298a" if r["uses_privileged_info"] else ("#d95f02" if r["style"] == "embedded" else "#2c7fb8") for r in r3]
    y3 = np.arange(len(n3))
    axes[0].barh(y3, rew3, color=col3)
    axes[0].set_yticks(y3)
    axes[0].set_yticklabels(n3, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("单站日均累计奖励（越高越优，粉=Oracle 上界）")
    axes[0].set_title("单站 15 min 栈全家族 96 步闭环对照")
    axes[0].grid(axis="x", alpha=0.25)

    tc = e1["train_curves"]
    if tc.get("CVaR-SAC"):
        ep_s = [pt["episode"] for pt in tc["CVaR-SAC"]]
        c_s = np.array([pt["daily_cost"] / 1000.0 for pt in tc["CVaR-SAC"]])
        ema_s = np.array([np.mean(c_s[max(0, i - 5) : i + 1]) for i in range(len(c_s))])
        axes[1].plot(ep_s, c_s, color="#2c7fb8", alpha=0.22, lw=1.0)
        axes[1].plot(ep_s, ema_s, color="#2c7fb8", lw=2.0, label="CVaR-SAC (滑动均值)")
    if tc.get("GNN-MAPPO"):
        up_g = [pt["update"] * 3.4 for pt in tc["GNN-MAPPO"]]
        c_g = np.array([pt["mean_daily_cost"] / 1000.0 for pt in tc["GNN-MAPPO"]])
        ema_g = np.array([np.mean(c_g[max(0, i - 2) : i + 1]) for i in range(len(c_g))])
        axes[1].plot(up_g, ema_g, color="#1b9e77", lw=2.0, marker="s", ms=4.0, label="GNN-MAPPO (滚动均值)")
    axes[1].set_xlabel("训练进度轮次")
    axes[1].set_ylabel("训练集单日成本 (kCNY/day)")
    axes[1].set_title("安全强化学习收敛轨迹")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p3_f3_single_station_and_training.png")
    plt.close(fig)
    print(f"[P3 出图完成] 输出目录: {FIG_DIR}")


if __name__ == "__main__":
    render_all_p3_figures()
