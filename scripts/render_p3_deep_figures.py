"""P3 四维深度分析论文配图渲染脚本：
1. 随机种子双维稳定性（5 训练种子散点/箱线 + 10 部署种子 Case B vs Case C）
2. 参数敏感性权衡曲线（risk_weight U 型曲线 + AC 安全裕度 Pareto + da_alpha + v_loss）
3. 端到端不确定性传播（P1 噪声/丢包误差 -> P2 共形 SOH 收缩 -> P3 成本/CVaR90）
4. 核心组件逐一消融对比（总成本 + CVaR90 + 越限率/老化分解）
"""

from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v2g.core.paths import RESULTS_DIR

RES_DIR = RESULTS_DIR / "p3_dispatch"
FIG_DIR = RES_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_deep_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s1 = json.loads((RES_DIR / "p3_s1_seeds.json").read_text(encoding="utf-8"))
    s2 = json.loads((RES_DIR / "p3_s2_sensitivity.json").read_text(encoding="utf-8"))
    s3 = json.loads((RES_DIR / "p3_s3_uncertainty.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES_DIR / "p3_s4_ablation.json").read_text(encoding="utf-8"))

    # --- 图 A: 随机种子双维分析 (训练种子 vs 部署种子) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=220)
    tr = s1["training_seeds"]
    algos = ["CVaR-SAC", "Centralized-PPO", "GNN-MAPPO"]
    palette = ["#2c7fb8", "#7570b3", "#1b9e77"]
    for idx, name in enumerate(algos):
        xs = [r["seed"] for r in tr[name]["runs"]]
        ys = [r["mean_daily_cost"] / 1000.0 for r in tr[name]["runs"]]
        axes[0].plot(xs, ys, marker="o", lw=1.8, color=palette[idx], label=name)
    axes[0].set_xticks([0, 1, 2, 3, 4])
    axes[0].set_ylim(195, 235)
    axes[0].set_xlabel("训练随机种子 Training Seed")
    axes[0].set_ylabel("测试日均成本 (kCNY/天)")
    axes[0].set_title("训练种子稳定性（注：CVaR-SAC Seed4=594.4 kCNY/d 超出展示窗）", fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    dep_algos = ["CVaR-SAC", "ARO", "GNN-MAPPO", "KF-Rolling"]
    x = np.arange(len(dep_algos))
    w = 0.36
    b_m = [s1["deployment_seeds"]["Case_B"][a]["cost_mean"] / 1000.0 for a in dep_algos]
    b_s = [s1["deployment_seeds"]["Case_B"][a]["cost_std"] / 1000.0 for a in dep_algos]
    c_m = [s1["deployment_seeds"]["Case_C"][a]["cost_mean"] / 1000.0 for a in dep_algos]
    c_s = [s1["deployment_seeds"]["Case_C"][a]["cost_std"] / 1000.0 for a in dep_algos]
    axes[1].bar(x - w / 2, b_m, yerr=b_s, width=w, capsize=4, color="#2c7fb8", label="Case B (10部署种子)")
    axes[1].bar(x + w / 2, c_m, yerr=c_s, width=w, capsize=4, color="#d95f02", label="Case C (高噪/15%丢包, 10种子)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dep_algos, fontsize=9)
    axes[1].set_ylim(198, 222)
    axes[1].set_ylabel("测试日均成本 (kCNY/天)")
    axes[1].set_title("10 独立部署种子环境随机性抗扰对比（含 ±1 std 误差棒）", fontsize=9.5)
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "p3_fig5_seed_stability.png", dpi=220)
    plt.close(fig)

    # --- 图 B: 参数敏感性四宫格 ---
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=220)
    rw_rows = s2["cvar_risk_weight"]
    rw_x = [r["risk_weight"] for r in rw_rows]
    axes[0, 0].plot(rw_x, [r["mean_daily_cost"] / 1000.0 for r in rw_rows], "o-", color="#2c7fb8", label="日均成本 (kCNY)")
    axes[0, 0].plot(rw_x, [r["cvar90_daily_cost"] / 1000.0 for r in rw_rows], "s--", color="#d95f02", label="CVaR90 尾部 (kCNY)")
    axes[0, 0].set_title("CVaR-SAC 风险权重 risk_weight U 型权衡", fontsize=9.8)
    axes[0, 0].set_xlabel("risk_weight")
    axes[0, 0].set_ylabel("成本 (kCNY/天)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[0, 0].grid(alpha=0.25)

    ac_rows = s2["ac_voltage_margin_pu"]
    ac_m = [r["ac_voltage_margin_pu"] for r in ac_rows]
    ax_ac = axes[0, 1]
    ax_ac2 = ax_ac.twinx()
    ax_ac.bar(np.arange(len(ac_m)), [r["cvar_sac"]["ac_viol_pct"] for r in ac_rows], width=0.42, color="#e34a33", alpha=0.75, label="AC 潮流越限 (%)")
    ax_ac2.plot(np.arange(len(ac_m)), [r["cvar_sac"]["mean_daily_cost"] / 1000.0 for r in ac_rows], "o-", color="#2c7fb8", label="日均成本 (kCNY)")
    ax_ac.set_xticks(np.arange(len(ac_m)))
    ax_ac.set_xticklabels([f"{m:.3f}" for m in ac_m])
    ax_ac.set_xlabel("LDF 安全裕度 margin (p.u.)")
    ax_ac.set_ylabel("精确 AC 越限率 (%)", color="#e34a33")
    ax_ac2.set_ylabel("日均成本 (kCNY/天)", color="#2c7fb8")
    ax_ac.set_title("LDF-AC 电压安全裕度消弭越限效果", fontsize=9.8)
    ax_ac.grid(alpha=0.25)

    al_rows = s2["day_ahead_cvar_alpha"]
    al_x = [r["cvar_alpha"] for r in al_rows]
    axes[1, 0].plot(al_x, [r["cvar_sac"]["mean_daily_cost"] / 1000.0 for r in al_rows], "o-", color="#2c7fb8", label="CVaR-SAC 日均")
    axes[1, 0].plot(al_x, [r["aro"]["mean_daily_cost"] / 1000.0 for r in al_rows], "s--", color="#1b9e77", label="ARO 日均")
    axes[1, 0].plot(al_x, [r["kf_rolling"]["mean_daily_cost"] / 1000.0 for r in al_rows], "^:", color="#7570b3", label="KF-Rolling 日均")
    axes[1, 0].set_title("日前包络分位置信度 cvar_alpha 敏感性", fontsize=9.8)
    axes[1, 0].set_xlabel("cvar_alpha")
    axes[1, 0].set_ylabel("成本 (kCNY/天)")
    axes[1, 0].legend(frameon=False, fontsize=8.5)
    axes[1, 0].grid(alpha=0.25)

    vl_rows = s2["v_loss_cny_per_pt"]
    vl_x = [r["v_loss_cny_per_pt"] for r in vl_rows]
    axes[1, 1].plot(vl_x, [r["cvar_sac"]["mean_daily_cost"] / 1000.0 for r in vl_rows], "o-", color="#2c7fb8", label="CVaR-SAC 总成本")
    axes[1, 1].plot(vl_x, [r["kf_rolling"]["mean_daily_cost"] / 1000.0 for r in vl_rows], "^--", color="#7570b3", label="KF-Rolling 总成本")
    axes[1, 1].plot(vl_x, [r["cvar_sac"]["mean_deg_cost"] / 1000.0 for r in vl_rows], "s:", color="#d95f02", label="CVaR-SAC 退化分项")
    axes[1, 1].set_title("电池寿命估值 v_loss (CNY/pt) 成本弹性", fontsize=9.8)
    axes[1, 1].set_xlabel("v_loss_cny_per_pt (CNY/pt SOH)")
    axes[1, 1].set_ylabel("成本 (kCNY/天)")
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    axes[1, 1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "p3_fig6_sensitivity_sweeps.png", dpi=220)
    plt.close(fig)

    # --- 图 C: 端到端不确定性传播 + 核心消融 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220)
    cf = s3["conformal_soh_uncertainty_propagation"]
    deltas = [r["soh_conformal_unc"] * 100.0 for r in cf]
    ax_u = axes[0]
    ax_u2 = ax_u.twinx()
    ax_u.plot(deltas, [r["cvar_sac"]["mean_daily_cost"] / 1000.0 for r in cf], "o-", color="#2c7fb8", lw=2.0, label="CVaR-SAC 日均成本")
    ax_u.plot(deltas, [r["cvar_sac"]["cvar90_daily_cost"] / 1000.0 for r in cf], "s--", color="#d95f02", lw=1.8, label="CVaR-SAC CVaR90")
    ax_u2.plot(deltas, [r["cvar_sac"]["p2_mean_flex_width_kw"] for r in cf], "^:", color="#1b9e77", lw=1.8, label="P2 平均可行域宽度 (kW)")
    ax_u.set_xlabel("P1 共形 SOH 不确定半径 δ_SOH (%)")
    ax_u.set_ylabel("P3 运行成本 (kCNY/天)", color="#2c7fb8")
    ax_u2.set_ylabel("P2 车队可达功率宽度 (kW)", color="#1b9e77")
    ax_u.set_title("P1 SOH 不确定度 → P2 柔性收缩 → P3 经济性传播链", fontsize=9.6)
    ax_u.set_ylim(195, 338)
    ax_u2.set_ylim(612, 662)
    lines1, labels1 = ax_u.get_legend_handles_labels()
    lines2, labels2 = ax_u2.get_legend_handles_labels()
    ax_u.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.0, loc="upper center")
    ax_u.grid(alpha=0.25)

    ab = s4["ablation_study"]
    ab_names = [f"{r['variant']} (viol={r['feeder_viol_pct']:.1f}%)" for r in ab]
    y = np.arange(len(ab))
    axes[1].barh(y - 0.18, [r["mean_daily_cost"] / 1000.0 for r in ab], height=0.35, color="#2c7fb8", label="日均总成本 (kCNY)")
    axes[1].barh(y + 0.18, [r["cvar90_daily_cost"] / 1000.0 for r in ab], height=0.35, color="#9e9ac8", label="CVaR90 尾部成本 (kCNY)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(ab_names, fontsize=8.2)
    axes[1].invert_yaxis()
    axes[1].set_xlim(170, max(r["cvar90_daily_cost"] / 1000.0 for r in ab) * 1.05)
    axes[1].set_xlabel("成本 (kCNY/天)")
    axes[1].set_title("全链路 9 组组件消融对照 (Unseen 106d)", fontsize=9.6)
    axes[1].legend(frameon=False, fontsize=8.2, loc="lower right")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "p3_fig7_uq_and_ablation.png", dpi=220)
    plt.close(fig)
    print(f"[P3 深度配图渲染完成] -> {FIG_DIR}")


if __name__ == "__main__":
    render_deep_figures()
