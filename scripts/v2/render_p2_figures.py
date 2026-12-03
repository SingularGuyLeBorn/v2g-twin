"""P2（柔性计算、两级硬安全护盾、因果日前包络与 AC 审计）论文级图表渲染脚本。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v2g_v2.core.paths import RESULTS_DIR

RES_DIR = RESULTS_DIR / "v2" / "p2_flex_dispatch"
FIG_DIR = RES_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_all_p2_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    e1 = json.loads((RES_DIR / "p2_e1_parity.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES_DIR / "p2_e2_shield_flex.json").read_text(encoding="utf-8"))
    e3 = json.loads((RES_DIR / "p2_e3_ac_audit.json").read_text(encoding="utf-8"))

    # --- 图 1: P2 健康-热降额与共形安全收缩柔性曲面 ---
    fs = e2["flex_surface"]
    soh_g = np.array(fs["soh_grid"]) * 100.0
    temp_g = np.array(fs["temp_grid"])
    z_no_q = np.array(fs["hi_mw_no_qhat"])
    z_q002 = np.array(fs["hi_mw_qhat_002"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)
    im0 = axes[0].imshow(z_no_q, origin="lower", aspect="auto",
                         extent=[temp_g[0], temp_g[-1], soh_g[0], soh_g[-1]], cmap="YlGnBu")
    axes[0].set_title("P2 健康–热降额聚合可用充电功率上限 (MW, q_hat=0)")
    axes[0].set_xlabel("环境/电芯估计温度 (°C)")
    axes[0].set_ylabel("车队估计健康度 SOH (%)")
    plt.colorbar(im0, ax=axes[0], label="聚合充电上界 (MW)")

    shrink_kw = (z_no_q - z_q002) * 1000.0
    im1 = axes[1].imshow(shrink_kw, origin="lower", aspect="auto",
                         extent=[temp_g[0], temp_g[-1], soh_g[0], soh_g[-1]], cmap="OrRd")
    axes[1].set_title("Conformal 不确定度 (q_hat=2%) 触发的安全功率收缩量 (kW)")
    axes[1].set_xlabel("环境/电芯估计温度 (°C)")
    axes[1].set_ylabel("车队估计健康度 SOH (%)")
    plt.colorbar(im1, ax=axes[1], label="安全收缩裕度 (kW)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p2_f1_flexibility_derating.png")
    plt.close(fig)

    # --- 图 2: 安全护盾 106 天未见轨防越限 + 高温日 24h 轨迹 ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=220)
    days = np.arange(259, 365)
    axes[0].plot(days, e2["unshielded_v_min_daily"], color="#c0392b", lw=1.4, label="无护盾（激进策略）")
    axes[0].plot(days, e2["shielded_v_min_daily"], color="#2980b9", lw=1.6, label="两级硬护盾（同激进策略）")
    axes[0].axhline(0.940, color="#111111", ls="--", lw=1.2, label="安全红线 0.940 p.u.")
    axes[0].set_title("未见 106 天每日全网最低节点电压 V_min")
    axes[0].set_xlabel("未见测试日序号 (Day)")
    axes[0].set_ylabel("最低母线电压 (p.u.)")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.25)

    tr_s = e2["peak_day_trace_shielded_stress"]
    tr_u = e2["peak_day_trace_unshielded_stress"]
    tr_kf = e2["peak_day_trace_kf"]
    hrs = np.arange(24)
    axes[1].plot(hrs, tr_u["v_min_ldf"], color="#c0392b", ls=":", lw=1.6, label="激进策略（无护盾）")
    axes[1].plot(hrs, tr_s["v_min_ldf"], color="#2980b9", lw=1.8, label="激进策略 + 两级护盾")
    axes[1].plot(hrs, tr_kf["v_min_ldf"], color="#27ae60", lw=1.5, label="KF-Rolling + 两级护盾")
    axes[1].axhline(0.940, color="#111111", ls="--", lw=1.2)
    axes[1].set_title(f"极端负荷测试日 (Day {e2['peak_day_idx']}) 24h 最低电压演化")
    axes[1].set_xlabel("时段 (h)")
    axes[1].set_ylabel("最低母线电压 (p.u.)")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p2_f2_shield_safety_106d.png")
    plt.close(fig)

    # --- 图 3: 日前包络因果采样审计 + LinDistFlow vs 精确 AC 潮流对比 ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5), dpi=220)
    ca = e1["causal_envelope_audit_0_30"]
    d_ca = [x["day"] for x in ca]
    m_ca = [x["max_sampled_hist_day"] for x in ca]
    axes[0].plot(d_ca[1:], d_ca[1:], color="#111111", ls="--", lw=1.2, label="因果边界 y = day_idx")
    axes[0].scatter(d_ca[1:], m_ca[1:], color="#16a085", s=26, label="实际最大抽样历史日 (< day_idx)")
    axes[0].set_title("日前包络历史抽样因果审计（Days 1..30）")
    axes[0].set_xlabel("当前决策日 (day_idx)")
    axes[0].set_ylabel("抽样池最大历史日序号")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.25)

    gaps_pu = np.array(e3["daily_ac_max_diff"])
    axes[1].plot(np.arange(259, 365), gaps_pu * 1000.0, color="#8e44ad", lw=1.3, label="日最大 |V_LDF - V_AC|")
    axes[1].axhline(np.mean(gaps_pu) * 1000.0, color="#e67e22", ls="--", lw=1.2,
                    label=f"均值 = {np.mean(gaps_pu)*1000:.2f} (1e-3 p.u.)")
    axes[1].set_title("106 天测试轨 LinDistFlow vs 前推回代 AC 电压差审计")
    axes[1].set_xlabel("未见测试日序号 (Day)")
    axes[1].set_ylabel("最大电压偏差 (1e-3 p.u.)")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p2_f3_causal_and_ac_audit.png")
    plt.close(fig)
    print(f"[P2 出图完成] 输出目录: {FIG_DIR}")


if __name__ == "__main__":
    render_all_p2_figures()
