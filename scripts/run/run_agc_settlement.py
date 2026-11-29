"""斜坡带宽约束入网申报 + 4 s PJM 绩效得分经济清算闭环。

验证核心机制：
1. ``Uncapped_PureEV_Rule`` / ``Uncapped_PureEV_CausalAGC``：15 min 调度器无视 4 s 秒级爬坡带宽盲目报满备用，
   在真实 PJM RegD 4 s 波形重放清算下，由于 EV 跟踪大幅滞后/饱和导致 PJM 复合绩效 ``perf_score < 0.75``，
   不仅失去全额备用补贴，而且触发主账本备用倒扣（``reserve_clawback``）；
2. ``RampBid_PureEV_CausalAGC``：启用 ``ramp_constrained_reserve=True``，按可跟踪斜坡带宽截断申报，
   主动少报但守住 ``perf_score >= 0.75`` 门槛，消除违约倒扣并拿到合规正净收益；
3. ``Hybrid_EV_BESS_CausalAGC``：配置站内小型高速混储（75 kW / 25 kWh）承担秒级剧烈反转，
   在斜坡+混储全口径带宽下解锁车群完整备用空间，取得最高绩效分（> 0.90）与最高净备用收入；
4. 扫频纯 EV 调节窗口 ``reg_window_s in [20, 40, 60, 90, 120, 180]``，刻画合规拐点与绩效-收益权衡曲线。

输出：``results/agc_settlement/report.json`` 与 ``paper/figures/agc_settlement.png``。
"""

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.algorithms.policy import RuleBasedPolicy
from v2g.algorithms.solvers import CausalAGCReserveMaxMILPPolicy

OUT_DIR = REPO_ROOT / "results" / "agc_settlement"
FIG_PATH = REPO_ROOT / "paper" / "figures" / "agc_settlement.png"
SEEDS = list(range(5))


def _load_pjm_4s():
    """加载真实 PJM RegD 4 秒波形切片。"""
    path = REPO_ROOT / "data" / "pjm_regd_4s.csv"
    return np.loadtxt(path, comments="#", skiprows=1)


def _eval_regime(name: str, pjm_4s: np.ndarray, ramp_constrained: bool,
                 reg_window_s: float, bess_power_kw: float, bess_kwh: float,
                 use_rule: bool = False):
    """在一种申报机制下评估绩效分与备用净结算。"""
    rews, res_revs, clawbacks, perfs, up_dns, shortfalls = [], [], [], [], [], []
    for s in SEEDS:
        env = V2GEnv(
            seed=s,
            n_ev=20,
            robust_tube=not use_rule,
            dynamic_tube=not use_rule,
            tube_window_steps=3,
            tube_margin_kwh=0.08,
            ramp_constrained_reserve=ramp_constrained,
            reg_window_s=reg_window_s,
            agc_perf_settlement=True,
            agc_4s_signal=pjm_4s,
            bess_power_kw=bess_power_kw,
            bess_kwh=bess_kwh,
        )
        if use_rule:
            pol = RuleBasedPolicy()
        else:
            bw = env.fleet_max_reserve_bw_kw() if ramp_constrained else None
            pol = CausalAGCReserveMaxMILPPolicy(env.day, horizon=10, max_reserve_bw_kw=bw)
        run_episode(env, pol)
        led = env.ledger
        res_steps = [h for h in env.history if h["up_kw"] + h["dn_kw"] > 1e-6]
        mean_perf = float(np.mean([h["perf_score"] for h in res_steps])) if res_steps else 1.0
        mean_bid = float(np.mean([h["up_kw"] + h["dn_kw"] for h in res_steps])) if res_steps else 0.0
        rews.append(float(led["reward"]))
        res_revs.append(float(led["reserve_revenue"]))
        clawbacks.append(float(led["reserve_clawback"]))
        perfs.append(mean_perf)
        up_dns.append(mean_bid)
        shortfalls.append(float(led["shortfall_kwh"]))

    return {
        "name": name,
        "reward_mean": round(float(np.mean(rews)), 2),
        "reward_std": round(float(np.std(rews)), 2),
        "cost_mean": round(-float(np.mean(rews)), 2),
        "reserve_revenue_mean": round(float(np.mean(res_revs)), 2),
        "reserve_clawback_mean": round(float(np.mean(clawbacks)), 2),
        "perf_score_mean": round(float(np.mean(perfs)), 4),
        "bid_reserve_kw_mean": round(float(np.mean(up_dns)), 2),
        "shortfall_mean_kwh": round(float(np.mean(shortfalls)), 4),
    }


def main():
    """入口：斜坡限报 vs 盲目虚报 vs 混储 BESS 的经济清算对比。"""
    if "--plot-only" in sys.argv:
        report = json.loads((OUT_DIR / "report.json").read_text(encoding="utf-8"))
        _plot(report)
        return

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    pjm_4s = _load_pjm_4s()

    configs = [
        ("Uncapped_PureEV_Rule", False, 60.0, 0.0, 0.0, True),
        ("Uncapped_PureEV_CausalAGC", False, 60.0, 0.0, 0.0, False),
        ("RampBid_PureEV_CausalAGC", True, 60.0, 0.0, 0.0, False),
        ("Hybrid_EV_BESS_CausalAGC", True, 60.0, 75.0, 25.0, False),
    ]
    regimes = {}
    for cname, rc, rw, bp, bk, ur in configs:
        res = _eval_regime(cname, pjm_4s, rc, rw, bp, bk, use_rule=ur)
        regimes[cname] = res
        print(
            f"[{cname:26s}] Cost={res['cost_mean']:6.2f} | ResNet={res['reserve_revenue_mean']:6.2f} "
            f"| Claw={res['reserve_clawback_mean']:5.2f} | Perf={res['perf_score_mean']:.3f} "
            f"| Bid={res['bid_reserve_kw_mean']:5.1f}kW | sh={res['shortfall_mean_kwh']:.4f}",
            flush=True,
        )

    sweep_windows = [20.0, 40.0, 60.0, 90.0, 120.0, 180.0]
    window_sweep = []
    for rw in sweep_windows:
        res = _eval_regime(f"PureEV_rw{int(rw)}s", pjm_4s, True, rw, 0.0, 0.0, use_rule=False)
        res["reg_window_s"] = rw
        window_sweep.append(res)
        print(
            f"[Sweep rw={int(rw):3d}s] Perf={res['perf_score_mean']:.3f} | "
            f"ResNet={res['reserve_revenue_mean']:6.2f} | Claw={res['reserve_clawback_mean']:5.2f} "
            f"| Bid={res['bid_reserve_kw_mean']:5.2f}kW",
            flush=True,
        )

    report = {
        "benchmark": "Ramp-Constrained Reserve Bid + 4s PJM Performance Score Closed-Loop Settlement",
        "seeds": SEEDS,
        "perf_threshold": 0.75,
        "regimes": regimes,
        "pure_ev_window_sweep": window_sweep,
        "runtime_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot(report)
    print(f"Saved {OUT_DIR / 'report.json'} and {FIG_PATH} in {report['runtime_s']}s", flush=True)


def _plot(report: dict):
    """绘制申报机制对比与绩效清算图。"""
    regs = report["regimes"]
    sweep = report["pure_ev_window_sweep"]

    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6))

    # Panel (a): 四种闭环机制的 净备用补贴 vs PJM 绩效得分
    keys = [
        "Uncapped_PureEV_Rule",
        "Uncapped_PureEV_CausalAGC",
        "RampBid_PureEV_CausalAGC",
        "Hybrid_EV_BESS_CausalAGC",
    ]
    labels = [
        "Uncapped\nPureEV Rule",
        "Uncapped\nPureEV AGC-MILP",
        "RampBid (60s)\nPureEV AGC-MILP",
        "Hybrid EV+BESS\n(75kW/25kWh)",
    ]
    x = np.arange(len(keys))
    res_net = [regs[k]["reserve_revenue_mean"] for k in keys]
    perfs = [regs[k]["perf_score_mean"] for k in keys]
    colors = ["#94a3b8", "#ef4444", "#0ea5e9", "#10b981"]

    bars = axes[0].bar(x, res_net, width=0.52, color=colors, edgecolor="#1e293b", linewidth=0.7)
    axes[0].axhline(0.0, color="#334155", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.3)
    axes[0].set_ylabel("Net Settled Reserve Revenue (CNY/day)")
    axes[0].set_title("(a) 4s PJM Performance-Adjusted Reserve Settlement")

    ymin = min(min(res_net) * 2.15, -82.0)
    ymax = max(max(res_net) * 1.25, 110.0)
    axes[0].set_ylim(ymin, ymax)

    for xi, (val, pf) in enumerate(zip(res_net, perfs)):
        status = f"Perf={pf:.2f}"
        if val < 0:
            axes[0].annotate(
                f"{val:+.1f} CNY\n({status} <0.75)",
                (xi, val),
                textcoords="offset points",
                xytext=(0, -24),
                ha="center",
                fontsize=7.6,
                color="#b91c1c",
                fontweight="bold",
            )
        else:
            axes[0].annotate(
                f"{val:+.1f} CNY\n({status})",
                (xi, val),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7.6,
                color="#0f172a",
            )

    # Panel (b): Pure-EV 调节窗口扫频 (Perf Score & Settled Reserve) + Hybrid star
    rws = [d["reg_window_s"] for d in sweep]
    p_scores = [d["perf_score_mean"] for d in sweep]
    r_nets = [d["reserve_revenue_mean"] for d in sweep]

    ax2 = axes[1].twinx()
    l1 = axes[1].plot(rws, p_scores, "-o", lw=2.2, color="#0ea5e9", label="Pure-EV PJM Perf Score")
    l2 = ax2.plot(rws, r_nets, "-s", lw=2.2, color="#f97316", label="Pure-EV Net Reserve (CNY/d)")
    l3 = axes[1].axhline(0.75, color="#dc2626", linestyle="--", lw=1.3, label="PJM Clawback Threshold (0.75)")
    hyb_p = regs["Hybrid_EV_BESS_CausalAGC"]["perf_score_mean"]
    hyb_r = regs["Hybrid_EV_BESS_CausalAGC"]["reserve_revenue_mean"]
    sc_pt = ax2.scatter([60.0], [hyb_r], marker="*", s=220, color="#10b981", zorder=6,
                        label=f"Hybrid EV+BESS (Perf={hyb_p:.2f}, {hyb_r:+.1f} CNY)")

    axes[1].set_xlabel("Pure-EV Ramp-Constrained Window reg_window_s (s)")
    axes[1].set_ylabel("4s PJM Composite Performance Score", color="#0369a1")
    ax2.set_ylabel("Net Reserve Revenue (CNY/day)", color="#c2410c")
    axes[1].set_ylim(0.55, 1.05)
    ax2.set_ylim(min(min(r_nets) - 15.0, -35.0), hyb_r * 1.28)
    ax2.grid(False)
    axes[1].set_title("(b) Ramp Bandwidth Inflection & Hybrid BESS Unlock")

    lines = l1 + l2 + [l3, sc_pt]
    lbls = [ln.get_label() for ln in lines]
    axes[1].legend(lines, lbls, loc="upper right", fontsize=7.5, frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
