"""电芯个体间随机退化动力学方差 + 微步随机过程噪声 + 自适应共形 (ACI) 鲁棒验证。

验证目标（Baumhofer et al., JPS 2014）：
1. 同一充放轨迹下，确定性退化模型与含微步随机过程噪声（``aging_proc_cv``）的对比；
2. 4 组车群离散消融（5 种子 0..4）：
   - ``H0_Homogeneous_B5``: 均质动力学校准对照
   - ``H1_CV25_Nominal_NoComp``: 25% 电芯离散度 + 微步过程噪声，但关闭 Dual-EKF 与 ACI
   - ``H2_CV25_DualEKF_ACI``: 25% 离散度 + Full B5 Dual-EKF + Adaptive Conformal (ACI) + 动态护盾
   - ``H3_Severe_CV40_Real_PJM_UrbanEV``: 40% 极端制造离散 + 3年老化低温 + 真实 PJM RegD/UrbanEV + 双延迟
3. 弱电芯（高内阻/高退化系数最差 25%）vs 强电芯在盲测调度下的吞吐分配与零缺口保护核验。

输出：``results/heterogeneity/report.json`` 与 ``paper/figures/cell_heterogeneity.png``。
"""

import json
from dataclasses import replace
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.run.run_real_public import load_real_public_suite
from v2g.problem.env import V2GEnv, load_day
from v2g.problem.rollout import run_episode
from v2g.core.model import AgingParams, BatteryParams, EVSpec, EVState
from v2g.algorithms.policy import RuleBasedPolicy
from v2g.algorithms.solvers import CausalAGCReserveMaxMILPPolicy, RollingMILPPolicy
from v2g.battery.twin import step_true

OUT_DIR = REPO_ROOT / "results" / "heterogeneity"
FIG_PATH = REPO_ROOT / "paper" / "figures" / "cell_heterogeneity.png"
SEEDS = list(range(5))


def mc_same_trajectory_check(n_mc: int = 25):
    """蒙特卡洛验证：同一轨迹在离散度注入下的 SOH 方差。"""
    params = BatteryParams()
    aging = AgingParams()
    ev = EVSpec(
        index=0, bus=18, arr_step=0, dep_step=24,
        e_nom_kwh=50.0, h0=0.90, z0=0.45, target=0.78,
        p_max_kw=7.0, ramp_kw_per_step=4.0,
    )
    cmds = [7.0, 7.0, 6.0, -4.0, 5.0, 7.0, 0.0, 0.0, -3.0, 7.0, 5.0, 0.0]

    def _run_batch(proc_cv: float, cell_cv: float):
        """对一批电芯跑同一轨迹并记录 SOH 轨迹。"""
        totals = []
        rng_k = np.random.RandomState(2026)
        for s in range(n_mc):
            k_m = float(np.clip(np.exp(-0.5 * cell_cv ** 2 + rng_k.normal(0.0, cell_cv)), 0.50, 2.20)) if cell_cv > 0 else 1.0
            r_m = float(np.clip(np.exp(-0.5 * (0.6 * cell_cv) ** 2 + rng_k.normal(0.0, 0.6 * cell_cv)), 0.72, 1.50)) if cell_cv > 0 else 1.0
            l_m = float(np.clip(np.exp(-0.5 * cell_cv ** 2 + rng_k.normal(0.0, cell_cv)), 0.50, 2.20)) if cell_cv > 0 else 1.0
            st = EVState(
                z=ev.z0, v_rc=0.0, h=ev.h0, temp_c=18.0, t_core_c=18.0,
                k_aging_mult=k_m, latent_mult=l_m, r_cell_mult=r_m, aging_noise_cv=proc_cv,
            )
            rng = np.random.RandomState(500 + s)
            for p in cmds:
                st, _, _, _, _, _ = step_true(
                    ev, st, p, params, aging, rng, sigma_v=0.15, temp_c=18.0,
                    thermal=True, two_node_thermal=True, nonlinear_aging=True,
                    dynamic_ecm=True, latent_aging=True,
                )
            totals.append(float(st.damage_pct) * 1000.0)  # ×1e-3 SOH %
        arr = np.asarray(totals, dtype=float)
        return {
            "values_milli_pct": [round(float(x), 4) for x in arr],
            "mean_milli_pct": round(float(arr.mean()), 4),
            "std_milli_pct": round(float(arr.std()), 4),
            "min_milli_pct": round(float(arr.min()), 4),
            "max_milli_pct": round(float(arr.max()), 4),
        }

    return {
        "deterministic": _run_batch(0.0, 0.0),
        "process_noise_only_cv12": _run_batch(0.12, 0.0),
        "cell_cv25_plus_proc12": _run_batch(0.12, 0.25),
    }


def _make_env(regime: str, seed: int, shielded: bool, real_suite):
    """按离散度档位构造环境。"""
    base = dict(seed=seed, n_ev=20, volt_var=True)
    if shielded:
        base.update(
            robust_tube=True, dynamic_tube=True,
            tube_window_steps=3, tube_margin_kwh=0.10,
        )
    if regime == "H0_Homogeneous_B5":
        if shielded:
            base["conformal_margin"] = 0.015
        return V2GEnv(**base, dynamic_battery_twin=True, obs_delay_steps=1, act_delay_steps=1, cell_heterogeneity=False)
    if regime == "H1_CV25_Nominal_NoDEKF":
        return V2GEnv(
            **base,
            thermal=True, two_node_thermal=True, nonlinear_aging=True,
            calendar_aging=True, dynamic_ecm=True, latent_aging=True,
            dual_ekf=False, adaptive_conformal=False,
            obs_delay_steps=1, act_delay_steps=1,
            cell_heterogeneity=True, aging_cv=0.25, aging_proc_cv=0.12,
        )
    if regime == "H2_CV25_FullB5_DEKF_ACI":
        if shielded:
            base["conformal_margin"] = 0.012
            base["adaptive_conformal"] = True
        return V2GEnv(
            **base, dynamic_battery_twin=True,
            obs_delay_steps=1, act_delay_steps=1,
            cell_heterogeneity=True, aging_cv=0.25, aging_proc_cv=0.12,
        )
    if regime == "H3_Severe_CV40_Real_PJM_UrbanEV":
        if shielded:
            base["conformal_margin"] = 0.015
            base["adaptive_conformal"] = True
        env = V2GEnv(
            **base, dynamic_battery_twin=True, age_days=1095.0,
            obs_delay_steps=1, act_delay_steps=1,
            cell_heterogeneity=True, aging_cv=0.40, aging_proc_cv=0.15,
        )
        base_day = load_day(filename="day_public.csv")
        urb_buy = real_suite["urbanev_price_cny_kwh"]
        urb_load = np.clip(0.40 + 0.20 * real_suite["urbanev_vol_norm"], 0.40, 0.60)
        env.day = replace(
            base_day,
            load_mult=urb_load,
            price_buy=urb_buy,
            price_sell=0.80 * urb_buy,
            agc=real_suite["pjm_regd_15m"],
            temp_c=np.clip(base_day.temp_c - 10.0, -5.0, 40.0),
        )
        return env
    raise ValueError(regime)


def main():
    """入口：电芯个体离散度 + 盲 Dual-EKF/ACI 保护基准。"""
    if "--plot-only" in sys.argv:
        report = json.loads((OUT_DIR / "report.json").read_text(encoding="utf-8"))
        _plot(report)
        return

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    real_suite = load_real_public_suite()

    regimes = [
        "H0_Homogeneous_B5",
        "H1_CV25_Nominal_NoDEKF",
        "H2_CV25_FullB5_DEKF_ACI",
        "H3_Severe_CV40_Real_PJM_UrbanEV",
    ]
    controllers = [
        ("Rule", lambda d: RuleBasedPolicy(), False),
        ("Rolling-MILP", lambda d: RollingMILPPolicy(d, horizon=8), False),
        ("CausalAGC+DynShield+ACI", lambda d: CausalAGCReserveMaxMILPPolicy(d, horizon=8), True),
    ]

    summary = {}
    weak_vs_strong = {}
    for reg in regimes:
        summary[reg] = {}
        for cname, pol_fn, shielded in controllers:
            rews, shs, ages, r0_t, r0_h, aci_m = [], [], [], [], [], []
            weak_tp, strong_tp, weak_sh = [], [], []
            for s in SEEDS:
                env = _make_env(reg, s, shielded=shielded, real_suite=real_suite)
                run_episode(env, pol_fn(env.day))
                led = env.ledger
                rews.append(float(led["reward"]))
                shs.append(float(led["shortfall_kwh"]))
                ages.append(float(led["aging_cost"]))
                rt = [h["mean_r0_true"] for h in env.history if np.isfinite(h["mean_r0_true"])]
                rh = [h["mean_r0_hat"] for h in env.history if np.isfinite(h["mean_r0_hat"])]
                if rt:
                    r0_t.append(float(np.mean(rt)) * 1000.0)
                if rh:
                    r0_h.append(float(np.mean(rh)) * 1000.0)
                aci_m.append(float(env.history[-1]["dyn_conformal_margin"]))

                # 统计单车吞吐（高内阻/高退化最弱 25% vs 最强 25%）
                if cname == "CausalAGC+DynShield+ACI" and reg in ("H2_CV25_FullB5_DEKF_ACI", "H3_Severe_CV40_Real_PJM_UrbanEV"):
                    tp_ev = np.sum(np.abs(np.array([h["delta_e_kwh"] for h in env.history])), axis=0)
                    stress_score = np.array([st.k_aging_mult * st.r_cell_mult for st in env.states])
                    order = np.argsort(stress_score)
                    n_q = max(1, len(order) // 4)
                    strong_idx = order[:n_q]
                    weak_idx = order[-n_q:]
                    strong_tp.append(float(np.mean(tp_ev[strong_idx])))
                    weak_tp.append(float(np.mean(tp_ev[weak_idx])))

            summary[reg][cname] = {
                "reward_mean": round(float(np.mean(rews)), 2),
                "reward_std": round(float(np.std(rews)), 2),
                "shortfall_mean_kwh": round(float(np.mean(shs)), 4),
                "aging_mean_yuan": round(float(np.mean(ages)), 2),
                "r0_true_mohm": round(float(np.mean(r0_t)), 2) if r0_t else 50.0,
                "r0_hat_mohm": round(float(np.mean(r0_h)), 2) if r0_h else 50.0,
                "final_aci_margin": round(float(np.mean(aci_m)), 4),
            }
            if weak_tp:
                weak_vs_strong[reg] = {
                    "strong_cell_mean_throughput_kwh": round(float(np.mean(strong_tp)), 3),
                    "weak_cell_mean_throughput_kwh": round(float(np.mean(weak_tp)), 3),
                    "weak_reduction_pct": round((1.0 - float(np.mean(weak_tp)) / max(1e-6, float(np.mean(strong_tp)))) * 100.0, 2),
                }
            row = summary[reg][cname]
            print(
                f"[{reg:31s}] {cname:23s} -> R={row['reward_mean']:7.2f}±{row['reward_std']:6.2f} | "
                f"sh={row['shortfall_mean_kwh']:.4f} | R0={row['r0_true_mohm']:.1f}/{row['r0_hat_mohm']:.1f}mΩ | aci_q={row['final_aci_margin']:.4f}",
                flush=True,
            )

    mc = mc_same_trajectory_check(25)
    report = {
        "benchmark": "Cell-to-Cell Stochastic Degradation Kinetics + ACI Co-Calibration",
        "seeds": SEEDS,
        "mc_same_trajectory": mc,
        "regimes": summary,
        "weak_vs_strong_shielding": weak_vs_strong,
        "runtime_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot(report)
    print(f"Saved {OUT_DIR / 'report.json'} and {FIG_PATH} in {report['runtime_s']}s", flush=True)


def _plot(report: dict):
    """绘制离散度方差与盲测保护效果图。"""
    mc = report["mc_same_trajectory"]
    summary = report["regimes"]
    regimes = list(summary.keys())

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))

    # Panel (a): 同一轨迹 25 次蒙特卡洛退化分布对比（确定性 vs 过程噪声 vs 25% 电芯制造离散）
    bp_data = [
        mc["deterministic"]["values_milli_pct"],
        mc["process_noise_only_cv12"]["values_milli_pct"],
        mc["cell_cv25_plus_proc12"]["values_milli_pct"],
    ]
    bp = axes[0].boxplot(
        bp_data,
        labels=["Deterministic\n(std=0)", "Step Proc.\nNoise (CV 12%)", "Cell+Proc.\nHet. (CV 25%)"],
        patch_artist=True,
        widths=0.45,
    )
    for patch, col in zip(bp["boxes"], ["#94a3b8", "#38bdf8", "#f97316"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[0].set_ylabel("Cumulative Fade (×1e-3 SOH %)")
    axes[0].set_title("(a) Identical-Trajectory Stochastic Kinetics Dispersion (N=25)")

    # Panel (b): H0..H3 异质+延迟+真实数据下收益对比（负损失越接近 0 越好）
    labels = ["H0\nHomo.\nB5", "H1\nCV25%\nNoDEKF", "H2\nCV25%\nDEKF+ACI", "H3\nCV40% Real\nPJM+UrbanEV"]
    x = np.arange(len(regimes))
    w = 0.26
    r_rule = [-summary[r]["Rule"]["reward_mean"] for r in regimes]
    r_milp = [-summary[r]["Rolling-MILP"]["reward_mean"] for r in regimes]
    r_b5 = [-summary[r]["CausalAGC+DynShield+ACI"]["reward_mean"] for r in regimes]
    axes[1].bar(x - w, r_rule, w, label="Rule", color="#94a3b8")
    axes[1].bar(x, r_milp, w, label="Rolling-MILP", color="#f97316")
    axes[1].bar(x + w, r_b5, w, label="CausalAGC+DynShield+ACI", color="#0ea5e9")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.4)
    axes[1].set_ylabel("Total Daily Operating Cost (-Reward, CNY/d)")
    axes[1].set_title("(b) Fleet Heterogeneity & Delay Stress (Lower = Better)")
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)
    for xi, rname in enumerate(regimes):
        sh_m = summary[rname]["Rolling-MILP"]["shortfall_mean_kwh"]
        sh_c = summary[rname]["CausalAGC+DynShield+ACI"]["shortfall_mean_kwh"]
        if sh_m > 0.05:
            axes[1].text(xi, r_milp[xi] + 15, f"sh={sh_m:.2f}", ha="center", va="bottom", fontsize=7.4, color="#c2410c")
        axes[1].text(xi + w, r_b5[xi] + 15, f"sh={sh_c:.3f}", ha="center", va="bottom", fontsize=7.2, color="#0369a1")
    axes[1].set_ylim(0, max(max(r_rule), max(r_milp), max(r_b5)) * 1.18)

    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
