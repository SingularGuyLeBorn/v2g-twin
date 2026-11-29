"""(B5): 大而全动态电化学-电热-潜伏退化-延迟孪生与 Dual-EKF 消融实验。

覆盖 6 组渐进消融工况 (5 seeds 0..4) + 单车 Dual-EKF 内阻跟踪实验 + 潜伏析锂剥离延迟实验，
并生成论文插图 ``paper/figures/dynamic_twin.png`` 与完整报告
``results/dynamic_twin/report.json``。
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
from v2g.battery.soh import PinnSohObserver, load_soh_sessions
from v2g.algorithms.solvers import (
    CausalAGCReserveMaxMILPPolicy,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
)
from v2g.battery.twin import dual_ekf_step, ekf_step, initial_states, step_true

OUT_DIR = REPO_ROOT / "results" / "dynamic_twin"
FIG_PATH = REPO_ROOT / "paper" / "figures" / "dynamic_twin.png"
SEEDS = list(range(5))


def _make_env(regime: str, seed: int, ctrl_shield: bool = False, sessions=None):
    """按消融档位 A0-A6 构造对应物理配置的环境。"""
    base_kw = dict(seed=seed, n_ev=20, volt_var=True)
    if ctrl_shield:
        base_kw.update(
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.10,
        )
    if regime == "A0_Static_Base":
        return V2GEnv(**base_kw)
    if regime == "A1_DynECM_Thermal_NL":
        return V2GEnv(
            **base_kw,
            thermal=True,
            two_node_thermal=True,
            nonlinear_aging=True,
            calendar_aging=True,
            dynamic_ecm=True,
        )
    if regime == "A2_Plus_LatentPlating":
        return V2GEnv(
            **base_kw,
            thermal=True,
            two_node_thermal=True,
            nonlinear_aging=True,
            calendar_aging=True,
            dynamic_ecm=True,
            latent_aging=True,
        )
    if regime == "A3_Delay_Obs1_Act1_NoDEKF":
        return V2GEnv(
            **base_kw,
            thermal=True,
            two_node_thermal=True,
            nonlinear_aging=True,
            calendar_aging=True,
            dynamic_ecm=True,
            latent_aging=True,
            dual_ekf=False,
            obs_delay_steps=1,
            act_delay_steps=1,
        )
    if regime == "A4_Full_B5_With_DualEKF":
        if ctrl_shield:
            base_kw["conformal_margin"] = 0.015
        return V2GEnv(
            **base_kw,
            dynamic_battery_twin=True,
            obs_delay_steps=1,
            act_delay_steps=1,
        )
    if regime == "A5_Aged_Cold_PINN_Stress":
        if ctrl_shield:
            base_kw["conformal_margin"] = 0.020
        env = V2GEnv(
            **base_kw,
            soh_observer=PinnSohObserver(),
            soh_sessions=sessions,
            age_days=1095.0,
            dynamic_battery_twin=True,
            obs_delay_steps=1,
            act_delay_steps=1,
        )
        # 构造低温高阻抗工况 (-12 °C 降温偏移)
        env.day = replace(env.day, temp_c=np.clip(env.day.temp_c - 12.0, -5.0, 40.0))
        return env
    if regime == "A6_Real_PJM_UrbanEV_FullB5":
        if ctrl_shield:
            base_kw["conformal_margin"] = 0.015
        env = V2GEnv(
            **base_kw,
            age_days=730.0,
            dynamic_battery_twin=True,
            obs_delay_steps=1,
            act_delay_steps=1,
        )
        real_suite = load_real_public_suite()
        base_day = load_day(filename="day_public.csv")
        regd = real_suite["pjm_regd_15m"]
        urb_buy = real_suite["urbanev_price_cny_kwh"]
        urb_load = np.clip(0.40 + 0.20 * real_suite["urbanev_vol_norm"], 0.40, 0.60)
        env.day = replace(base_day, load_mult=urb_load, price_buy=urb_buy, price_sell=0.80 * urb_buy, agc=regd)
        return env
    raise ValueError(f"Unknown regime: {regime}")


def run_cell_diagnostics():
    """单车尺度两项机理验证：(1) Dual-EKF 内阻演化与SOC追踪；(2) 潜伏析锂弛豫延迟对比。"""
    params = BatteryParams()
    aging = AgingParams()
    ev = EVSpec(
        index=0, bus=18, arr_step=0, dep_step=32,
        e_nom_kwh=50.0, h0=0.80, z0=0.35, target=0.80,
        p_max_kw=7.0, ramp_kw_per_step=4.0,
    )

    # 1) Dual-EKF vs 1RC-EKF 在 3 年老化冷态电池上的 R0 与 SOC 追踪
    rng1 = np.random.RandomState(42)
    rng2 = np.random.RandomState(42)
    st_t, twin_dekf = initial_states(ev, rng1, temp_c=10.0, params=params)
    _, twin_1rc = initial_states(ev, rng2, temp_c=10.0, params=params)
    twin_dekf.r0_hat = 0.048
    t_series, r0_true_arr, r0_dekf_arr, r0_static_arr = [], [], [], []
    t_core_arr, t_surf_arr = [], []
    soc_err_dekf, soc_err_1rc = [], []
    st_1rc = replace(st_t)

    profile = [7.0, 7.0, 5.5, -4.5, 6.0, 7.0, -5.0, 4.0] * 3
    for k, p_cmd in enumerate(profile):
        st_t, u_meas, _, _, _, _ = step_true(
            ev, st_t, p_cmd, params, aging, rng1,
            sigma_v=0.18, temp_c=10.0, thermal=True, two_node_thermal=True,
            nonlinear_aging=True, dynamic_ecm=True, latent_aging=True,
        )
        # 1RC 对照仅看静态内阻
        st_1rc = st_t
        twin_1rc = ekf_step(ev, twin_1rc, p_cmd, st_t.h, u_meas, params, r_var=0.12)
        twin_dekf = dual_ekf_step(
            ev, twin_dekf, p_cmd, st_t.h, u_meas, params, r_var=0.12, t_core_est=st_t.t_core_c,
        )
        t_series.append((k + 1) * 0.25)
        r0_true_arr.append(float(st_t.r0_eff))
        r0_dekf_arr.append(float(twin_dekf.r0_hat))
        r0_static_arr.append(float(params.r0_ohm))
        t_core_arr.append(float(st_t.t_core_c))
        t_surf_arr.append(float(st_t.temp_c))
        soc_err_dekf.append(abs(float(twin_dekf.z_hat - st_t.z)))
        soc_err_1rc.append(abs(float(twin_1rc.z_hat - st_t.z)))

    # 2) 潜伏析锂弛豫延迟实验：先快充 8 步，再静置 12 步，对比瞬间老化的暴露延迟
    rng_a = np.random.RandomState(9)
    rng_b = np.random.RandomState(9)
    st_inst = EVState(z=0.65, v_rc=0.0, h=0.90, temp_c=8.0, t_core_c=8.0, sei_rel=1.18)
    st_lat = replace(st_inst)
    hours_lat, dmg_inst_cum, dmg_lat_cum, pool_arr = [], [], [], []
    cmds = [7.0] * 8 + [0.0] * 12
    for k, p_cmd in enumerate(cmds):
        st_inst, _, _, _, _, _ = step_true(
            ev, st_inst, p_cmd, params, aging, rng_a,
            sigma_v=0.0, temp_c=8.0, nonlinear_aging=True, dynamic_ecm=True, latent_aging=False,
        )
        st_lat, _, _, _, _, _ = step_true(
            ev, st_lat, p_cmd, params, aging, rng_b,
            sigma_v=0.0, temp_c=8.0, nonlinear_aging=True, dynamic_ecm=True, latent_aging=True,
        )
        hours_lat.append((k + 1) * 0.25)
        dmg_inst_cum.append(float(st_inst.damage_pct))
        dmg_lat_cum.append(float(st_lat.damage_pct))
        pool_arr.append(float(st_lat.latent_dmg_pct))

    return {
        "dekf_vs_1rc": {
            "hours": t_series,
            "r0_true": r0_true_arr,
            "r0_dekf": r0_dekf_arr,
            "r0_static": r0_static_arr,
            "t_core": t_core_arr,
            "t_surf": t_surf_arr,
            "r0_final_true_mohm": round(r0_true_arr[-1] * 1000.0, 2),
            "r0_final_dekf_mohm": round(r0_dekf_arr[-1] * 1000.0, 2),
            "r0_final_err_pct": round(abs(r0_dekf_arr[-1] - r0_true_arr[-1]) / max(1e-6, r0_true_arr[-1]) * 100.0, 2),
            "r0_static_err_pct": round(abs(r0_static_arr[-1] - r0_true_arr[-1]) / max(1e-6, r0_true_arr[-1]) * 100.0, 2),
            "soc_mae_dekf": round(float(np.mean(soc_err_dekf)), 5),
            "soc_mae_1rc": round(float(np.mean(soc_err_1rc)), 5),
        },
        "latent_plating": {
            "hours": hours_lat,
            "dmg_inst_cum_pct": dmg_inst_cum,
            "dmg_lat_cum_pct": dmg_lat_cum,
            "latent_pool_pct": pool_arr,
            "rest_exposure_gain_pct": round(dmg_lat_cum[-1] - dmg_lat_cum[7], 6),
            "inst_rest_pct": round(dmg_inst_cum[-1] - dmg_inst_cum[7], 6),
            "sei_rel_final": round(float(st_lat.sei_rel), 5),
        },
    }


def run_multiday_b5(n_days: int = 30, seed: int = 0):
    """30 天连续跨日 Full B5 老化演化对比（携带 SOH、累计损伤与 SEI 孔隙演化）。"""
    out = {}
    for cname, pol_fn, use_shield in [
        ("Rule", lambda day: RuleBasedPolicy(), False),
        ("Rolling-MILP", lambda day: RollingMILPPolicy(day, horizon=8), False),
        ("CausalAGC+DynShield", lambda day: CausalAGCReserveMaxMILPPolicy(day, horizon=8), True),
    ]:
        env_kw = dict(
            seed=seed, n_ev=20, volt_var=True,
            dynamic_battery_twin=True, obs_delay_steps=1, act_delay_steps=1,
            age_days=365.0,
        )
        if use_shield:
            env_kw.update(
                robust_tube=True, dynamic_tube=True,
                tube_window_steps=3, tube_margin_kwh=0.10, conformal_margin=0.015,
            )
        env = V2GEnv(**env_kw)
        pol = pol_fn(env.day)
        soh_vec = [0.95] * env.n_ev
        dmg_vec = [0.0] * env.n_ev
        sei_vec = [1.075] * env.n_ev
        total_rew = 0.0
        total_sh = 0.0
        total_age = 0.0
        r0_series = []
        soh_series = []
        for d in range(n_days):
            env.reset(seed=seed + d, soh=soh_vec, damage_pct=dmg_vec)
            for i, sei_v in enumerate(sei_vec):
                env.states[i].sei_rel = float(sei_v)
            obs = env._observation()
            done = False
            while not done:
                obs, _, done, _ = env.step(pol.act(obs))
            led = env.ledger
            total_rew += float(led["reward"])
            total_sh += float(led["shortfall_kwh"])
            total_age += float(led["aging_cost"])
            soh_vec = [float(st.h) for st in env.states]
            dmg_vec = [float(st.damage_pct) for st in env.states]
            sei_vec = [float(st.sei_rel) for st in env.states]
            r0_mean = float(np.mean([st.r0_eff for st in env.states])) * 1000.0
            r0_series.append(round(r0_mean, 3))
            soh_series.append(round(float(np.mean(soh_vec)) * 100.0, 4))
        out[cname] = {
            "total_reward_30d": round(total_rew, 2),
            "total_aging_30d": round(total_age, 2),
            "total_shortfall_30d_kwh": round(total_sh, 4),
            "final_mean_soh_pct": soh_series[-1],
            "soh_loss_30d_pct": round(95.0 - soh_series[-1], 4),
            "final_mean_r0_mohm": r0_series[-1],
            "final_mean_sei_rel": round(float(np.mean(sei_vec)), 4),
            "r0_curve_mohm": r0_series,
            "soh_curve_pct": soh_series,
        }
        print(
            f"[30d Full B5] {cname:21s} -> Rew30d={out[cname]['total_reward_30d']:.1f} | "
            f"SOH_loss={out[cname]['soh_loss_30d_pct']:.4f}% | R0_end={out[cname]['final_mean_r0_mohm']:.2f}mΩ | "
            f"sh={out[cname]['total_shortfall_30d_kwh']:.4f}",
            flush=True,
        )
    return out


def _plot_figure(report: dict):
    """绘制 7 档消融与 30 天 B5 演化图。"""
    ablation_summary = report["regimes"]
    diag = report["cell_diagnostics"]
    regimes = list(ablation_summary.keys())

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # Panel A: 7 消融工况下的离站缺口对比
    reg_labels = ["A0\nStatic", "A1\n+Dyn\nECM", "A2\n+Latent\nPlate", "A3\n+Delay\nNoDEKF", "A4\nFull B5\nDEKF", "A5\nAged\nCold", "A6\nReal PJM\n+UrbanEV"]
    x = np.arange(len(regimes))
    width = 0.26
    sh_milp = [ablation_summary[r]["Rolling-MILP"]["shortfall_mean_kwh"] for r in regimes]
    sh_rm = [ablation_summary[r]["ReserveMax-NoShield"]["shortfall_mean_kwh"] for r in regimes]
    sh_b5 = [ablation_summary[r]["CausalAGC+DynShield"]["shortfall_mean_kwh"] for r in regimes]

    axes[0].bar(x - width, sh_milp, width, label="Rolling-MILP", color="#64748b")
    axes[0].bar(x, sh_rm, width, label="ReserveMax (No Shield)", color="#f97316")
    axes[0].bar(x + width, sh_b5, width, label="CausalAGC+DynShield", color="#0ea5e9")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(reg_labels, fontsize=8.0)
    axes[0].set_ylim(0.0, 7.6)
    axes[0].set_ylabel("Mean Departure Shortfall (kWh)")
    axes[0].set_title("(a) Cumulative Physics & Delay Ablation")
    axes[0].legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)
    for xi, v in enumerate(sh_rm):
        if v > 0.08:
            axes[0].text(xi, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#c2410c")
    for xi, v in enumerate(sh_b5):
        axes[0].text(xi + width, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, color="#0369a1")

    # Panel B: Dual-EKF 内阻追踪与核心-表面温差
    dk = diag["dekf_vs_1rc"]
    hrs = dk["hours"]
    axes[1].plot(hrs, np.array(dk["r0_true"]) * 1000.0, "-", lw=2.2, color="#0f172a", label="True $R_0(h,T_c)$")
    axes[1].plot(hrs, np.array(dk["r0_dekf"]) * 1000.0, "--", lw=2.0, color="#0ea5e9", label="Dual-EKF $\\hat{R}_0$")
    axes[1].plot(hrs, np.array(dk["r0_static"]) * 1000.0, ":", lw=1.8, color="#ef4444", label="Static 1RC $R_0$")
    axes[1].set_ylim(46.0, 118.0)
    ax1b = axes[1].twinx()
    dt_core = np.array(dk["t_core"]) - np.array(dk["t_surf"])
    ax1b.plot(hrs, dt_core, "-.", lw=1.3, color="#16a34a", alpha=0.80, label="$T_{core}-T_{surf}$ (°C)")
    ax1b.set_ylim(3.5, 8.2)
    ax1b.set_ylabel("$T_{core} - T_{surf}$ (°C)", color="#15803d")
    axes[1].set_xlabel("Time (h)")
    axes[1].set_ylabel("Ohmic Resistance $R_0$ (m$\\Omega$)")
    axes[1].set_title(f"(b) Dual-EKF $R_0$ Tracking (SOC MAE: {dk['soc_mae_dekf']:.4f})")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="lower right", bbox_to_anchor=(0.99, 0.06), ncol=2, fontsize=7.3, frameon=True)

    # Panel C: 潜伏析锂应力积累与静置期剥离延迟暴露
    lp = diag["latent_plating"]
    hl = lp["hours"]
    axes[2].axvspan(2.0, hl[-1], color="#f1f5f9", alpha=0.9, label="Rest Window (P=0)")
    axes[2].plot(hl, np.array(lp["dmg_inst_cum_pct"]) * 1000.0, "--", lw=1.8, color="#64748b", label="Instant Damage (×1e-3 %)")
    axes[2].plot(hl, np.array(lp["dmg_lat_cum_pct"]) * 1000.0, "-", lw=2.2, color="#dc2626", label="Realized Latent-Coupled Fade")
    axes[2].plot(hl, np.array(lp["latent_pool_pct"]) * 1000.0, ":", lw=2.0, color="#f59e0b", label="Latent Plating Pool")
    axes[2].set_xlabel("Time (h) [0-2h Charge -> 2-5h Rest]")
    axes[2].set_ylabel("Degradation / Stress (×1e-3 SOH %)")
    axes[2].set_title("(c) Latent Plating & Stripping Delay")
    axes[2].legend(loc="upper left", fontsize=7.5, frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    """入口：B5 动态孪生全量消融 + 30 天长周期验证。"""
    if "--plot-only" in sys.argv:
        report = json.loads((OUT_DIR / "report.json").read_text(encoding="utf-8"))
        _plot_figure(report)
        print(f"Replotted {FIG_PATH}", flush=True)
        return
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    sessions = load_soh_sessions()

    regimes = [
        "A0_Static_Base",
        "A1_DynECM_Thermal_NL",
        "A2_Plus_LatentPlating",
        "A3_Delay_Obs1_Act1_NoDEKF",
        "A4_Full_B5_With_DualEKF",
        "A5_Aged_Cold_PINN_Stress",
        "A6_Real_PJM_UrbanEV_FullB5",
    ]
    controllers = [
        ("Rule", lambda day: RuleBasedPolicy(), False),
        ("Rolling-MILP", lambda day: RollingMILPPolicy(day, horizon=8), False),
        ("ReserveMax-NoShield", lambda day: ReserveMaxMILPPolicy(day, horizon=8), False),
        ("CausalAGC+DynShield", lambda day: CausalAGCReserveMaxMILPPolicy(day, horizon=8), True),
    ]

    ablation_summary = {}
    for reg in regimes:
        ablation_summary[reg] = {}
        for cname, pol_fn, use_shield in controllers:
            rews, shs, agings, vios, r0_trues, r0_hats, imbals, lats = [], [], [], [], [], [], [], []
            for s in SEEDS:
                env = _make_env(reg, s, ctrl_shield=use_shield, sessions=sessions)
                run_episode(env, pol_fn(env.day))
                led = env.ledger
                rews.append(float(led["reward"]))
                shs.append(float(led["shortfall_kwh"]))
                agings.append(float(led["aging_cost"]))
                vios.append(float(led["violation_penalty"]))
                r0_t = [h["mean_r0_true"] for h in env.history if np.isfinite(h["mean_r0_true"])]
                r0_h = [h["mean_r0_hat"] for h in env.history if np.isfinite(h["mean_r0_hat"])]
                lt = [h["mean_latent_dmg_pct"] for h in env.history if np.isfinite(h["mean_latent_dmg_pct"])]
                im = [abs(h["delay_imbalance_kw"]) for h in env.history]
                if r0_t:
                    r0_trues.append(float(np.mean(r0_t)))
                if r0_h:
                    r0_hats.append(float(np.mean(r0_h)))
                if lt:
                    lats.append(float(np.max(lt)))
                imbals.append(float(np.mean(im)))
            ablation_summary[reg][cname] = {
                "reward_mean": round(float(np.mean(rews)), 2),
                "reward_std": round(float(np.std(rews)), 2),
                "shortfall_mean_kwh": round(float(np.mean(shs)), 4),
                "aging_mean_yuan": round(float(np.mean(agings)), 2),
                "violation_mean": round(float(np.mean(vios)), 4),
                "mean_r0_true_mohm": round(float(np.mean(r0_trues)) * 1000.0, 2) if r0_trues else 50.0,
                "mean_r0_hat_mohm": round(float(np.mean(r0_hats)) * 1000.0, 2) if r0_hats else 50.0,
                "max_latent_pool_pct": round(float(np.mean(lats)), 6) if lats else 0.0,
                "mean_delay_imbalance_kw": round(float(np.mean(imbals)), 3),
            }
            row = ablation_summary[reg][cname]
            print(
                f"[{reg:26s}] {cname:21s} -> R={row['reward_mean']:7.2f}±{row['reward_std']:5.2f} | "
                f"sh={row['shortfall_mean_kwh']:.4f} | R0(true/hat)={row['mean_r0_true_mohm']:.1f}/{row['mean_r0_hat_mohm']:.1f}mΩ | "
                f"imb={row['mean_delay_imbalance_kw']:.2f}kW",
                flush=True,
            )

    diag = run_cell_diagnostics()
    multiday = run_multiday_b5(n_days=30, seed=0)
    report = {
        "benchmark": "(B5) Comprehensive Dynamic Electro-Thermal-Degradation-Delay Battery Digital Twin",
        "seeds": SEEDS,
        "regimes": ablation_summary,
        "multiday_30d_b5": multiday,
        "cell_diagnostics": diag,
        "runtime_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot_figure(report)
    print(f"Saved {OUT_DIR / 'report.json'} and {FIG_PATH} in {report['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()
