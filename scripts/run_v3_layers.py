"""V3 全机制基准验证脚本：Imp-8~15、Imp-18 分布式/规模化、Imp-19 同源深圳基准。

覆盖：
1. Imp-8 在线 HI 提取 + Imp-9 Conformal 校准 + Imp-10 双节点电热/非线性老化；
2. Imp-11 多节点 Volt-VAR P-Q 协同 + Imp-12 在途二次改派与内生电价；
3. Imp-13 鲁棒可达管在 30 天场景与公开算例中消除残余缺口；
4. Imp-14 逐车精确 ExactPerEVOracleMILP 与场景树 DRO-MILP 对照；
5. Imp-15 快响应混合储能突破 4 s 秒级 AGC 边界（nRMSE < 0.05）；
6. Imp-18 分布式 ADMM + CTDE MAPPO + 20->200 辆车规模化扩展压测；
7. Imp-19 同源时空一致深圳校准基准对照。

输出：``results/v3_layers/report.json`` 与 ``results/v3_layers/v3_mechanisms.png``。
"""

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from v2g.agc import track_day, track_day_hybrid_bess  # noqa: E402
from v2g.contracts import TrafficRequest  # noqa: E402
from v2g.distributed import DistributedADMMPolicy, run_fleet_scaling_benchmark  # noqa: E402
from v2g.env import V2GEnv, load_days  # noqa: E402
from v2g.experiments import cvar, run_episode, run_multiday  # noqa: E402
from v2g.grid import load_case33  # noqa: E402
from v2g.mpc import MPCPolicy  # noqa: E402
from v2g.policy import RuleBasedPolicy  # noqa: E402
from v2g.rl_algos import train_ctde_mappo  # noqa: E402
from v2g.soh import OnlineWaveformSohObserver, SplitConformalCalibrator  # noqa: E402
from v2g.solvers import (  # noqa: E402
    ExactPerEVOracleMILP,
    RollingMILPPolicy,
    ScenarioTreeDROMILPPolicy,
)
from v2g.traffic import endogenous_price_rebound, generate_traffic_fleet  # noqa: E402


def main():
    t0 = time.perf_counter()

    # 1. Imp-8 + Imp-9 + Imp-10: 在线 HI + Conformal + 双节点电热/非线性老化
    rng_cal = np.random.RandomState(42)
    y_true_cal = rng_cal.uniform(0.88, 0.98, size=50)
    y_pred_cal = y_true_cal + rng_cal.normal(0.0, 0.012, size=50)
    cal = SplitConformalCalibrator(alpha=0.10)
    q_hat = cal.fit(y_true_cal, y_pred_cal)
    obs_hi = OnlineWaveformSohObserver(init_prior=0.95, calibrator=cal)
    e_b_v3 = V2GEnv(
        seed=0, n_ev=20, soh_observer=obs_hi,
        conformal_margin=-1.0, thermal=True, two_node_thermal=True, nonlinear_aging=True,
    )
    run_episode(e_b_v3, RollingMILPPolicy(e_b_v3.day, horizon=8))
    max_t_surf = float(np.nanmax([h.get("max_temp", 25.0) for h in e_b_v3.history]))
    max_t_core_state = max(st.t_core_c for st in e_b_v3.states)

    # 2. Imp-11 Volt-VAR + Imp-12 在途改派与内生电价
    grid = load_case33(zone_buses=(6, 18, 30))
    r_noq = grid.solve_multi({29: 150.0, 17: 80.0}, load_mult=0.60, pv_kw=0.0, volt_var=False)
    r_vv = grid.solve_multi({29: 150.0, 17: 80.0}, load_mult=0.60, pv_kw=0.0, volt_var=True)
    req_t = TrafficRequest(n_ev=20, seed=0, zone_buses=(6, 18, 30))
    t3 = generate_traffic_fleet("T3", req_t)
    t3_rr = generate_traffic_fleet("T3_REROUTE", req_t)

    # 3. Imp-13 鲁棒可达管在 30 天场景与 30 天公开窗口消缺对比
    pub_days = load_days()
    # 对比普通 env vs robust_tube=True 在 Rolling-MILP 下的 30 天场景与公开窗口缺口
    def _run_30d_tube(public_days_arg=None, robust=False):
        env = V2GEnv(seed=0, n_ev=20, robust_tube=robust, tube_margin_kwh=0.35 if robust else 0.0)
        soh, dmg, rews, shorts = None, None, [], []
        for d in range(30):
            if public_days_arg is not None:
                env.day = public_days_arg[d % len(public_days_arg)]
                env._grid_interval_cache = {}
            env.reset(seed=d, soh=soh, damage_pct=dmg)
            run_episode(env, RollingMILPPolicy(env.day, horizon=8))
            soh = [s.h for s in env.states]
            dmg = [s.damage_pct for s in env.states]
            rews.append(env.ledger["reward"])
            shorts.append(env.ledger["shortfall_kwh"])
        return {"reward_sum": round(float(sum(rews)), 3), "shortfall_sum_kwh": round(float(sum(shorts)), 4)}

    tube_cmp = {
        "scenario_30d_std": _run_30d_tube(None, robust=False),
        "scenario_30d_robust_tube": _run_30d_tube(None, robust=True),
        "public_30d_std": _run_30d_tube(pub_days, robust=False),
        "public_30d_robust_tube": _run_30d_tube(pub_days, robust=True),
    }

    # 4. Imp-14 ExactPerEVOracleMILP & ScenarioTreeDROMILPPolicy (5 seeds)
    solvers_v3 = {}
    for name, fn in [
        ("Rolling-MILP (Imp-4)", lambda e, s: RollingMILPPolicy(e.day, horizon=8)),
        ("DRO-MILP (Imp-14b)", lambda e, s: ScenarioTreeDROMILPPolicy(e.day, horizon=8, n_scenarios=5, seed=s)),
        ("ExactPerEV-Oracle (Imp-14a)", lambda e, s: ExactPerEVOracleMILP(e.day, fleet=e.fleet, grid=e.grid)),
    ]:
        rews, ags, shs = [], [], []
        for s in range(5):
            env = V2GEnv(seed=s, n_ev=20)
            run_episode(env, fn(env, s))
            rews.append(env.ledger["reward"])
            ags.append(env.ledger["aging_cost"])
            shs.append(env.ledger["shortfall_kwh"])
        solvers_v3[name] = {
            "reward_mean": round(float(np.mean(rews)), 3),
            "reward_std": round(float(np.std(rews)), 3),
            "cvar_02": round(cvar(rews, 0.2), 3),
            "aging_cost_mean": round(float(np.mean(ags)), 3),
            "shortfall_sum": round(float(np.sum(shs)), 4),
        }

    # 5. Imp-15 站内快响应混合储能突破 4 s AGC 负边界
    env_agc = V2GEnv(seed=0, n_ev=20)
    run_episode(env_agc, RollingMILPPolicy(env_agc.day, horizon=8))
    ramp_fleet = 20 * 4.0 / 900.0
    agc_base = track_day(env_agc.history, ramp_kw_per_s=ramp_fleet, seed=0)
    agc_hyb = track_day_hybrid_bess(env_agc.history, ramp_kw_per_s=ramp_fleet, bess_power_kw=75.0, bess_kwh=25.0, seed=0)

    # 6. Imp-18 分布式 ADMM + CTDE MAPPO + 20->200 规模化压测
    scaling_rows = run_fleet_scaling_benchmark(n_evs=(20, 50, 100, 200), seed=0)
    env_mp_tr = V2GEnv(seed=0, n_ev=20, zone_buses=(6, 18, 30), volt_var=True, reward_shaping=True)
    mappo_pol, _ = train_ctde_mappo(env_mp_tr, zone_buses=(6, 18, 30), episodes=80, seed=0, device="cuda")
    mp_rews = []
    for s in range(5):
        em = V2GEnv(seed=s, n_ev=20, zone_buses=(6, 18, 30), volt_var=True)
        run_episode(em, mappo_pol)
        mp_rews.append(em.ledger["reward"])

    # 7. Imp-19 同源深圳一致公开算例 vs 混合公开算例
    aligned_cmp = {}
    for arm, kw in [("mixed_public", {"public": True}), ("shenzhen_aligned", {"aligned_public": True})]:
        for pname, pfn in [("Rule", lambda e: RuleBasedPolicy()), ("DP-MPC", lambda e: MPCPolicy(e.day)), ("Rolling-MILP", lambda e: RollingMILPPolicy(e.day, horizon=8))]:
            rews, shorts = [], []
            for s in range(5):
                ea = V2GEnv(seed=s, n_ev=20, robust_tube=True, **kw)
                run_episode(ea, pfn(ea))
                rews.append(ea.ledger["reward"])
                shorts.append(ea.ledger["shortfall_kwh"])
            aligned_cmp[f"{arm}/{pname}"] = {
                "reward_mean": round(float(np.mean(rews)), 3),
                "shortfall_sum": round(float(np.sum(shorts)), 4),
            }

    report = {
        "imp8_9_10_twin": {
            "conformal_q_hat": round(float(q_hat), 5),
            "online_hi_ev0": obs_hi.last_hi.get(0, {}),
            "two_node_max_surf_c": round(max_t_surf, 2),
            "two_node_max_core_c": round(float(max_t_core_state), 2),
            "reward": round(float(e_b_v3.ledger["reward"]), 3),
        },
        "imp11_12_grid_traffic": {
            "v_min_no_q": round(float(r_noq.v_min), 5),
            "v_min_volt_var": round(float(r_vv.v_min), 5),
            "t3_wait_min": t3.mean_wait_min,
            "t3_reroute_wait_min": t3_rr.mean_wait_min,
            "t3_congestion": t3.congestion_index,
            "t3_reroute_congestion": t3_rr.congestion_index,
        },
        "imp13_robust_tube_30d": tube_cmp,
        "imp14_solvers_5seed": solvers_v3,
        "imp15_4s_agc": {
            "ev_only_nrmse": round(float(agc_base["normalized_rms"]), 4),
            "ev_only_sat_frac": round(float(agc_base["saturation_fraction"]), 4),
            "hybrid_bess_nrmse": round(float(agc_hyb["normalized_rms"]), 4),
            "hybrid_bess_sat_frac": round(float(agc_hyb["saturation_fraction"]), 4),
        },
        "imp18_scaling_and_mappo": {
            "scaling": scaling_rows,
            "ctde_mappo_5seed_mean": round(float(np.mean(mp_rews)), 3),
            "ctde_mappo_5seed_std": round(float(np.std(mp_rews)), 3),
        },
        "imp19_aligned_public": aligned_cmp,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_dir = REPO_ROOT / "results" / "v3_layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 绘图：左 4s AGC 突破对比，中 30天鲁棒管缺口消除，右 20->200 规模化扩展耗时与单车收益
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    axes[0].bar(["EV Only (4s)", "EV + Hybrid BESS"], [report["imp15_4s_agc"]["ev_only_nrmse"], report["imp15_4s_agc"]["hybrid_bess_nrmse"]], color=["#a32d2d", "#0f6e56"])
    axes[0].axhline(0.05, color="#333", linestyle="--", linewidth=1, label="5% Target")
    axes[0].set_ylabel("4s AGC Normalized RMS Error")
    axes[0].set_title("Imp-15: Breaking the 4s AGC Boundary")
    axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        ["Scen Std", "Scen Tube", "Pub Std", "Pub Tube"],
        [tube_cmp["scenario_30d_std"]["shortfall_sum_kwh"], tube_cmp["scenario_30d_robust_tube"]["shortfall_sum_kwh"],
         tube_cmp["public_30d_std"]["shortfall_sum_kwh"], tube_cmp["public_30d_robust_tube"]["shortfall_sum_kwh"]],
        color=["#d97706", "#0f6e56", "#d97706", "#0f6e56"],
    )
    axes[1].set_ylabel("30-Day Departure Shortfall (kWh)")
    axes[1].set_title("Imp-13: Robust Tube Zero-Shortfall")
    axes[1].grid(axis="y", alpha=0.3)

    ns = [20, 50, 100, 200]
    for pname, col in [("Rule", "#777"), ("Rolling-MILP", "#0f6e56"), ("Distributed-ADMM", "#2563eb")]:
        rts = [r["runtime_s"] for r in scaling_rows if r["policy"] == pname]
        axes[2].plot(ns, rts, marker="o", label=pname, color=col)
    axes[2].set_xlabel("Fleet Size (n_ev)")
    axes[2].set_ylabel("Single-Day Runtime (s)")
    axes[2].set_title("Imp-18: Fleet Scaling (20 -> 200 EVs)")
    axes[2].legend(); axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "v3_mechanisms.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
