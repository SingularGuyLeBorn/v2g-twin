"""P3 全家族优化与强化学习调度基准实验脚本（全年 106 天未见测试轨 + 单站 15 min 栈 + Case/Z 缩放）。

运行输出保存至 results/v2/p3_dispatch/*.json 与 p3_summary.md。
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from v2g_v2.core.paths import RESULTS_DIR
from v2g_v2.problem.battery import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    EVBatteryUnitSpec,
    make_default_ev_fleet,
)
from v2g_v2.problem.dispatch import (
    AnnualCoupledDispatchEnv,
    ConstraintSpec,
    ProblemSpec,
    SingleStationDispatchEnv,
    build_reinforced_ieee33_spec,
    build_scaled_zea_configs,
    load_annual_dataset,
    make_annual_case_spec,
)
from v2g_v2.problem.flexibility import FlexSpec
from v2g_v2.runtime import (
    build_benchmark_rows,
    evaluate_annual_closed_loop,
    evaluate_single_station_closed_loop,
)
from v2g_v2.solvers.dispatch import (
    AdaptiveRobustPolicy,
    AnnualOracleMILPPolicy,
    AnnualRollingMILPPolicy,
    CausalAGCReserveMaxMILPPolicy,
    DistributedADMMPolicy,
    ExactDistFlowMILPPolicy,
    ExactTrajectoryCeilingSolver,
    GridAwareMPCPolicy,
    KFRollingPolicy,
    NetworkCoupledMPCPolicy,
    OpenLoopStaticPolicy,
    OracleMILPPolicy,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
    ScenarioTreeStochMILPPolicy,
    SingleStationMPCPolicy,
    SingleStationRulePolicy,
    SingleStationStochasticPlanner,
    StandardMILPPolicy,
    StochasticDispatchPolicy,
    train_annual_cvar_sac,
    train_annual_gnn_mappo,
    train_annual_opd_student,
    train_annual_ppo,
    train_annual_td3,
    train_network_ea,
    train_station_cvar_sac,
    train_station_discrete_quantile_rl,
    train_station_ea,
    train_station_opd_student,
    train_station_ppo_variant,
    train_station_td3_or_ddpg,
)
from v2g_v2.solvers.estimation import (
    AggregateFleetBatteryObserver,
    EKFVoltageObserver,
    ZEAKalmanBeliefFilter,
)
from v2g_v2.solvers.flexibility import (
    AggregateFleetFlexSolver,
    TwoStageZEASafetyShield,
    aggregate_ev_boxes,
    compute_ev_flex_box,
    project_action_joint_reserve,
    synthesize_day_ahead_envelope,
)
from v2g_v2.solvers.network import LinDistFlowSolver, solve_ac_multi


OUT_DIR = RESULTS_DIR / "v2" / "p3_dispatch"


def _build_annual_env(
    case: str = "B",
    n_zones: int = 10,
    seed: int = 0,
    audit_ac_power_flow: bool = False,
    ac_voltage_margin_pu: float = 0.0,
) -> AnnualCoupledDispatchEnv:
    ds = load_annual_dataset(n_zones=n_zones)
    zeas = build_scaled_zea_configs(n_zones)
    feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas])
    solver = LinDistFlowSolver(feeder)
    spec = make_annual_case_spec(
        case=case,
        n_zones=n_zones,
        seed=seed,
        audit_ac_power_flow=audit_ac_power_flow,
    )
    return AnnualCoupledDispatchEnv(
        dataset=ds,
        spec=spec,
        feeder=feeder,
        feeder_solver=solver,
        battery_observer=AggregateFleetBatteryObserver(n_zones=n_zones),
        flex_solver=AggregateFleetFlexSolver(zeas=zeas),
        envelope_fn=synthesize_day_ahead_envelope,
        belief_filter=ZEAKalmanBeliefFilter(n_zones=n_zones),
        shield=TwoStageZEASafetyShield(
            zeas=zeas,
            feeder=feeder,
            ac_voltage_margin_pu=ac_voltage_margin_pu,
        ),
        ac_auditor=solve_ac_multi if audit_ac_power_flow else None,
        zeas=zeas,
    )


def _build_station_env(
    feeder,
    solver,
    seed: int = 0,
    use_4s_micro_replay: bool = False,
    ev_ramp_kw_per_s: float = 1e6,
    agc_deadband: float = 0.0,
    bess_power_kw: float = 0.0,
    bess_kwh: float = 0.0,
) -> SingleStationDispatchEnv:
    spec = ProblemSpec(timebase="15min", fidelity="per_ev", horizon_days=1, n_zones=1, seed=seed)
    e_spec, a_spec, f_spec = BatteryElectricalSpec(), BatteryAgingSpec(), FlexSpec()

    def _flex_fn(units: List[EVBatteryUnitSpec], est, step_idx: int, dt_hours: float):
        boxes = [
            compute_ev_flex_box(u, float(est.soc_est[i]), float(est.soh_est[i]), 0.0, step_idx, e_spec, a_spec, f_spec, dt_hours=dt_hours)
            for i, u in enumerate(units)
        ]
        agg = aggregate_ev_boxes(boxes)
        c_deg = float(np.mean([b.c_deg for b in agg.boxes])) if agg.boxes else 0.25
        return agg.lo_kw, agg.hi_kw, c_deg

    units = make_default_ev_fleet()
    return SingleStationDispatchEnv(
        spec=spec, feeder=feeder, feeder_solver=solver,
        battery_observer=EKFVoltageObserver(units),
        flex_fn=_flex_fn, reserve_projector=project_action_joint_reserve, units=units,
        use_4s_micro_replay=use_4s_micro_replay,
        ev_ramp_kw_per_s=ev_ramp_kw_per_s,
        agc_deadband=agc_deadband,
        bess_power_kw=bess_power_kw,
        bess_kwh=bess_kwh,
    )


def run_p3_e1_annual_benchmark() -> Dict[str, Any]:
    """P3-E1：严格未见 106 天 (Days 259..364) Case B 全家族对照实验。"""
    env = _build_annual_env(case="B", n_zones=10, seed=0)
    train_days = list(range(0, 250))
    val_days = list(range(250, 259))
    test_days = list(range(259, 365))

    print("[P3-E1] 1/4 评测规则 / MPC / 分布式 / 滚动 MILP 基线 (106d)...")
    fixed_pols = [
        ("OpenLoop", OpenLoopStaticPolicy(10), "physical"),
        ("KF-Rolling", KFRollingPolicy(env.zeas), "physical"),
        ("SSD", StochasticDispatchPolicy(env.zeas), "physical"),
        ("ARO", AdaptiveRobustPolicy(env.zeas), "physical"),
        ("Distributed-ADMM", DistributedADMMPolicy(zeas=env.zeas), "physical"),
        ("G-MPC", GridAwareMPCPolicy(env.zeas, env.spec, horizon_slots=3), "physical"),
        ("Net-MPC", NetworkCoupledMPCPolicy(env.zeas, env.feeder, env.spec, horizon_slots=2), "physical"),
        ("Rolling-MILP", AnnualRollingMILPPolicy(env.zeas, env.feeder, env.spec, horizon_slots=2), "physical"),
        ("Oracle-MILP (Bound)", AnnualOracleMILPPolicy(env.zeas, env.feeder, env.spec, horizon_slots=12), "physical"),
    ]
    results: Dict[str, Dict[str, Any]] = {}
    for label, pol, mode in fixed_pols:
        res = evaluate_annual_closed_loop(env, pol, test_days, reset_annual=True, seed=0, action_mode=mode, split_label="unseen_106d")
        res["policy"] = label
        results[label] = res
        priv_tag = " [Oracle]" if res["uses_privileged_info"] else ""
        print(f"  {label:20s} cost={res['summary']['mean_daily_cost']:9.1f} CVaR90={res['summary']['cvar90_daily_cost']:9.1f} viol={res['summary']['feeder_viol_pct']:.2f}% pi={res['summary']['policy_ms_mean']:.3f}ms{priv_tag}")

    print("[P3-E1] 2/4 训练 Network-EA (CMA-ES) 与 多种子安全 RL (TD3 / PPO / CVaR-SAC / GNN-MAPPO)...")
    ea_pol, ea_meta = train_network_ea(env, train_days, method="cmaes", pop_size=8, n_iters=6, n_eval_days=4, seed=0)
    res_ea = evaluate_annual_closed_loop(env, ea_pol, test_days, reset_annual=True, seed=0, action_mode="physical", split_label="unseen_106d")
    res_ea["policy"] = "Network-EA"
    results["Network-EA"] = res_ea
    print(f"  Network-EA           cost={res_ea['summary']['mean_daily_cost']:9.1f} pi={res_ea['summary']['policy_ms_mean']:.3f}ms")

    td3_pol = train_annual_td3(env, train_days, n_episodes=48, batch_size=128, val_days=val_days, seed=0, prefer_cuda=True)
    res_td3 = evaluate_annual_closed_loop(env, td3_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
    res_td3["policy"] = "Centralized-TD3"
    results["Centralized-TD3"] = res_td3

    rl_seeds = (0, 1, 2)
    multi_seed_stats: Dict[str, Dict[str, Any]] = {}

    ppo_runs: List[Dict[str, Any]] = []
    ppo_pol = None
    for s in rl_seeds:
        pol_s = train_annual_ppo(env, train_days, n_updates=12, episodes_per_update=4, val_days=val_days, seed=s, prefer_cuda=True)
        res_s = evaluate_annual_closed_loop(env, pol_s, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
        ppo_runs.append({"seed": s, "mean_daily_cost": res_s["summary"]["mean_daily_cost"], "cvar90": res_s["summary"]["cvar90_daily_cost"]})
        if s == 0:
            ppo_pol = pol_s
            res_s["policy"] = "Centralized-PPO"
            results["Centralized-PPO"] = res_s
    multi_seed_stats["Centralized-PPO"] = {
        "seeds": list(rl_seeds),
        "runs": ppo_runs,
        "cost_mean": float(np.mean([r["mean_daily_cost"] for r in ppo_runs])),
        "cost_std": float(np.std([r["mean_daily_cost"] for r in ppo_runs])),
        "cvar90_mean": float(np.mean([r["cvar90"] for r in ppo_runs])),
        "cvar90_std": float(np.std([r["cvar90"] for r in ppo_runs])),
    }

    sac_runs: List[Dict[str, Any]] = []
    sac_pol = None
    for s in rl_seeds:
        pol_s = train_annual_cvar_sac(env, train_days, n_episodes=48, batch_size=128, use_warm_start=True, val_days=val_days, seed=s, prefer_cuda=True)
        res_s = evaluate_annual_closed_loop(env, pol_s, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
        sac_runs.append({"seed": s, "mean_daily_cost": res_s["summary"]["mean_daily_cost"], "cvar90": res_s["summary"]["cvar90_daily_cost"]})
        if s == 0:
            sac_pol = pol_s
            res_s["policy"] = "CVaR-SAC"
            results["CVaR-SAC"] = res_s
    multi_seed_stats["CVaR-SAC"] = {
        "seeds": list(rl_seeds),
        "runs": sac_runs,
        "cost_mean": float(np.mean([r["mean_daily_cost"] for r in sac_runs])),
        "cost_std": float(np.std([r["mean_daily_cost"] for r in sac_runs])),
        "cvar90_mean": float(np.mean([r["cvar90"] for r in sac_runs])),
        "cvar90_std": float(np.std([r["cvar90"] for r in sac_runs])),
    }

    gnn_runs: List[Dict[str, Any]] = []
    gnn_pol = None
    for s in rl_seeds:
        pol_s = train_annual_gnn_mappo(env, train_days, n_updates=14, episodes_per_update=4, seed=s, prefer_cuda=True)
        res_s = evaluate_annual_closed_loop(env, pol_s, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
        gnn_runs.append({"seed": s, "mean_daily_cost": res_s["summary"]["mean_daily_cost"], "cvar90": res_s["summary"]["cvar90_daily_cost"]})
        if s == 0:
            gnn_pol = pol_s
            res_s["policy"] = "GNN-MAPPO"
            results["GNN-MAPPO"] = res_s
    multi_seed_stats["GNN-MAPPO"] = {
        "seeds": list(rl_seeds),
        "runs": gnn_runs,
        "cost_mean": float(np.mean([r["mean_daily_cost"] for r in gnn_runs])),
        "cost_std": float(np.std([r["mean_daily_cost"] for r in gnn_runs])),
        "cvar90_mean": float(np.mean([r["cvar90"] for r in gnn_runs])),
        "cvar90_std": float(np.std([r["cvar90"] for r in gnn_runs])),
    }

    assert sac_pol is not None and gnn_pol is not None and ppo_pol is not None

    print("[P3-E1] 3/4 以 Oracle-MILP 为特权教师训练纯 NumPy OPD-Distill 学生...")
    opd_teacher = AnnualOracleMILPPolicy(env.zeas, env.feeder, env.spec, horizon_slots=6)
    opd_pol, opd_meta = train_annual_opd_student(
        env, opd_teacher, train_days, val_days, n_episodes=30, opd_mode="opd", teacher_action_mode="physical", seed=0
    )
    res_opd = evaluate_annual_closed_loop(env, opd_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
    res_opd["policy"] = "OPD-Distill"
    results["OPD-Distill"] = res_opd
    print(f"  OPD-Distill          cost={res_opd['summary']['mean_daily_cost']:9.1f} pi={res_opd['summary']['policy_ms_mean']:.3f}ms")

    for k in ("Centralized-TD3", "Centralized-PPO", "CVaR-SAC", "GNN-MAPPO"):
        s = results[k]["summary"]
        print(f"  {k:20s} cost={s['mean_daily_cost']:9.1f} CVaR90={s['cvar90_daily_cost']:9.1f} viol={s['feeder_viol_pct']:.2f}% bdl={s['mean_bdl_backlog']:.1f} pi={s['policy_ms_mean']:.3f}ms")

    # 保存主方法 checkpoint
    ckpt_dir = OUT_DIR / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sac_pol.save(str(ckpt_dir / "cvar_sac_case_b.pt"))
    gnn_pol.save(str(ckpt_dir / "gnn_mappo_case_b.pt"))

    print("[P3-E1] 4/4 生成块自助 Wilcoxon 配对检验表...")
    rows = build_benchmark_rows(results, baseline_key="KF-Rolling")
    out = {
        "rows": rows,
        "multi_seed_stats": multi_seed_stats,
        "train_curves": {
            "CVaR-SAC": sac_pol.train_history,
            "GNN-MAPPO": gnn_pol.train_history,
            "Network-EA": ea_meta["history"],
            "OPD-Distill": opd_meta,
        },
        "gnn_agent": gnn_pol,
        "sac_agent": sac_pol,
    }
    json_safe = {k: v for k, v in out.items() if k not in ("gnn_agent", "sac_agent")}
    (OUT_DIR / "p3_e1_annual_106d.json").write_text(json.dumps(json_safe, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_p3_e2_zero_shot_and_cases(gnn_pol, sac_pol) -> Dict[str, Any]:
    """P3-E2：GNN-MAPPO 零样本跨区域规模 Z ∈ {4, 10, 15, 20} + Case A/B/C 分表评估。"""
    test_days_short = list(range(259, 289))  # 30 天快速跨尺度与 Case 评估
    z_scaling = []
    for z in (4, 10, 15, 20):
        env_z = _build_annual_env(case="D", n_zones=z, seed=0)
        kf_z = evaluate_annual_closed_loop(env_z, KFRollingPolicy(env_z.zeas), test_days_short, reset_annual=True, seed=0)
        gnn_pol.update_graph_adj(env_z.zea_graph_adj)
        gnn_z = evaluate_annual_closed_loop(env_z, gnn_pol, test_days_short, reset_annual=True, seed=0, action_mode="rl_norm")
        z_scaling.append({
            "n_zones": z,
            "kf_mean_cost": kf_z["summary"]["mean_daily_cost"],
            "gnn_mean_cost": gnn_z["summary"]["mean_daily_cost"],
            "kf_cvar90": kf_z["summary"]["cvar90_daily_cost"],
            "gnn_cvar90": gnn_z["summary"]["cvar90_daily_cost"],
            "gnn_viol_pct": gnn_z["summary"]["feeder_viol_pct"],
            "gnn_policy_ms": gnn_z["summary"]["policy_ms_mean"],
        })
        print(f"  [Zero-Shot Z={z:2d}] KF={kf_z['summary']['mean_daily_cost']:.1f}, GNN-MAPPO={gnn_z['summary']['mean_daily_cost']:.1f}, viol={gnn_z['summary']['feeder_viol_pct']:.2f}%")

    # 恢复 Z=10 图邻接矩阵测试 Case A / B / C（严格各自成组不跨 spec 混比）
    case_results = {}
    for case in ("A", "B", "C"):
        env_c = _build_annual_env(case=case, n_zones=10, seed=0)
        gnn_pol.update_graph_adj(env_c.zea_graph_adj)
        r_kf = evaluate_annual_closed_loop(env_c, KFRollingPolicy(env_c.zeas), test_days_short, reset_annual=True, seed=0)
        r_sac = evaluate_annual_closed_loop(env_c, sac_pol, test_days_short, reset_annual=True, seed=0, action_mode="rl_norm")
        r_gnn = evaluate_annual_closed_loop(env_c, gnn_pol, test_days_short, reset_annual=True, seed=0, action_mode="rl_norm")
        case_results[f"Case-{case}"] = {
            "capabilities": sorted(env_c.spec.capabilities),
            "obs_noise_scale": env_c.spec.obs_noise_scale,
            "packet_drop_rate": env_c.spec.packet_drop_rate,
            "KF-Rolling": r_kf["summary"],
            "CVaR-SAC": r_sac["summary"],
            "GNN-MAPPO": r_gnn["summary"],
        }

    out = {"z_scaling": z_scaling, "cases": case_results}
    (OUT_DIR / "p3_e2_scaling_and_cases.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_p3_e3_single_station() -> Dict[str, Any]:
    """P3-E3：单站 15 min 栈全家族对照（Rule / MPC / Stochastic / MILP / ExactDistFlow / ADMM / EA / RL / OPD / Oracle）。"""
    zeas = build_scaled_zea_configs(10)
    feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas])
    solver = LinDistFlowSolver(feeder)
    env = _build_station_env(feeder, solver, seed=0)

    eval_seeds = [100, 101, 102]
    train_seeds = [0, 1, 2, 3]
    rows: List[Dict[str, Any]] = []

    def _eval_seeds(label: str, pol: Any, privileged: bool = False) -> None:
        recs = [evaluate_single_station_closed_loop(env, pol, seed=s) for s in eval_seeds]
        rows.append({
            "policy": label,
            "style": getattr(pol, "style", "embedded"),
            "uses_privileged_info": privileged,
            "mean_reward": float(np.mean([r["total_reward"] for r in recs])),
            "mean_deg_cost": float(np.mean([r["deg_cost"] for r in recs])),
            "mean_perf_score": float(np.mean([r["mean_perf_score"] for r in recs])),
            "v_min": float(np.min([r["v_min"] for r in recs])),
            "policy_ms_mean": float(np.mean([r["policy_ms_mean"] for r in recs])),
        })
        print(f"  [15min {label:22s}] rew={rows[-1]['mean_reward']:8.2f} deg={rows[-1]['mean_deg_cost']:6.2f} perf={rows[-1]['mean_perf_score']:.3f} pi={rows[-1]['policy_ms_mean']:.3f}ms")

    _eval_seeds("Rule", SingleStationRulePolicy())
    _eval_seeds("DP-MPC", SingleStationMPCPolicy(horizon=8))
    _eval_seeds("Stochastic-DP", SingleStationStochasticPlanner(horizon=6))
    _eval_seeds("Standard-MILP", StandardMILPPolicy(horizon=8))
    _eval_seeds("Rolling-MILP", RollingMILPPolicy(horizon=10))
    _eval_seeds("ReserveMax-MILP", ReserveMaxMILPPolicy(horizon=10))
    _eval_seeds("CausalAGC-MILP", CausalAGCReserveMaxMILPPolicy(horizon=10))
    _eval_seeds("ScenarioTree-MILP", ScenarioTreeStochMILPPolicy(horizon=8))
    _eval_seeds("ExactDistFlow-MILP", ExactDistFlowMILPPolicy(feeder, horizon=8))
    _eval_seeds("Distributed-ADMM", DistributedADMMPolicy())

    ea_p, _ = train_station_ea(env, method="cma_es", train_seeds=train_seeds, pop_size=8, n_iters=6, seed=0)
    _eval_seeds("CMA-ES", ea_p)

    sac_p, _ = train_station_cvar_sac(env, train_seeds=train_seeds, val_seeds=(100,), n_episodes=24, warm_start=True, seed=0)
    _eval_seeds("CVaR-SAC", sac_p)

    td3_p = train_station_td3_or_ddpg(env, mode="td3", train_seeds=train_seeds, n_episodes=16, seed=0)
    _eval_seeds("TD3", td3_p)

    ppo_p = train_station_ppo_variant(env, mode="ppo", train_seeds=train_seeds, n_updates=12, seed=0)
    _eval_seeds("PPO", ppo_p)

    dqn_p = train_station_discrete_quantile_rl(env, mode="qrdqn", train_seeds=train_seeds, n_episodes=14, seed=0)
    _eval_seeds("QR-DQN", dqn_p)

    opd_p, _ = train_station_opd_student(env, SingleStationRulePolicy(), train_seeds=train_seeds, val_seeds=(100,), n_episodes=14, seed=0)
    _eval_seeds("OPD-Edge", opd_p)

    # 离线理想特权 Oracle 上界（明确标注 uses_privileged_info=True）
    oracle_recs = []
    for s in eval_seeds:
        env.reset(seed=s)
        agc_priv = env.privileged_context()["agc_signal"]
        oracle_recs.append(evaluate_single_station_closed_loop(env, OracleMILPPolicy(agc_priv, horizon=10), seed=s))
    rows.append({
        "policy": "Oracle-MILP (Bound)",
        "style": "embedded",
        "uses_privileged_info": True,
        "mean_reward": float(np.mean([r["total_reward"] for r in oracle_recs])),
        "mean_deg_cost": float(np.mean([r["deg_cost"] for r in oracle_recs])),
        "mean_perf_score": float(np.mean([r["mean_perf_score"] for r in oracle_recs])),
        "v_min": float(np.min([r["v_min"] for r in oracle_recs])),
        "policy_ms_mean": float(np.mean([r["policy_ms_mean"] for r in oracle_recs])),
    })

    # 基于真实物理轨迹搜索的全局上界（ExactTrajectoryCeilingSolver，以 CMA-ES 轨迹为初值）
    ceil_rews = []
    for s in eval_seeds:
        c_res = ExactTrajectoryCeilingSolver(seed=s, step_stride=4, n_grid=5).solve(env, ea_p)
        ceil_rews.append(float(c_res["reward"]))
    rows.append({
        "policy": "Exact-Ceiling (Bound)",
        "style": "embedded",
        "uses_privileged_info": True,
        "mean_reward": float(np.mean(ceil_rews)),
        "mean_deg_cost": float("nan"),
        "mean_perf_score": float("nan"),
        "v_min": float(rows[0]["v_min"]),
        "policy_ms_mean": 0.0,
    })
    print(f"  [15min Exact-Ceiling (Bound)] rew={rows[-1]['mean_reward']:8.2f}")

    out = {"rows": rows, "eval_seeds": eval_seeds, "train_seeds": train_seeds}
    (OUT_DIR / "p3_e3_single_station.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_p3_e4_protection_and_ac(sac_pol: Any) -> Dict[str, Any]:
    """P3-E4：4s AGC 微重放电池保护消融（爬坡限幅 + 死区 + 混储 BESS）及精确 AC 电压裕度审计。"""
    zeas = build_scaled_zea_configs(10)
    feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas])
    solver = LinDistFlowSolver(feeder)
    eval_seeds = [100, 101, 102]
    pol_rule = SingleStationRulePolicy()

    agc_modes = [
        ("Direct-4s", 1e6, 0.0, 0.0, 0.0),
        ("Ramp+Deadband-4s", 1.5, 0.08, 0.0, 0.0),
        ("Hybrid-BESS+Ramp+Deadband-4s", 1.5, 0.08, 35.0, 10.0),
    ]
    agc_rows = []
    for label, ramp, db, b_kw, b_kwh in agc_modes:
        env_m = _build_station_env(
            feeder, solver, seed=0,
            use_4s_micro_replay=True,
            ev_ramp_kw_per_s=ramp,
            agc_deadband=db,
            bess_power_kw=b_kw,
            bess_kwh=b_kwh,
        )
        rews, perfs, revs, thr = [], [], [], []
        for s in eval_seeds:
            obs = env_m.reset(seed=s)
            done = False
            ep_r = 0.0
            ep_rev = 0
            ep_thr = 0.0
            ep_p = []
            while not done:
                obs, r, done, _, inf = env_m.step(pol_rule.act(obs))
                ep_r += float(r)
                ep_rev += int(inf["micro_reversals"])
                ep_thr += float(inf["ev_4s_throughput_kwh"])
                ep_p.append(float(inf["perf_score"]))
            rews.append(ep_r); revs.append(ep_rev); thr.append(ep_thr); perfs.append(float(np.mean(ep_p)))
        agc_rows.append({
            "mode": label,
            "mean_reward": float(np.mean(rews)),
            "mean_perf_score": float(np.mean(perfs)),
            "mean_micro_reversals": float(np.mean(revs)),
            "mean_ev_4s_throughput_kwh": float(np.mean(thr)),
        })
        print(f"  [4s Prot {label:28s}] rev={agc_rows[-1]['mean_micro_reversals']:6.1f} thr={agc_rows[-1]['mean_ev_4s_throughput_kwh']:6.2f}kWh perf={agc_rows[-1]['mean_perf_score']:.3f}")

    test_days = list(range(259, 365))
    ac_rows = []
    for margin in (0.0, 0.002):
        env_ac = _build_annual_env(case="B", n_zones=10, seed=0, audit_ac_power_flow=True, ac_voltage_margin_pu=margin)
        r_sac_ac = evaluate_annual_closed_loop(env_ac, sac_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d_ac")
        ac_rows.append({
            "policy": "CVaR-SAC",
            "ac_voltage_margin_pu": margin,
            "mean_daily_cost": r_sac_ac["summary"]["mean_daily_cost"],
            "feeder_viol_pct": r_sac_ac["summary"]["feeder_viol_pct"],
            "ac_viol_pct": r_sac_ac["summary"]["ac_viol_pct"],
            "ac_max_voltage_diff": r_sac_ac["summary"]["ac_max_voltage_diff"],
        })
        print(f"  [AC Audit margin={margin:.3f}] cost={ac_rows[-1]['mean_daily_cost']:.1f} LDF_viol={ac_rows[-1]['feeder_viol_pct']:.2f}% AC_viol={ac_rows[-1]['ac_viol_pct']:.2f}%")

    out = {"agc_4s_protection": agc_rows, "ac_margin_audit_106d": ac_rows}
    (OUT_DIR / "p3_e4_protection_and_ac.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e1 = run_p3_e1_annual_benchmark()
    e2 = run_p3_e2_zero_shot_and_cases(e1["gnn_agent"], e1["sac_agent"])
    e3 = run_p3_e3_single_station()
    e4 = run_p3_e4_protection_and_ac(e1["sac_agent"])

    # 写入精炼人类可读 Markdown 摘要
    lines = ["# P3 调度算法家族完整基准摘要\n", "## 1. 全年 10-ZEA 未见 106 天 (Case B)\n"]
    oracle_row = next((r for r in e1["rows"] if r["uses_privileged_info"]), None)
    for r in sorted(e1["rows"], key=lambda x: x["mean_daily_cost"]):
        ci = r.get("paired_vs_baseline", {})
        ci_txt = f" | vs KF 降本 {ci.get('mean_cost_reduction', 0.0):+.1f} (p={ci.get('p_wilcoxon', 1.0):.2e})" if ci else ""
        priv_tag = " [Oracle上界]" if r["uses_privileged_info"] else ""
        lines.append(f"- **{r['policy']}** [{r['style']}]{priv_tag}: 日均={r['mean_daily_cost']:.1f}, CVaR90={r['cvar90_daily_cost']:.1f}, 越限={r['feeder_viol_pct']:.2f}%, 推理={r['policy_ms_mean']:.3f} ms{ci_txt}")
    if oracle_row is not None:
        best_non = min((r for r in e1["rows"] if not r["uses_privileged_info"]), key=lambda x: x["mean_daily_cost"])
        gap_pct = 100.0 * (best_non["mean_daily_cost"] - oracle_row["mean_daily_cost"]) / max(oracle_row["mean_daily_cost"], 1.0)
        lines.append(f"\n> **最优可部署方法 ({best_non['policy']}) 相对全知 Oracle-MILP 上界 Optimality Gap**: `{gap_pct:+.2f}%`\n")

    lines.append("\n## 2. 多种子置信统计 (Seeds 0, 1, 2)\n")
    for k, ms in e1["multi_seed_stats"].items():
        lines.append(f"- **{k}**: 日均={ms['cost_mean']:.1f} ± {ms['cost_std']:.1f}, CVaR90={ms['cvar90_mean']:.1f} ± {ms['cvar90_std']:.1f}")

    lines.append("\n## 3. GNN-MAPPO 零样本跨区域规模 Z 泛化 (30 天)\n")
    for z in e2["z_scaling"]:
        lines.append(f"- Z={z['n_zones']}: KF={z['kf_mean_cost']:.1f} vs GNN-MAPPO={z['gnn_mean_cost']:.1f}, viol={z['gnn_viol_pct']:.2f}%, 推理={z['gnn_policy_ms']:.3f} ms")
    lines.append("\n## 4. 单站 15 min 栈对照 (Test Seeds 100-102)\n")
    for r in sorted(e3["rows"], key=lambda x: -x["mean_reward"]):
        priv_tag = " [Oracle上界]" if r["uses_privileged_info"] else ""
        lines.append(f"- **{r['policy']}**{priv_tag}: Reward={r['mean_reward']:.2f}, Deg={r['mean_deg_cost']:.2f}, Perf={r['mean_perf_score']:.3f}, 推理={r['policy_ms_mean']:.3f} ms")
    lines.append("\n## 5. 4s AGC 电池保护与 AC 裕度审计\n")
    for ar in e4["agc_4s_protection"]:
        lines.append(f"- **{ar['mode']}**: 4s 反转={ar['mean_micro_reversals']:.1f}, EV 4s 吞吐={ar['mean_ev_4s_throughput_kwh']:.2f} kWh, Perf={ar['mean_perf_score']:.3f}")
    for ac in e4["ac_margin_audit_106d"]:
        lines.append(f"- **AC 审计 (margin={ac['ac_voltage_margin_pu']:.3f} p.u.)**: 日均={ac['mean_daily_cost']:.1f}, AC 越限={ac['ac_viol_pct']:.2f}%, 最大偏差={ac['ac_max_voltage_diff']:.5f} p.u.")
    (OUT_DIR / "p3_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[P3 实验完成] 全部 JSON 与摘要已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
