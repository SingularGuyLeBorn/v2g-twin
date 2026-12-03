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
from v2g_v2.solvers.network import LinDistFlowSolver


OUT_DIR = RESULTS_DIR / "v2" / "p3_dispatch"


def _build_annual_env(case: str = "B", n_zones: int = 10, seed: int = 0) -> AnnualCoupledDispatchEnv:
    ds = load_annual_dataset(n_zones=n_zones)
    zeas = build_scaled_zea_configs(n_zones)
    feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas])
    solver = LinDistFlowSolver(feeder)
    spec = make_annual_case_spec(case=case, n_zones=n_zones, seed=seed)
    return AnnualCoupledDispatchEnv(
        dataset=ds,
        spec=spec,
        feeder=feeder,
        feeder_solver=solver,
        battery_observer=AggregateFleetBatteryObserver(n_zones=n_zones),
        flex_solver=AggregateFleetFlexSolver(zeas=zeas),
        envelope_fn=synthesize_day_ahead_envelope,
        belief_filter=ZEAKalmanBeliefFilter(n_zones=n_zones),
        shield=TwoStageZEASafetyShield(zeas=zeas, feeder=feeder),
        zeas=zeas,
    )


def _build_station_env(feeder, solver, seed: int = 0) -> SingleStationDispatchEnv:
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
    ]
    results: Dict[str, Dict[str, Any]] = {}
    for label, pol, mode in fixed_pols:
        res = evaluate_annual_closed_loop(env, pol, test_days, reset_annual=True, seed=0, action_mode=mode, split_label="unseen_106d")
        res["policy"] = label
        results[label] = res
        print(f"  {label:18s} cost={res['summary']['mean_daily_cost']:9.1f} CVaR90={res['summary']['cvar90_daily_cost']:9.1f} viol={res['summary']['feeder_viol_pct']:.2f}% pi={res['summary']['policy_ms_mean']:.3f}ms")

    print("[P3-E1] 2/4 训练 Network-EA (CMA-ES) 与 OPD-Distill (纯 NumPy 学生)...")
    ea_pol, ea_meta = train_network_ea(env, train_days, method="cmaes", pop_size=8, n_iters=6, n_eval_days=4, seed=0)
    res_ea = evaluate_annual_closed_loop(env, ea_pol, test_days, reset_annual=True, seed=0, action_mode="physical", split_label="unseen_106d")
    res_ea["policy"] = "Network-EA"
    results["Network-EA"] = res_ea
    print(f"  Network-EA         cost={res_ea['summary']['mean_daily_cost']:9.1f} pi={res_ea['summary']['policy_ms_mean']:.3f}ms")

    opd_teacher = AnnualRollingMILPPolicy(env.zeas, env.feeder, env.spec, horizon_slots=2)
    opd_pol, opd_meta = train_annual_opd_student(env, opd_teacher, train_days, val_days, n_episodes=18, opd_mode="opd", seed=0)
    res_opd = evaluate_annual_closed_loop(env, opd_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
    res_opd["policy"] = "OPD-Distill"
    results["OPD-Distill"] = res_opd
    print(f"  OPD-Distill        cost={res_opd['summary']['mean_daily_cost']:9.1f} pi={res_opd['summary']['policy_ms_mean']:.3f}ms")

    print("[P3-E1] 3/4 训练深度学习安全 RL (Centralized-TD3 / Centralized-PPO / CVaR-SAC / GNN-MAPPO)...")
    td3_pol = train_annual_td3(env, train_days, n_episodes=32, batch_size=128, val_days=val_days[:4], seed=0, prefer_cuda=True)
    res_td3 = evaluate_annual_closed_loop(env, td3_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
    res_td3["policy"] = "Centralized-TD3"
    results["Centralized-TD3"] = res_td3

    ppo_pol = train_annual_ppo(env, train_days, n_updates=12, episodes_per_update=4, val_days=val_days[:4], seed=0, prefer_cuda=True)
    res_ppo = evaluate_annual_closed_loop(env, ppo_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
    res_ppo["policy"] = "Centralized-PPO"
    results["Centralized-PPO"] = res_ppo

    sac_pol = train_annual_cvar_sac(env, train_days, n_episodes=48, batch_size=128, use_warm_start=True, val_days=val_days[:4], seed=0, prefer_cuda=True)
    res_sac = evaluate_annual_closed_loop(env, sac_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
    res_sac["policy"] = "CVaR-SAC"
    results["CVaR-SAC"] = res_sac

    gnn_pol = train_annual_gnn_mappo(env, train_days, n_updates=14, episodes_per_update=4, seed=0, prefer_cuda=True)
    res_gnn = evaluate_annual_closed_loop(env, gnn_pol, test_days, reset_annual=True, seed=0, action_mode="rl_norm", split_label="unseen_106d")
    res_gnn["policy"] = "GNN-MAPPO"
    results["GNN-MAPPO"] = res_gnn

    for k in ("Centralized-TD3", "Centralized-PPO", "CVaR-SAC", "GNN-MAPPO"):
        s = results[k]["summary"]
        print(f"  {k:18s} cost={s['mean_daily_cost']:9.1f} CVaR90={s['cvar90_daily_cost']:9.1f} viol={s['feeder_viol_pct']:.2f}% shield={s['shield_trig_pct']:.1f}% pi={s['policy_ms_mean']:.3f}ms")

    # 保存主方法 checkpoint
    ckpt_dir = OUT_DIR / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sac_pol.save(str(ckpt_dir / "cvar_sac_case_b.pt"))
    gnn_pol.save(str(ckpt_dir / "gnn_mappo_case_b.pt"))

    print("[P3-E1] 4/4 生成块自助 Wilcoxon 配对检验表...")
    rows = build_benchmark_rows(results, baseline_key="KF-Rolling")
    out = {
        "rows": rows,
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

    out = {"rows": rows, "eval_seeds": eval_seeds, "train_seeds": train_seeds}
    (OUT_DIR / "p3_e3_single_station.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e1 = run_p3_e1_annual_benchmark()
    e2 = run_p3_e2_zero_shot_and_cases(e1["gnn_agent"], e1["sac_agent"])
    e3 = run_p3_e3_single_station()

    # 写入精炼人类可读 Markdown 摘要
    lines = ["# P3 调度算法家族完整基准摘要\n", "## 1. 全年 10-ZEA 未见 106 天 (Case B)\n"]
    for r in sorted(e1["rows"], key=lambda x: x["mean_daily_cost"]):
        ci = r.get("paired_vs_baseline", {})
        ci_txt = f" | vs KF 降本 {ci.get('mean_cost_reduction', 0.0):+.1f} (p={ci.get('p_wilcoxon', 1.0):.2e})" if ci else ""
        lines.append(f"- **{r['policy']}** [{r['style']}]: 日均={r['mean_daily_cost']:.1f}, CVaR90={r['cvar90_daily_cost']:.1f}, 越限={r['feeder_viol_pct']:.2f}%, 推理={r['policy_ms_mean']:.3f} ms{ci_txt}")
    lines.append("\n## 2. GNN-MAPPO 零样本跨区域规模 Z 泛化 (30 天)\n")
    for z in e2["z_scaling"]:
        lines.append(f"- Z={z['n_zones']}: KF={z['kf_mean_cost']:.1f} vs GNN-MAPPO={z['gnn_mean_cost']:.1f}, viol={z['gnn_viol_pct']:.2f}%, 推理={z['gnn_policy_ms']:.3f} ms")
    lines.append("\n## 3. 单站 15 min 栈对照 (Test Seeds 100-102)\n")
    for r in sorted(e3["rows"], key=lambda x: -x["mean_reward"]):
        priv_tag = " [Oracle上界]" if r["uses_privileged_info"] else ""
        lines.append(f"- **{r['policy']}**{priv_tag}: Reward={r['mean_reward']:.2f}, Deg={r['mean_deg_cost']:.2f}, Perf={r['mean_perf_score']:.3f}, 推理={r['policy_ms_mean']:.3f} ms")
    (OUT_DIR / "p3_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[P3 实验完成] 全部 JSON 与摘要已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
