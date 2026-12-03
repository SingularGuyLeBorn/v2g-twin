"""Case C：多轨道外部主流基准综合对比实验（KF-Rolling / SSD / ARO / G-MPC / Vanilla-SAC vs Safe-RL & GNN-MAPPO）。

透明汇报三条评估轨道：
  - 轨道 1：全年 365 天连续闭环（含跨年 SOH 退化累积）
  - 轨道 2：106 天严格未见四季泛化测试集
  - 轨道 3：实测 181 天 UrbanEV 后 37 天测试段（第 144..180 天）
结果落盘至 results/energy_paper/case_c.json。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _energy_common import (
    ANNUAL_FULL_365_DAYS,
    ANNUAL_UNSEEN_TEST_DAYS,
    NATIVE_TEST_DAYS,
    RESULTS_DIR,
    SEASONAL_REP_DAYS,
    ensure_output_dirs,
    get_or_train_cvar_sac_agents,
    get_or_train_gnn_mappo_agents,
)
from v2g.annual import (
    AdaptiveRobustPolicy,
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    DayAheadEnvelopeConfig,
    GridAwareMPCPolicy,
    KFRollingPolicy,
    StochasticDispatchPolicy,
    evaluate_multi_day_closed_loop,
    load_annual_dataset,
)


def _aggregate_seed_summaries(runs):
    """汇总多随机种子实验结果的均值与标准差。"""
    out = {}
    for key in runs[0]["summary"]:
        vals = [run["summary"][key] for run in runs]
        out[key] = float(np.mean(vals))
        out[key + "_std"] = float(np.std(vals))
    return out


def run_case_c(seeds=(0, 1, 2)):
    """执行 Case C 三轨道外部主流基准对比与收敛曲线记录。"""
    ensure_output_dirs()
    dataset = load_annual_dataset(n_zones=10)
    stress_day = SEASONAL_REP_DAYS["Summer"]

    safe_agents = get_or_train_cvar_sac_agents(dataset, seeds=seeds, tag="safe_rl")
    marl_agents = get_or_train_gnn_mappo_agents(dataset, seeds=seeds, tag="gnn_mappo")
    vanilla_agents = get_or_train_cvar_sac_agents(
        dataset, seeds=seeds, n_episodes=200, use_safety_shield=False, use_warm_start=False, tag="vanilla_sac"
    )

    def _build_env(use_health: bool = True, use_shield: bool = True, allow_v2g: bool = True):
        return AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=use_health, use_safety_shield=use_shield, allow_v2g=allow_v2g, seed=42),
            DayAheadEnvelopeConfig(
                cvar_alpha=0.90,
                use_coupled_envelope=use_shield,
                use_cvar=use_shield,
                use_health_twin=use_health,
                allow_v2g=allow_v2g,
                seed=42,
            ),
        )

    def _evaluate_track(days, record_stress_day: bool = False):
        trace_days = [stress_day] if record_stress_day else None
        track_summary = {}
        stress_traces = {}

        # 外部非 RL 主流基准（保留 JSON 键名向后兼容绘图脚本）
        external_specs = [
            ("AE-Kalman", KFRollingPolicy(), False, True, False),
            ("SSD", StochasticDispatchPolicy(), False, True, False),
            ("ARO", AdaptiveRobustPolicy(), False, True, False),
            ("G-MPC", GridAwareMPCPolicy(horizon_slots=3), True, True, True),
        ]
        for label, policy, h_flag, sh_flag, v2g_flag in external_specs:
            res = evaluate_multi_day_closed_loop(
                _build_env(h_flag, sh_flag, v2g_flag), policy, days, seed=42, record_traces_for_days=trace_days
            )
            track_summary[label] = res["summary"]
            if record_stress_day and stress_day in res["traces"]:
                stress_traces[label] = res["traces"][stress_day]

        # 无约束 Vanilla-SAC（无日前安全包络、无硬安全护盾）
        vanilla_runs = [
            evaluate_multi_day_closed_loop(
                _build_env(True, False, True), agent, days, seed=42, record_traces_for_days=(trace_days if i == 0 else None)
            )
            for i, agent in enumerate(vanilla_agents)
        ]
        track_summary["Vanilla-SAC"] = _aggregate_seed_summaries(vanilla_runs)
        if record_stress_day and stress_day in vanilla_runs[0]["traces"]:
            stress_traces["Vanilla-SAC"] = vanilla_runs[0]["traces"][stress_day]

        # 集中式 Safe-RL（CVaR-SAC）
        safe_runs = [
            evaluate_multi_day_closed_loop(
                _build_env(True, True, True), agent, days, seed=42, record_traces_for_days=(trace_days if i == 0 else None)
            )
            for i, agent in enumerate(safe_agents)
        ]
        track_summary["Safe-RL"] = _aggregate_seed_summaries(safe_runs)
        if record_stress_day and stress_day in safe_runs[0]["traces"]:
            stress_traces["Safe-RL"] = safe_runs[0]["traces"][stress_day]

        # 分布式拓扑感知 GNN-MAPPO
        marl_runs = [
            evaluate_multi_day_closed_loop(
                _build_env(True, True, True), agent, days, seed=42, record_traces_for_days=(trace_days if i == 0 else None)
            )
            for i, agent in enumerate(marl_agents)
        ]
        track_summary["GNN-MAPPO"] = _aggregate_seed_summaries(marl_runs)
        if record_stress_day and stress_day in marl_runs[0]["traces"]:
            stress_traces["GNN-MAPPO"] = marl_runs[0]["traces"][stress_day]

        return track_summary, stress_traces

    full_365d, stress_traces = _evaluate_track(ANNUAL_FULL_365_DAYS, record_stress_day=True)
    unseen_106d, _ = _evaluate_track(ANNUAL_UNSEEN_TEST_DAYS, record_stress_day=False)
    native_37d, _ = _evaluate_track(NATIVE_TEST_DAYS, record_stress_day=False)

    # 按维度汇总最强外部基准对比表
    external_names = ["AE-Kalman", "SSD", "ARO", "G-MPC", "Vanilla-SAC"]
    metric_dims = [
        ("Annual Operating Cost (CNY/d)", "mean_daily_cost"),
        ("Tail-Cost Exposure CVaR_0.90 (CNY/d)", "cvar90_daily_cost"),
        ("Annual SOH Fade (SOH pt)", "cum_soh_fade_pt"),
        ("EV Unserved Charging (kWh/d)", "mean_ev_unserved_kwh"),
        ("FDL Miss Rate (x10^-3)", "mean_fdl_miss_rate"),
        ("Mean BDL Backlog (unit)", "mean_bdl_backlog"),
    ]
    dim_table = []
    for label, metric_key in metric_dims:
        best_ext_name = min(external_names, key=lambda name: full_365d[name][metric_key])
        best_ext_val = full_365d[best_ext_name][metric_key]
        safe_val = full_365d["Safe-RL"][metric_key]
        marl_val = full_365d["GNN-MAPPO"][metric_key]
        rel_gain_pct = 100.0 * (best_ext_val - safe_val) / max(abs(best_ext_val), 1e-9)
        dim_table.append({
            "dimension": label,
            "key": metric_key,
            "best_external": best_ext_name,
            "best_external_val": float(best_ext_val),
            "safe_rl_val": float(safe_val),
            "gnn_mappo_val": float(marl_val),
            "rel_gain_pct": float(rel_gain_pct),
        })

    train_curves = {
        "Safe-RL": [agent.train_history for agent in safe_agents],
        "GNN-MAPPO": [agent.train_history for agent in marl_agents],
        "Vanilla-SAC": [agent.train_history for agent in vanilla_agents],
    }

    payload = {
        "stress_day": stress_day,
        "full_365d": full_365d,
        "unseen_106d": unseen_106d,
        "native_ae_37d": native_37d,
        "dimension_table": dim_table,
        "stress_traces": stress_traces,
        "train_curves": train_curves,
    }
    (RESULTS_DIR / "case_c.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("CASE C COMPLETE (Full 365d):")
    for method, stats in full_365d.items():
        print(f"  {method:12s} | Cost={stats['mean_daily_cost']:7.1f} | CVaR90={stats['cvar90_daily_cost']:7.1f} | SOH={stats['cum_soh_fade_pt']:5.3f} | EV_un={stats['mean_ev_unserved_kwh']:6.1f} | BDL={stats['mean_bdl_backlog']:6.1f} | Viol%={stats['feeder_viol_pct']:5.2f} | ms={stats['online_ms_per_slot_mean']:.3f}")
    return payload


if __name__ == "__main__":
    run_case_c()
