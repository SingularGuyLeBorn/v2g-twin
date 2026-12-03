"""Case A：全年（365 天）跨日连续演进与四季闭环性能综合评估。

对比评估：
  - KF-Rolling（线性卡尔曼滤波滚动控制基线，无电池健康孪生与受控 V2G）
  - 集中式 CVaR-SAC 安全强化学习（Safe-RL，3 随机种子均值±标准差 + 逐日/四季轨迹）
  - 分布式拓扑感知 GNN-MAPPO（3 随机种子均值±标准差）
结果落盘至 results/energy_paper/case_a.json。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _energy_common import (
    ANNUAL_FULL_365_DAYS,
    RESULTS_DIR,
    SEASONAL_REP_DAYS,
    ensure_output_dirs,
    get_or_train_cvar_sac_agents,
    get_or_train_gnn_mappo_agents,
)
from v2g.annual import (
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    DayAheadEnvelopeConfig,
    KFRollingPolicy,
    compute_paired_wilcoxon_ci,
    evaluate_multi_day_closed_loop,
    load_annual_dataset,
)


def _aggregate_multiseed_runs(seed_runs):
    """汇总多随机种子实验的均值与标准差（全年汇总与四季分组）。"""
    summary_keys = list(seed_runs[0]["summary"].keys())
    agg_summary = {}
    for key in summary_keys:
        vals = [run["summary"][key] for run in seed_runs]
        agg_summary[key] = float(np.mean(vals))
        agg_summary[key + "_std"] = float(np.std(vals))

    agg_seasons = {}
    for season_name in seed_runs[0]["seasons"]:
        agg_seasons[season_name] = {}
        for key in seed_runs[0]["seasons"][season_name]:
            vals = [run["seasons"][season_name][key] for run in seed_runs]
            agg_seasons[season_name][key] = float(np.mean(vals))
    return agg_summary, agg_seasons


def run_case_a(seeds=(0, 1, 2)):
    """执行 Case A 全年 365 天闭环评估与配对 Wilcoxon 显著性检验。"""
    ensure_output_dirs()
    dataset = load_annual_dataset(n_zones=10)
    rep_days = list(SEASONAL_REP_DAYS.values())

    # 1. KF-Rolling 线性卡尔曼滚动基线（相同 365 天环境，关闭健康孪生与受控 V2G）
    env_kf = AnnualCoupledZEAEnv(
        dataset,
        env_cfg=AnnualCoupledEnvConfig(use_health_twin=False, use_safety_shield=True, allow_v2g=False, seed=42),
        da_cfg=DayAheadEnvelopeConfig(
            cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=False, allow_v2g=False, seed=42
        ),
    )
    res_kf = evaluate_multi_day_closed_loop(
        env_kf, KFRollingPolicy(), ANNUAL_FULL_365_DAYS, seed=42, record_traces_for_days=rep_days
    )

    # 2. 集中式 CVaR-SAC（Safe-RL，3 随机种子）
    safe_agents = get_or_train_cvar_sac_agents(dataset, seeds=seeds, tag="safe_rl")
    safe_runs = []
    for idx, agent in enumerate(safe_agents):
        env_safe = AnnualCoupledZEAEnv(
            dataset,
            env_cfg=AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=42),
            da_cfg=DayAheadEnvelopeConfig(
                cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42
            ),
        )
        safe_runs.append(
            evaluate_multi_day_closed_loop(
                env_safe, agent, ANNUAL_FULL_365_DAYS, seed=42, record_traces_for_days=(rep_days if idx == 0 else None)
            )
        )

    # 3. 分布式拓扑感知 GNN-MAPPO（3 随机种子）
    marl_agents = get_or_train_gnn_mappo_agents(dataset, seeds=seeds, tag="gnn_mappo")
    marl_runs = []
    for agent in marl_agents:
        env_marl = AnnualCoupledZEAEnv(
            dataset,
            env_cfg=AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=42),
            da_cfg=DayAheadEnvelopeConfig(
                cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42
            ),
        )
        marl_runs.append(evaluate_multi_day_closed_loop(env_marl, agent, ANNUAL_FULL_365_DAYS, seed=42))

    safe_summary, safe_seasons = _aggregate_multiseed_runs(safe_runs)
    marl_summary, marl_seasons = _aggregate_multiseed_runs(marl_runs)

    # 全年 365 天逐日配对 Wilcoxon 显著性检验（对比 KF-Rolling）
    kf_daily_costs = [row["cost"] for row in res_kf["daily"]]
    safe_daily_mean = np.mean([[row["cost"] for row in run["daily"]] for run in safe_runs], axis=0)
    marl_daily_mean = np.mean([[row["cost"] for row in run["daily"]] for run in marl_runs], axis=0)
    sig_safe = compute_paired_wilcoxon_ci(safe_daily_mean, kf_daily_costs, seed=0)
    sig_marl = compute_paired_wilcoxon_ci(marl_daily_mean, kf_daily_costs, seed=1)

    # 按自然月汇总（2022 年 9 月至 2023 年 8 月，供论文 Fig. 3 绘图）
    month_lengths = [30, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31]
    month_labels = ["Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
    monthly_stats = []
    day_cursor = 0
    for m_label, m_len in zip(month_labels, month_lengths):
        sl = slice(day_cursor, day_cursor + m_len)
        kf_m = res_kf["daily"][sl]
        sf_m = safe_runs[0]["daily"][sl]
        ma_m = marl_runs[0]["daily"][sl]
        monthly_stats.append({
            "month": m_label,
            "temp_mean_c": float(np.mean([r["temp_mean"] for r in sf_m])),
            "ae_cost_kcny": float(np.sum([r["cost"] for r in kf_m]) / 1000.0),
            "safe_cost_kcny": float(np.sum([r["cost"] for r in sf_m]) / 1000.0),
            "marl_cost_kcny": float(np.sum([r["cost"] for r in ma_m]) / 1000.0),
            "ae_soh_cycle_pt": float(np.sum([r["soh_cycle_pt"] for r in kf_m])),
            "ae_soh_cal_pt": float(np.sum([r["soh_cal_pt"] for r in kf_m])),
            "safe_soh_cycle_pt": float(np.sum([r["soh_cycle_pt"] for r in sf_m])),
            "safe_soh_cal_pt": float(np.sum([r["soh_cal_pt"] for r in sf_m])),
            "ae_soh_end": float(kf_m[-1]["soh_end"]),
            "safe_soh_end": float(sf_m[-1]["soh_end"]),
            "marl_soh_end": float(ma_m[-1]["soh_end"]),
        })
        day_cursor += m_len

    # 保持 JSON 字段名向后兼容绘图脚本 render_energy_figures.py
    payload = {
        "rep_days": SEASONAL_REP_DAYS,
        "ae_kalman": {"summary": res_kf["summary"], "seasons": res_kf["seasons"]},
        "safe_rl": {"summary": safe_summary, "seasons": safe_seasons, "sig_vs_ae": sig_safe},
        "gnn_mappo": {"summary": marl_summary, "seasons": marl_seasons, "sig_vs_ae": sig_marl},
        "monthly": monthly_stats,
        "traces_ae": {str(k): v for k, v in res_kf["traces"].items()},
        "traces_safe_rl": {str(k): v for k, v in safe_runs[0]["traces"].items()},
    }
    out_path = RESULTS_DIR / "case_a.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("CASE A COMPLETE:")
    print("  KF-Rolling:", round(res_kf["summary"]["total_cost_kcny"], 2), "kCNY/yr | CVaR90:", round(res_kf["summary"]["cvar90_daily_cost"], 1), "| SOH fade:", round(res_kf["summary"]["cum_soh_fade_pt"], 3), "pt | Viol%:", round(res_kf["summary"]["feeder_viol_pct"], 3))
    print("  Safe-RL   :", round(safe_summary["total_cost_kcny"], 2), "kCNY/yr | CVaR90:", round(safe_summary["cvar90_daily_cost"], 1), "| SOH fade:", round(safe_summary["cum_soh_fade_pt"], 3), "pt | Viol%:", round(safe_summary["feeder_viol_pct"], 3), "| p=", f"{sig_safe['p_wilcoxon']:.2e}")
    print("  GNN-MAPPO :", round(marl_summary["total_cost_kcny"], 2), "kCNY/yr | CVaR90:", round(marl_summary["cvar90_daily_cost"], 1), "| SOH fade:", round(marl_summary["cum_soh_fade_pt"], 3), "pt | Viol%:", round(marl_summary["feeder_viol_pct"], 3), "| p=", f"{sig_marl['p_wilcoxon']:.2e}")
    return payload


if __name__ == "__main__":
    run_case_a()
