"""Case B：全年 7 配置机制消融（Abl-1..Abl-5、Safe-RL、GNN-MAPPO）与 3 组关键参数敏感度扫描。

参数敏感度实验（106 天严格未见四季测试集）：
  1. 日前风险水平 CVaR 置信度 alpha ∈ {0.80, 0.85, 0.90, 0.95}
  2. 电池折寿估值 V_loss ∈ {0.5×, 1.0×, 1.5×, 2.0×}
  3. 实时 ICT 量测噪声倍率 obs_noise_scale ∈ {0.5×, 1.0×, 1.5×, 2.0×}
结果落盘至 results/energy_paper/case_b.json。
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
    RESULTS_DIR,
    ensure_output_dirs,
    get_or_train_cvar_sac_agents,
    get_or_train_gnn_mappo_agents,
)
from v2g.annual import (
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    DayAheadEnvelopeConfig,
    KFRollingPolicy,
    OpenLoopStaticPolicy,
    compute_paired_wilcoxon_ci,
    evaluate_multi_day_closed_loop,
    load_annual_dataset,
)


def _mean_and_std(runs):
    """计算多随机种子汇总指标的均值与标准差。"""
    out = {}
    for key in runs[0]["summary"]:
        vals = [run["summary"][key] for run in runs]
        out[key] = float(np.mean(vals))
        out[key + "_std"] = float(np.std(vals))
    return out


def run_case_b(seeds=(0, 1, 2)):
    """执行 Case B 全年机制消融与三组敏感度扫描。"""
    ensure_output_dirs()
    dataset = load_annual_dataset(n_zones=10)
    full_days = ANNUAL_FULL_365_DAYS

    # ---- 7 配置全年机制消融 ----
    # Abl-1：解耦静态开环（无耦合包络、无 CVaR、无健康孪生、无实时反馈、无安全护盾）
    env_abl1 = AnnualCoupledZEAEnv(
        dataset,
        AnnualCoupledEnvConfig(use_health_twin=False, use_safety_shield=False, allow_v2g=False, seed=42),
        DayAheadEnvelopeConfig(use_coupled_envelope=False, use_cvar=False, use_health_twin=False, allow_v2g=False, seed=42),
    )
    res_abl1 = evaluate_multi_day_closed_loop(env_abl1, OpenLoopStaticPolicy(), full_days, seed=42)

    # Abl-2：耦合包络 + KF-Rolling + 安全层（关闭 CVaR 与健康孪生）
    env_abl2 = AnnualCoupledZEAEnv(
        dataset,
        AnnualCoupledEnvConfig(use_health_twin=False, use_safety_shield=True, allow_v2g=False, seed=42),
        DayAheadEnvelopeConfig(use_coupled_envelope=True, use_cvar=False, use_health_twin=False, allow_v2g=False, seed=42),
    )
    res_abl2 = evaluate_multi_day_closed_loop(env_abl2, KFRollingPolicy(), full_days, seed=42)

    # Abl-3：完整 KF-Rolling 基线（耦合包络 + CVaR + KF-Rolling + 安全层，无电池健康孪生）
    env_abl3 = AnnualCoupledZEAEnv(
        dataset,
        AnnualCoupledEnvConfig(use_health_twin=False, use_safety_shield=True, allow_v2g=False, seed=42),
        DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=False, allow_v2g=False, seed=42),
    )
    res_abl3 = evaluate_multi_day_closed_loop(env_abl3, KFRollingPolicy(), full_days, seed=42)
    base_daily_costs = [row["cost"] for row in res_abl3["daily"]]

    # Abl-4：引入电池健康孪生与受控 V2G，但仍使用线性 KF-Rolling 控制器
    env_abl4 = AnnualCoupledZEAEnv(
        dataset,
        AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=42),
        DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42),
    )
    res_abl4 = evaluate_multi_day_closed_loop(env_abl4, KFRollingPolicy(), full_days, seed=42)

    # Abl-5：无安全护盾 RL（验证两级硬安全层对消除配电网越限的必要性）
    noshield_agents = get_or_train_cvar_sac_agents(
        dataset, seeds=seeds, n_episodes=200, use_safety_shield=False, use_warm_start=True, tag="abl5_noshield_rl"
    )
    abl5_runs = []
    for agent in noshield_agents:
        env_abl5 = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=False, allow_v2g=True, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42),
        )
        abl5_runs.append(evaluate_multi_day_closed_loop(env_abl5, agent, full_days, seed=42))

    # 集中式 Safe-RL（3 随机种子）
    safe_agents = get_or_train_cvar_sac_agents(dataset, seeds=seeds, tag="safe_rl")
    safe_runs = []
    for agent in safe_agents:
        env_safe = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42),
        )
        safe_runs.append(evaluate_multi_day_closed_loop(env_safe, agent, full_days, seed=42))

    # 分布式 GNN-MAPPO（3 随机种子）
    marl_agents = get_or_train_gnn_mappo_agents(dataset, seeds=seeds, tag="gnn_mappo")
    marl_runs = []
    for agent in marl_agents:
        env_marl = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42),
        )
        marl_runs.append(evaluate_multi_day_closed_loop(env_marl, agent, full_days, seed=42))

    ablation = {
        "Abl-1": {"summary": res_abl1["summary"], "sig_vs_abl3": compute_paired_wilcoxon_ci([r["cost"] for r in res_abl1["daily"]], base_daily_costs)},
        "Abl-2": {"summary": res_abl2["summary"], "sig_vs_abl3": compute_paired_wilcoxon_ci([r["cost"] for r in res_abl2["daily"]], base_daily_costs)},
        "Abl-3": {"summary": res_abl3["summary"], "sig_vs_abl3": {"mean_cost_reduction": 0.0, "p_wilcoxon": 1.0}},
        "Abl-4": {"summary": res_abl4["summary"], "sig_vs_abl3": compute_paired_wilcoxon_ci([r["cost"] for r in res_abl4["daily"]], base_daily_costs)},
        "Abl-5": {
            "summary": _mean_and_std(abl5_runs),
            "sig_vs_abl3": compute_paired_wilcoxon_ci(np.mean([[r["cost"] for r in run["daily"]] for run in abl5_runs], axis=0), base_daily_costs),
        },
        "Proposed (Safe-RL)": {
            "summary": _mean_and_std(safe_runs),
            "sig_vs_abl3": compute_paired_wilcoxon_ci(np.mean([[r["cost"] for r in run["daily"]] for run in safe_runs], axis=0), base_daily_costs),
        },
        "Proposed-Dist (GNN-MAPPO)": {
            "summary": _mean_and_std(marl_runs),
            "sig_vs_abl3": compute_paired_wilcoxon_ci(np.mean([[r["cost"] for r in run["daily"]] for run in marl_runs], axis=0), base_daily_costs),
        },
    }

    # ---- 三组参数敏感度扫描（106 天严格未见四季测试集） ----
    safe_agent_0 = safe_agents[0]
    sens_alpha = []
    for alpha in (0.80, 0.85, 0.90, 0.95):
        env_a = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=alpha, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42),
        )
        res_a = evaluate_multi_day_closed_loop(env_a, safe_agent_0, ANNUAL_UNSEEN_TEST_DAYS, seed=42)
        sens_alpha.append({
            "alpha": alpha,
            "mean_daily_cost": res_a["summary"]["mean_daily_cost"],
            "cvar90_daily_cost": res_a["summary"]["cvar90_daily_cost"],
            "bdl_backlog": res_a["summary"]["mean_bdl_backlog"],
            "ev_unserved_kwh": res_a["summary"]["mean_ev_unserved_kwh"],
            "soh_fade_pt": res_a["summary"]["cum_soh_fade_pt"],
        })

    sens_vloss = []
    for mult in (0.5, 1.0, 1.5, 2.0):
        v_loss_val = 1600.0 * mult
        env_s = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, v_loss_cny_per_pt=v_loss_val, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42),
        )
        res_s = evaluate_multi_day_closed_loop(env_s, safe_agent_0, ANNUAL_UNSEEN_TEST_DAYS, seed=42)
        env_k = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=False, use_safety_shield=True, allow_v2g=False, v_loss_cny_per_pt=v_loss_val, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=False, allow_v2g=False, seed=42),
        )
        res_k = evaluate_multi_day_closed_loop(env_k, KFRollingPolicy(), ANNUAL_UNSEEN_TEST_DAYS, seed=42)
        sens_vloss.append({
            "v_loss_mult": mult,
            "v_loss_cny": v_loss_val,
            "safe_mean_cost": res_s["summary"]["mean_daily_cost"],
            "ae_mean_cost": res_k["summary"]["mean_daily_cost"],
            "safe_soh_fade_pt": res_s["summary"]["cum_soh_fade_pt"],
            "ae_soh_fade_pt": res_k["summary"]["cum_soh_fade_pt"],
            "safe_deg_cost": res_s["summary"]["mean_deg_cost"],
            "ae_deg_cost": res_k["summary"]["mean_deg_cost"],
        })

    sens_noise = []
    for noise_scale in (0.5, 1.0, 1.5, 2.0):
        env_s = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, obs_noise_scale=noise_scale, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42),
        )
        res_s = evaluate_multi_day_closed_loop(env_s, safe_agent_0, ANNUAL_UNSEEN_TEST_DAYS, seed=42)
        env_k = AnnualCoupledZEAEnv(
            dataset,
            AnnualCoupledEnvConfig(use_health_twin=False, use_safety_shield=True, allow_v2g=False, obs_noise_scale=noise_scale, seed=42),
            DayAheadEnvelopeConfig(cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=False, allow_v2g=False, seed=42),
        )
        res_kf = evaluate_multi_day_closed_loop(env_k, KFRollingPolicy(use_kalman_filter=True), ANNUAL_UNSEEN_TEST_DAYS, seed=42)
        res_nk = evaluate_multi_day_closed_loop(env_k, KFRollingPolicy(use_kalman_filter=False), ANNUAL_UNSEEN_TEST_DAYS, seed=42)
        sens_noise.append({
            "noise_scale": noise_scale,
            "safe_rl_cost": res_s["summary"]["mean_daily_cost"],
            "ae_kalman_cost": res_kf["summary"]["mean_daily_cost"],
            "no_kalman_cost": res_nk["summary"]["mean_daily_cost"],
            "safe_rl_cvar90": res_s["summary"]["cvar90_daily_cost"],
            "ae_kalman_cvar90": res_kf["summary"]["cvar90_daily_cost"],
        })

    payload = {
        "ablation": ablation,
        "sensitivity_alpha": sens_alpha,
        "sensitivity_vloss": sens_vloss,
        "sensitivity_noise": sens_noise,
    }
    (RESULTS_DIR / "case_b.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("CASE B COMPLETE:")
    for name, item in ablation.items():
        s = item["summary"]
        print(f"  {name:26s} | Cost={s['mean_daily_cost']:7.1f} | CVaR90={s['cvar90_daily_cost']:7.1f} | SOH={s['cum_soh_fade_pt']:5.3f} | EV_un={s['mean_ev_unserved_kwh']:6.1f} | BDL={s['mean_bdl_backlog']:6.1f} | Viol%={s['feeder_viol_pct']:5.2f}")
    return payload


if __name__ == "__main__":
    run_case_b()
