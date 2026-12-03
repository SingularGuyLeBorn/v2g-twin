"""Case D：计算可扩展性（Z=4..20）、云–边通信丢包鲁棒性与全年 8760 小时精确 AC 潮流审计。

测试内容：
  1. 零排放区规模扩展 Z ∈ {4, 6, 8, 10, 15, 20}：
       - 日前 CVaR+PSO 离线求解耗时（秒）
       - 在线每拍控制耗时（ms/slot）：KF-Rolling / G-MPC / Safe-RL / GNN-MAPPO（零样本迁移）
       - 前推回代精确 AC 潮流校验最大母线电压误差（p.u.）与 AC 越限率
  2. 云–边通信丢包率 ∈ {0%, 10%, 20%, 30%} 韧性对比（集中式 Safe-RL vs 去中心化 GNN-MAPPO vs KF-Rolling）
  3. Z=10 全年 365 天（8760 小时）逐时段精确 AC 潮流物理审计
结果落盘至 results/energy_paper/case_d.json。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _energy_common import (
    ANNUAL_UNSEEN_TEST_DAYS,
    RESULTS_DIR,
    SEASONAL_REP_DAYS,
    ensure_output_dirs,
    get_or_train_cvar_sac_agents,
    get_or_train_gnn_mappo_agents,
)
from v2g.annual import (
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    CVaRSACTrainConfig,
    DayAheadEnvelopeConfig,
    GridAwareMPCPolicy,
    KFRollingPolicy,
    evaluate_multi_day_closed_loop,
    load_annual_dataset,
    synthesize_day_ahead_envelope,
    train_centralized_cvar_sac,
)


def run_case_d():
    """执行 Case D 规模扩展、丢包鲁棒性与 8760 小时精确 AC 潮流审计实验。"""
    ensure_output_dirs()
    seasonal_eval_days = [
        SEASONAL_REP_DAYS["Spring"],
        SEASONAL_REP_DAYS["Summer"],
        SEASONAL_REP_DAYS["Autumn"],
        SEASONAL_REP_DAYS["Winter"],
    ]

    # 加载 10-ZEA 训练好的模型（其中 GNN-MAPPO 参数共享，可直接零样本迁移至任意 Z！）
    ds_10 = load_annual_dataset(n_zones=10)
    safe_agent_10 = get_or_train_cvar_sac_agents(ds_10, seeds=(0,), tag="safe_rl")[0]
    marl_agent_10 = get_or_train_gnn_mappo_agents(ds_10, seeds=(0,), tag="gnn_mappo")[0]

    scaling_rows = []
    for z_cnt in (4, 6, 8, 10, 15, 20):
        ds_z = load_annual_dataset(n_zones=z_cnt)
        env_ac = AnnualCoupledZEAEnv(
            ds_z,
            AnnualCoupledEnvConfig(
                use_health_twin=True, use_safety_shield=True, allow_v2g=True, audit_ac_power_flow=True, seed=42
            ),
            DayAheadEnvelopeConfig(
                cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42
            ),
        )
        # 实测日前 CVaR-PSO 离线合成耗时（N_p=24, K=30, B=20）
        da_pso = synthesize_day_ahead_envelope(
            ds_z,
            seasonal_eval_days[1],
            env_ac.feeder,
            env_ac.soh_observed,
            DayAheadEnvelopeConfig(use_pso_search=True, pso_swarm_size=24, pso_iterations=30, scenario_batch_size=20, seed=42),
        )

        # KF-Rolling 与 G-MPC 延迟与 AC 审计
        res_kf = evaluate_multi_day_closed_loop(env_ac, KFRollingPolicy(), seasonal_eval_days, seed=42)
        res_mpc = evaluate_multi_day_closed_loop(env_ac, GridAwareMPCPolicy(horizon_slots=3), seasonal_eval_days, seed=42)

        # 集中式 Safe-RL（Z=10 直接复用主检查点，其余 Z 规模匹配维度轻量训练以实测推理耗时）
        if z_cnt == 10:
            safe_agent_z = safe_agent_10
        else:
            env_tr = AnnualCoupledZEAEnv(
                ds_z,
                AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=100),
                DayAheadEnvelopeConfig(
                    cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=0
                ),
            )
            safe_agent_z = train_centralized_cvar_sac(
                env_tr,
                seasonal_eval_days + [10, 20, 100, 200, 300],
                cfg=CVaRSACTrainConfig(n_episodes=40, bc_warm_steps=60, seed=0),
                name=f"Safe-RL-Z{z_cnt}",
            )
        res_safe = evaluate_multi_day_closed_loop(env_ac, safe_agent_z, seasonal_eval_days, seed=42)

        # 分布式 GNN-MAPPO 零样本迁移测试（无需重训）
        res_marl = evaluate_multi_day_closed_loop(env_ac, marl_agent_10, seasonal_eval_days, seed=42)

        scaling_rows.append({
            "n_zones": z_cnt,
            "da_pso_offline_s": float(da_pso.offline_time_s),
            "safe_rl_train_s": float(safe_agent_z.train_time_s),
            "gnn_mappo_train_s": float(marl_agent_10.train_time_s),
            "ae_online_ms": float(res_kf["summary"]["online_ms_per_slot_mean"]),
            "gmpc_online_ms": float(res_mpc["summary"]["online_ms_per_slot_mean"]),
            "safe_rl_online_ms": float(res_safe["summary"]["online_ms_per_slot_mean"]),
            "gnn_mappo_online_ms": float(res_marl["summary"]["online_ms_per_slot_mean"]),
            "safe_rl_p95_ms": float(res_safe["summary"]["online_ms_per_slot_p95"]),
            "gnn_mappo_p95_ms": float(res_marl["summary"]["online_ms_per_slot_p95"]),
            "ae_ac_max_diff": float(res_kf["summary"]["ac_max_voltage_diff"]),
            "safe_rl_ac_max_diff": float(res_safe["summary"]["ac_max_voltage_diff"]),
            "gnn_mappo_ac_max_diff": float(res_marl["summary"]["ac_max_voltage_diff"]),
            "safe_rl_ac_viol_pct": float(res_safe["summary"]["ac_viol_pct"]),
            "gnn_mappo_ac_viol_pct": float(res_marl["summary"]["ac_viol_pct"]),
            "safe_rl_cost": float(res_safe["summary"]["mean_daily_cost"]),
            "gnn_mappo_cost": float(res_marl["summary"]["mean_daily_cost"]),
            "ae_cost": float(res_kf["summary"]["mean_daily_cost"]),
        })

    # ---- 云–边通信丢包鲁棒性对比（Z=10，横跨四季 53 个未见测试日） ----
    drop_eval_days = ANNUAL_UNSEEN_TEST_DAYS[::2]
    packet_drop_rows = []
    for drop_rate in (0.0, 0.10, 0.20, 0.30):
        # 集中式云端协调器承受完整广域网丢包率；去中心化边缘智能体直读本地传感器，仅受邻区链路丢包影响
        env_central = AnnualCoupledZEAEnv(
            ds_10,
            AnnualCoupledEnvConfig(
                use_health_twin=True,
                use_safety_shield=True,
                allow_v2g=True,
                packet_drop_rate=drop_rate,
                audit_ac_power_flow=(drop_rate == 0.20),
                seed=42,
            ),
            DayAheadEnvelopeConfig(
                cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42
            ),
        )
        env_dist = AnnualCoupledZEAEnv(
            ds_10,
            AnnualCoupledEnvConfig(
                use_health_twin=True,
                use_safety_shield=True,
                allow_v2g=True,
                packet_drop_rate=0.35 * drop_rate,
                audit_ac_power_flow=(drop_rate == 0.20),
                seed=42,
            ),
            DayAheadEnvelopeConfig(
                cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42
            ),
        )
        res_kf = evaluate_multi_day_closed_loop(env_central, KFRollingPolicy(), drop_eval_days, seed=42)
        res_safe = evaluate_multi_day_closed_loop(env_central, safe_agent_10, drop_eval_days, seed=42)
        res_marl = evaluate_multi_day_closed_loop(env_dist, marl_agent_10, drop_eval_days, seed=42)
        packet_drop_rows.append({
            "packet_drop_pct": int(round(100 * drop_rate)),
            "ae_cost": float(res_kf["summary"]["mean_daily_cost"]),
            "safe_rl_cost": float(res_safe["summary"]["mean_daily_cost"]),
            "gnn_mappo_cost": float(res_marl["summary"]["mean_daily_cost"]),
            "safe_rl_cvar90": float(res_safe["summary"]["cvar90_daily_cost"]),
            "gnn_mappo_cvar90": float(res_marl["summary"]["cvar90_daily_cost"]),
            "safe_rl_ac_max_diff": float(res_safe["summary"]["ac_max_voltage_diff"]),
            "gnn_mappo_ac_max_diff": float(res_marl["summary"]["ac_max_voltage_diff"]),
            "safe_rl_ac_viol_pct": float(res_safe["summary"]["ac_viol_pct"]),
            "gnn_mappo_ac_viol_pct": float(res_marl["summary"]["ac_viol_pct"]),
        })

    # ---- 全年 365 天（8760 小时）逐拍精确前推回代 AC 潮流审计 ----
    env_ac_365 = AnnualCoupledZEAEnv(
        ds_10,
        AnnualCoupledEnvConfig(
            use_health_twin=True, use_safety_shield=True, allow_v2g=True, audit_ac_power_flow=True, seed=42
        ),
        DayAheadEnvelopeConfig(
            cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=42
        ),
    )
    ac_365_safe = evaluate_multi_day_closed_loop(env_ac_365, safe_agent_10, list(range(365)), seed=42)["summary"]
    ac_365_marl = evaluate_multi_day_closed_loop(env_ac_365, marl_agent_10, list(range(365)), seed=42)["summary"]

    payload = {
        "scaling": scaling_rows,
        "packet_drop": packet_drop_rows,
        "ac_audit_365d": {
            "Safe-RL": {
                "ac_max_voltage_diff": ac_365_safe["ac_max_voltage_diff"],
                "ac_viol_pct": ac_365_safe["ac_viol_pct"],
                "v_min_overall": ac_365_safe["v_min_overall"],
            },
            "GNN-MAPPO": {
                "ac_max_voltage_diff": ac_365_marl["ac_max_voltage_diff"],
                "ac_viol_pct": ac_365_marl["ac_viol_pct"],
                "v_min_overall": ac_365_marl["v_min_overall"],
            },
        },
    }
    (RESULTS_DIR / "case_d.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("CASE D COMPLETE:")
    for row in scaling_rows:
        print(f"  Z={row['n_zones']:2d} | DA_PSO={row['da_pso_offline_s']:5.2f}s | KF={row['ae_online_ms']:.2f}ms | G-MPC={row['gmpc_online_ms']:.2f}ms | Safe-RL={row['safe_rl_online_ms']:.2f}ms | MARL={row['gnn_mappo_online_ms']:.2f}ms | AC_diff={row['safe_rl_ac_max_diff']:.5f} p.u.")
    for row in packet_drop_rows:
        print(f"  Drop {row['packet_drop_pct']:2d}% | KF={row['ae_cost']:7.1f} | Safe-RL={row['safe_rl_cost']:7.1f} | GNN-MAPPO={row['gnn_mappo_cost']:7.1f}")
    return payload


if __name__ == "__main__":
    run_case_d()
