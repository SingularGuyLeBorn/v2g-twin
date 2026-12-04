"""P3 扩展阶段 S6：顶会顶刊四大升级全量实现与消融实验。

对比并消融以下四大模块：
1. DSAC-T (TPAMI)：孪生值分布期望选择 + 方差自适应 Critic 梯度缩放
2. Cal-QL (NeurIPS 2023)：基于 Stage-1 因果锚定蒙特卡洛回报的离线转在线 Q 值下界校准
3. ShieldSurrogate (OmniSafe/DC3 风格)：可微护盾残差代理网络 g(s, a_raw) ≈ a_exec，打通 Stage-2 LP 梯度
4. DRMDP + Fuz-RL (NeurIPS 2024/2025) + GNN-CVaR-SAC：最坏情况倾斜分布鲁棒采样 + 观测平滑 + 图神经网络融合

评估维度：
- 消融 1 (S1 种子稳定性)：Seeds 0..4 训练稳定性对比（重点验证 Seed 4 崩塌是否根除）
- 消融 2 (S5 + P2 6A 分布偏移)：Nominal、RealEV-FullTelemetryStress、IEC61851-V1G(6A-3ph/20%fail)
- 消融 3 (Z=20 零样本拓扑扩展)：GNN-CVaR-SAC vs GNN-MAPPO 在 Z=20 下的零样本泛化表现

输出：results/p3_dispatch/p3_s6_topvenue_ablation.json 与 p3_s6_topvenue_ablation_summary.md。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from p3_deep_common import (
    CKPT_DIR,
    OUT_DIR,
    TEST_DAYS,
    TRAIN_DAYS,
    VAL_DAYS,
    build_custom_env,
    compact_summary,
    load_or_train_gnn_seed0,
    load_or_train_sac_seed0,
)
from v2g.core.paths import RESULTS_DIR
from v2g.problem.battery import step_battery_true_aggregate
from v2g.runtime import evaluate_annual_closed_loop
from v2g.solvers.dispatch import (
    AdaptiveRobustPolicy,
    train_annual_cvar_sac,
    train_annual_gnn_cvar_sac,
)


E6_JSON_PATH = RESULTS_DIR / "p1_battery" / "e6_field_ev_validation.json"
S1_JSON_PATH = OUT_DIR / "p3_s1_seeds.json"


def _load_e6_stress_params() -> Dict[str, float]:
    if E6_JSON_PATH.exists():
        e6 = json.loads(E6_JSON_PATH.read_text(encoding="utf-8"))
        fault_stats = e6["e6bc_real_1ev_telemetry"]["telemetry_fault_summary"]
        tta_dict = e6["e6bc_real_1ev_telemetry"]["chronological_continual_tta_aci"]
        _, best_tta = min(tta_dict.items(), key=lambda kv: kv[1]["RMSE"])
        aci_delta_soh = float(np.clip(best_tta["aci_norm_delta_soh"], 0.015, 0.12))
        spread_p95 = float(fault_stats["cell_spread_v_p95"])
        emp_drop = float(np.clip(
            fault_stats["charging_blackout_gap_rate"]
            + fault_stats["sentinel_current_rate"]
            + fault_stats["zero_voltage_rate"]
            + fault_stats["invalid_soc_rate"],
            0.02,
            0.25,
        ))
    else:
        spread_p95 = 0.15
        aci_delta_soh = 0.0703
        emp_drop = 0.15
    return {
        "spread_p95": spread_p95,
        "aci_dSOH": aci_delta_soh,
        "drop_rate": max(0.15, emp_drop),
    }


def _compute_physical_lower_bound(env: Any, days: List[int]) -> Dict[str, float]:
    """计算严格物理松弛理论下界（日历老化下界 + 边缘算力凸注水下界 + EV能量/未服务LP下界）。"""
    ds = env.dataset
    led = env.spec.ledger
    zeas = env.zeas
    n_days = len(days)
    t_len = n_days * 24
    n_zones = len(zeas)
    buy_p = ds.buy_price_cny_kwh[days].reshape(t_len)
    ev_arr = ds.ev_arrival_kwh[days].reshape(t_len, n_zones)
    fdl = ds.fdl_arrival_unit[days].reshape(n_days, 24, n_zones)
    bdl = ds.bdl_arrival_unit[days].reshape(n_days, 24, n_zones)
    idl = ds.idl_arrival_unit[days].reshape(n_days, 24, n_zones)

    env.reset_annual(start_day_idx=days[0], init_soh=0.97, seed=0)
    cal_deg_total = 0.0
    for d in days:
        env.reset_day(d)
        for h in range(24):
            bstep = step_battery_true_aggregate(
                env._battery_true,
                p_ac_kw=np.zeros(n_zones),
                ev_arrival_energy_kwh=np.zeros(n_zones),
                equiv_ev_count=env._equiv_ev_count,
                eta_charge=env._eta_c,
                eta_discharge=env._eta_d,
                ambient_temp_c=float(ds.ambient_temp_c[d, h]),
                electrical_spec=env.e_spec,
                thermal_spec=env.t_spec,
                aging_spec=env.a_spec,
                calendar_law=env.calendar_law,
                dt_hours=1.0,
                arrival_soc_drain_ratio=0.0,
            )
            env._battery_true = bstep.next_state
            cal_deg_total += float(
                np.sum(bstep.damage_pct * (env._equiv_ev_count * 2.5) * led.v_loss_cny_per_pt)
                * led.deg_cost_allocation_factor
            )

    sv_elec_total = 0.0
    for d_idx, d in enumerate(days):
        p_d = ds.buy_price_cny_kwh[d]
        for z_i, z in enumerate(zeas):
            w_tot = float(np.sum(fdl[d_idx, :, z_i] + bdl[d_idx, :, z_i] + idl[d_idx, :, z_i]))
            s_cap = z.max_local_service_unit
            lo, hi = -100.0, 0.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                s_h = np.clip((-mid / p_d - z.service_power_lin_coef) * s_cap / (2.0 * z.service_power_quad_coef), 0.0, s_cap)
                if np.sum(s_h) < w_tot:
                    hi = mid
                else:
                    lo = mid
            s_h = np.clip(
                (-0.5 * (lo + hi) / p_d - z.service_power_lin_coef) * s_cap / (2.0 * z.service_power_quad_coef),
                0.0,
                s_cap,
            )
            p_sv = z.server_idle_kw + z.service_power_lin_coef * s_h + z.service_power_quad_coef * ((s_h / s_cap) ** 2) * s_cap
            sv_elec_total += float(np.sum(p_sv * p_d))

    ev_min_total = 0.0
    for z_i, z in enumerate(zeas):
        c_obj = np.concatenate([buy_p, np.full(t_len, led.ev_unserved_drop_ratio * led.c_ev_unserved_cny_kwh), np.zeros(t_len)])
        a_mat = lil_matrix((2 * t_len, 3 * t_len))
        b_ub = np.zeros(2 * t_len)
        for t in range(t_len):
            a_mat[t, t] = -1.0
            a_mat[t, t_len + t] = -1.0
            if t > 0:
                a_mat[t, 2 * t_len + t - 1] = 1.0
            b_ub[t] = -ev_arr[t, z_i]
            a_mat[t_len + t, 2 * t_len + t] = 1.0
            a_mat[t_len + t, t_len + t] = -led.ev_residual_carry_ratio
        bounds = (
            [(0.0, z.max_ev_charge_kw)] * t_len
            + [(0.0, None)] * t_len
            + [(0.0, z.max_ev_charge_kw * led.ev_residual_cap_mult)] * t_len
        )
        res_lp = linprog(c_obj, A_ub=a_mat.tocsc(), b_ub=b_ub, bounds=bounds, method="highs")
        ev_min_total += float(res_lp.fun)

    return {
        "calendar_deg_floor": cal_deg_total / n_days,
        "sv_waterfill_floor": sv_elec_total / n_days,
        "ev_unserved_lp_floor": ev_min_total / n_days,
        "strict_physical_lower_bound": (cal_deg_total + sv_elec_total + ev_min_total) / n_days,
    }


def _eval_regimes(agent: Any, envs: Dict[str, Any], action_mode: str = "rl_norm") -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for reg_name, env in envs.items():
        res = evaluate_annual_closed_loop(env, agent, TEST_DAYS, reset_annual=True, seed=0, action_mode=action_mode)
        out[reg_name] = compact_summary(res)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== [Stage S6] P3 顶会顶刊四大升级全量实现与消融实验 ===")

    sp = _load_e6_stress_params()
    print(f"  实车压力参数: spread_p95={sp['spread_p95']:.4f} V, aci_dSOH={sp['aci_dSOH']:.4f}, drop_rate={sp['drop_rate']:.4f}")

    # 构造 4 个评估环境（含未见组合极端 OOD 工况），以及完全盲域随机化训练池（严禁使用测试参数）
    env_nom = build_custom_env(case="B", seed=0, ac_voltage_margin_pu=0.002, audit_ac_power_flow=False)
    phys_lb = _compute_physical_lower_bound(env_nom, TEST_DAYS)
    print(
        f"  严格物理松弛理论下界: {phys_lb['strict_physical_lower_bound']:.1f} CNY/d "
        f"(Calendar={phys_lb['calendar_deg_floor']:.1f}, SV={phys_lb['sv_waterfill_floor']:.1f}, EV-LP={phys_lb['ev_unserved_lp_floor']:.1f})"
    )

    env_s5 = build_custom_env(
        case="B",
        seed=0,
        obs_noise_scale=2.0,
        packet_drop_rate=sp["drop_rate"],
        observer_init_unc=sp["aci_dSOH"],
        cell_spread_v=sp["spread_p95"],
        ac_voltage_margin_pu=0.002,
        audit_ac_power_flow=False,
    )
    env_6a = build_custom_env(
        case="B",
        seed=0,
        p_min_charge_kw=4.14,
        wake_fail_prob=0.20,
        calendar_aware_cdeg_weight=0.50,
        ac_voltage_margin_pu=0.002,
        audit_ac_power_flow=False,
    )
    env_ood = build_custom_env(
        case="B",
        seed=0,
        obs_noise_scale=2.5,
        packet_drop_rate=0.20,
        observer_init_unc=0.09,
        cell_spread_v=0.18,
        p_min_charge_kw=4.14,
        wake_fail_prob=0.25,
        calendar_aware_cdeg_weight=0.50,
        ac_voltage_margin_pu=0.002,
        audit_ac_power_flow=False,
    )
    env_blind_1 = build_custom_env(
        case="B",
        seed=101,
        obs_noise_scale=1.2,
        packet_drop_rate=0.04,
        observer_init_unc=0.025,
        cell_spread_v=0.04,
        p_min_charge_kw=1.5,
        wake_fail_prob=0.05,
        ac_voltage_margin_pu=0.002,
        audit_ac_power_flow=False,
    )
    env_blind_2 = build_custom_env(
        case="B",
        seed=202,
        obs_noise_scale=1.5,
        packet_drop_rate=0.08,
        observer_init_unc=0.045,
        cell_spread_v=0.08,
        p_min_charge_kw=2.8,
        wake_fail_prob=0.10,
        ac_voltage_margin_pu=0.002,
        audit_ac_power_flow=False,
    )
    eval_envs = {
        "Nominal": env_nom,
        "S5-TelemetryStress": env_s5,
        "P2-IEC61851-6A": env_6a,
        "OOD-CombinedExtreme": env_ood,
    }
    dr_pool = [env_nom, env_blind_1, env_blind_2]

    # 基线参考加载
    sac_base = load_or_train_sac_seed0()
    gnn_base = load_or_train_gnn_seed0()
    aro_pol = AdaptiveRobustPolicy(env_nom.zeas)

    # ------------------------------------------------------------------
    # 消融 1：Seeds 0..4 训练稳定性对比（修复 Seed 4 崩塌）
    # ------------------------------------------------------------------
    print("\n--- [Ablation 1] Training Seeds 0..4 Stability (Fixing Seed 4 Collapse) ---")
    env_b_train = build_custom_env(case="B", seed=0)
    seeds = [0, 1, 2, 3, 4]

    if S1_JSON_PATH.exists():
        s1_data = json.loads(S1_JSON_PATH.read_text(encoding="utf-8"))
        base_runs = s1_data["training_seeds"]["CVaR-SAC"]["runs"]
    else:
        base_runs = []
        for s in seeds:
            ag = train_annual_cvar_sac(
                env_b_train, TRAIN_DAYS, n_episodes=48, batch_size=128,
                use_warm_start=True, val_days=VAL_DAYS, seed=s, prefer_cuda=True,
            )
            r = compact_summary(evaluate_annual_closed_loop(env_b_train, ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))
            base_runs.append({"seed": s, **r, "train_time_s": float(ag.train_time_s)})

    dsac_calql_runs: List[Dict[str, Any]] = []
    dsac_calql_seed0 = None
    for s in seeds:
        ag = train_annual_cvar_sac(
            env_b_train, TRAIN_DAYS, n_episodes=48, batch_size=128,
            use_warm_start=True, val_days=VAL_DAYS, seed=s, prefer_cuda=True,
            use_dsac_t=True, use_cal_ql=True, cal_ql_weight=0.5,
        )
        r = compact_summary(evaluate_annual_closed_loop(env_b_train, ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))
        row = {"seed": s, **r, "train_time_s": float(ag.train_time_s)}
        dsac_calql_runs.append(row)
        if s == 0:
            dsac_calql_seed0 = ag
        print(f"  [Seed {s}] CVaR-SAC+DSAC-T+Cal-QL: cost={row['mean_daily_cost']:.1f}, cvar90={row['cvar90_daily_cost']:.1f}, viol={row['feeder_viol_pct']:.2f}%")

    gnn_cvar_runs: List[Dict[str, Any]] = []
    gnn_cvar_seed0 = None
    for s in seeds:
        ag = train_annual_gnn_cvar_sac(
            env_b_train, TRAIN_DAYS, n_episodes=48, batch_size=128,
            use_warm_start=True, val_days=VAL_DAYS, seed=s, prefer_cuda=True,
            use_dsac_t=True, use_cal_ql=True, cal_ql_weight=0.5,
            use_shield_surrogate=True, shield_penalty_weight=0.25,
            dr_envs=dr_pool, drmdp_eta=1.0, obs_smooth_std=0.02,
        )
        r = compact_summary(evaluate_annual_closed_loop(env_b_train, ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))
        row = {"seed": s, **r, "train_time_s": float(ag.train_time_s)}
        gnn_cvar_runs.append(row)
        if s == 0:
            gnn_cvar_seed0 = ag
            ag.save(str(CKPT_DIR / "gnn_cvar_sac_full_seed0.pt"))
        print(f"  [Seed {s}] GNN-CVaR-SAC(Full)    : cost={row['mean_daily_cost']:.1f}, cvar90={row['cvar90_daily_cost']:.1f}, viol={row['feeder_viol_pct']:.2f}%")

    def _agg_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        c = np.array([r["mean_daily_cost"] for r in runs], dtype=np.float64)
        v = np.array([r["cvar90_daily_cost"] for r in runs], dtype=np.float64)
        return {
            "runs": runs,
            "cost_mean": float(c.mean()),
            "cost_std": float(c.std()),
            "cost_min": float(c.min()),
            "cost_max": float(c.max()),
            "cvar90_mean": float(v.mean()),
            "cvar90_std": float(v.std()),
        }

    seed_ablation = {
        "CVaR-SAC(Baseline)": _agg_runs(base_runs),
        "CVaR-SAC+DSAC-T+Cal-QL": _agg_runs(dsac_calql_runs),
        "GNN-CVaR-SAC(Full)": _agg_runs(gnn_cvar_runs),
    }

    # ------------------------------------------------------------------
    # 消融 2：四大模块逐项叠加消融（Nominal / S5 / P2-6A）
    # ------------------------------------------------------------------
    print("\n--- [Ablation 2] Component Ablation Across Nominal / S5 / P2-6A ---")
    assert dsac_calql_seed0 is not None and gnn_cvar_seed0 is not None

    sac_shield_seed0 = train_annual_cvar_sac(
        env_b_train, TRAIN_DAYS, n_episodes=48, batch_size=128,
        use_warm_start=True, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
        use_dsac_t=True, use_cal_ql=True, cal_ql_weight=0.5,
        use_shield_surrogate=True, shield_penalty_weight=0.25,
    )
    sac_drmdp_seed0 = train_annual_cvar_sac(
        env_b_train, TRAIN_DAYS, n_episodes=48, batch_size=128,
        use_warm_start=True, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
        use_dsac_t=True, use_cal_ql=True, cal_ql_weight=0.5,
        use_shield_surrogate=True, shield_penalty_weight=0.25,
        dr_envs=dr_pool, drmdp_eta=1.0, obs_smooth_std=0.05,
    )
    sac_drmdp_seed0.save(str(CKPT_DIR / "cvar_sac_topvenue_full_seed0.pt"))

    # 无图版本 vs 有图版本（以及 GNN-CVaR-SAC 去掉 DRMDP 的消融）
    gnn_cvar_nodrmdp = train_annual_gnn_cvar_sac(
        env_b_train, TRAIN_DAYS, n_episodes=48, batch_size=128,
        use_warm_start=True, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
        use_dsac_t=True, use_cal_ql=True, cal_ql_weight=0.5,
        use_shield_surrogate=True, shield_penalty_weight=0.25,
        dr_envs=None, obs_smooth_std=0.0,
    )

    variants = [
        ("ARO(Baseline)", aro_pol, "physical"),
        ("GNN-MAPPO(Baseline)", gnn_base, "rl_norm"),
        ("CVaR-SAC(Baseline)", sac_base, "rl_norm"),
        ("+DSAC-T+Cal-QL", dsac_calql_seed0, "rl_norm"),
        ("+DSAC-T+Cal-QL+ShieldSurrogate", sac_shield_seed0, "rl_norm"),
        ("+DSAC-T+Cal-QL+Shield+DRMDP(MLP-Full)", sac_drmdp_seed0, "rl_norm"),
        ("GNN-CVaR-SAC(No-DRMDP)", gnn_cvar_nodrmdp, "rl_norm"),
        ("GNN-CVaR-SAC(Full)", gnn_cvar_seed0, "rl_norm"),
    ]

    component_ablation: Dict[str, Dict[str, Any]] = {}
    for v_name, ag, mode in variants:
        res_map = _eval_regimes(ag, eval_envs, action_mode=mode)
        component_ablation[v_name] = res_map
        print(
            f"  {v_name:40s} | Nom={res_map['Nominal']['mean_daily_cost']:.1f} "
            f"| S5={res_map['S5-TelemetryStress']['mean_daily_cost']:.1f} "
            f"| 6A={res_map['P2-IEC61851-6A']['mean_daily_cost']:.1f} "
            f"| OOD={res_map['OOD-CombinedExtreme']['mean_daily_cost']:.1f}"
        )

    # ------------------------------------------------------------------
    # 消融 3：Z=20 零样本拓扑扩区泛化（GNN-CVaR-SAC vs GNN-MAPPO）
    # ------------------------------------------------------------------
    print("\n--- [Ablation 3] Zero-Shot Z=20 Scaling Generalization ---")
    env_z20 = build_custom_env(case="B", n_zones=20, seed=0, ac_voltage_margin_pu=0.002, audit_ac_power_flow=False)
    adj_z20 = env_z20.zea_graph_adj

    gnn_base.update_graph_adj(adj_z20)
    r_gnn_z20 = compact_summary(evaluate_annual_closed_loop(env_z20, gnn_base, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))

    gnn_cvar_seed0.update_graph_adj(adj_z20)
    r_gnn_cvar_z20 = compact_summary(evaluate_annual_closed_loop(env_z20, gnn_cvar_seed0, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))

    aro_z20 = AdaptiveRobustPolicy(env_z20.zeas)
    r_aro_z20 = compact_summary(evaluate_annual_closed_loop(env_z20, aro_z20, TEST_DAYS, reset_annual=True, seed=0, action_mode="physical"))

    # 恢复 Z=10 邻接矩阵
    adj_z10 = env_nom.zea_graph_adj
    gnn_base.update_graph_adj(adj_z10)
    gnn_cvar_seed0.update_graph_adj(adj_z10)

    z20_ablation = {
        "ARO(Z=20)": r_aro_z20,
        "GNN-MAPPO(Z=20)": r_gnn_z20,
        "GNN-CVaR-SAC(Z=20)": r_gnn_cvar_z20,
    }
    print(f"  Z=20 Zero-Shot | ARO={r_aro_z20['mean_daily_cost']:.1f} | GNN-MAPPO={r_gnn_z20['mean_daily_cost']:.1f} | GNN-CVaR-SAC={r_gnn_cvar_z20['mean_daily_cost']:.1f}")

    elapsed = time.perf_counter() - t0
    payload = {
        "elapsed_s": elapsed,
        "stress_params": sp,
        "physical_lower_bound": phys_lb,
        "ablation_1_seeds": seed_ablation,
        "ablation_2_components": component_ablation,
        "ablation_3_z20_zeroshot": z20_ablation,
    }
    (OUT_DIR / "p3_s6_topvenue_ablation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# P3 顶会顶刊四大升级与无泄漏盲域消融实验总结\n",
        f"- 严格物理松弛理论下界 (zero cycling deg): {phys_lb['strict_physical_lower_bound']:.1f} CNY/d "
        f"(Calendar={phys_lb['calendar_deg_floor']:.1f}, SV={phys_lb['sv_waterfill_floor']:.1f}, EV-LP={phys_lb['ev_unserved_lp_floor']:.1f})\n\n",
        "## 1. 训练种子稳定性 (Seeds 0..4)\n",
        "| 算法 | Seed 0..4 均值 | 标准差 | 最差种子 (Max) | Seed 4 |\n",
        "| :--- | ---: | ---: | ---: | ---: |\n",
    ]
    for k, d in seed_ablation.items():
        s4 = next((r["mean_daily_cost"] for r in d["runs"] if r["seed"] == 4), float("nan"))
        lines.append(f"| {k} | {d['cost_mean']:.1f} | {d['cost_std']:.1f} | {d['cost_max']:.1f} | {s4:.1f} |\n")

    lines.append("\n## 2. 模块逐项消融（106 天测试期日均成本 / CVaR90，全员未见过 S5/6A/OOD 测试工况）\n")
    lines.append("| 变体 | Nominal | S5 车联网压力 | P2 IEC 61851 6A | OOD 组合极端压力 |\n")
    lines.append("| :--- | ---: | ---: | ---: | ---: |\n")
    for v_name, m in component_ablation.items():
        lines.append(
            f"| {v_name} | {m['Nominal']['mean_daily_cost']:.1f} ({m['Nominal']['cvar90_daily_cost']:.1f}) | "
            f"{m['S5-TelemetryStress']['mean_daily_cost']:.1f} ({m['S5-TelemetryStress']['cvar90_daily_cost']:.1f}) | "
            f"{m['P2-IEC61851-6A']['mean_daily_cost']:.1f} ({m['P2-IEC61851-6A']['cvar90_daily_cost']:.1f}) | "
            f"{m['OOD-CombinedExtreme']['mean_daily_cost']:.1f} ({m['OOD-CombinedExtreme']['cvar90_daily_cost']:.1f}) |\n"
        )

    lines.append("\n## 3. Z=20 零样本扩区泛化\n")
    lines.append("| 方法 | 日均成本 | CVaR90 | 越限率 (%) |\n")
    lines.append("| :--- | ---: | ---: | ---: |\n")
    for k, r in z20_ablation.items():
        lines.append(f"| {k} | {r['mean_daily_cost']:.1f} | {r['cvar90_daily_cost']:.1f} | {r['feeder_viol_pct']:.2f}% |\n")

    (OUT_DIR / "p3_s6_topvenue_ablation_summary.md").write_text("".join(lines), encoding="utf-8")
    print(f"\n[S6 完成] 耗时 {elapsed:.1f}s -> {OUT_DIR / 'p3_s6_topvenue_ablation.json'}")


if __name__ == "__main__":
    main()
