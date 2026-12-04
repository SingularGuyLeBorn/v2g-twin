"""P2 + P3 扩展阶段 S5：实车 96 芯木桶压差降额、实车无 OCV ACI 半径与真实车联网故障闭环压力验证。

读取 external/nature2025_multimodal_soh/unpacked_sample 的真实车联网报文故障统计与 E6 实车 ACI 半径，
复用已训练好的 CVaR-SAC 与 GNN-MAPPO 检查点，在未见 106 天闭环环境中评估 P2/P3 安全性与经济性。
输出：results/p3_dispatch/p3_s5_field_stress.json 与 p3_s5_field_stress_summary.md。
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from p3_deep_common import (
    OUT_DIR,
    TEST_DAYS,
    build_custom_env,
    compact_summary,
    load_or_train_gnn_seed0,
    load_or_train_sac_seed0,
)
from v2g.core.paths import REPO_ROOT, RESULTS_DIR
from v2g.runtime import evaluate_annual_closed_loop
from v2g.solvers.dispatch import AdaptiveRobustPolicy, KFRollingPolicy
from v2g.solvers.estimation import summarize_field_telemetry_faults


EXT_SAMPLE_DIR = REPO_ROOT / "external" / "nature2025_multimodal_soh" / "unpacked_sample"
E6_JSON_PATH = RESULTS_DIR / "p1_battery" / "e6_field_ev_validation.json"


def _mean_flex_width_kw(env: Any) -> float:
    """读取环境内当前初始状态下 10 区 P2 可调功率宽度均值 (kW)。"""
    obs = env.reset_annual(start_day_idx=TEST_DAYS[0], init_soh=0.97, seed=0)
    obs = env.reset_day(TEST_DAYS[0])
    return float(np.mean(obs.battery_flex.hi_kw - obs.battery_flex.lo_kw))


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== [Stage S5] P2+P3 实车木桶压差降额与真实车联网通信压力验证 ===")

    if E6_JSON_PATH.exists():
        e6 = json.loads(E6_JSON_PATH.read_text(encoding="utf-8"))
        fault_stats = e6["e6bc_real_1ev_telemetry"]["telemetry_fault_summary"]
        tta_dict = e6["e6bc_real_1ev_telemetry"]["chronological_continual_tta_aci"]
        best_name, best_tta = min(tta_dict.items(), key=lambda kv: kv[1]["RMSE"])
        aci_delta_soh = float(np.clip(best_tta["aci_norm_delta_soh"], 0.015, 0.12))
    else:
        fault_stats = summarize_field_telemetry_faults(EXT_SAMPLE_DIR)
        best_name = "fallback"
        aci_delta_soh = 0.035

    spread_p50 = float(fault_stats["cell_spread_v_p50"])
    spread_p95 = float(fault_stats["cell_spread_v_p95"])
    emp_drop = float(np.clip(
        fault_stats["charging_blackout_gap_rate"]
        + fault_stats["sentinel_current_rate"]
        + fault_stats["zero_voltage_rate"]
        + fault_stats["invalid_soc_rate"],
        0.02,
        0.25,
    ))
    print(f"  实车遥测统计: spread_p50={spread_p50:.4f} V, spread_p95={spread_p95:.4f} V, emp_fault_drop={emp_drop:.4f}, aci_dSOH={aci_delta_soh:.4f}")

    sac_ag = load_or_train_sac_seed0()
    gnn_ag = load_or_train_gnn_seed0()

    # 1. P2 96 芯木桶压差降额扫描
    spread_sweep: List[Dict[str, Any]] = []
    spread_grid = sorted(set([0.0, 0.04, round(spread_p50, 4), 0.08, round(spread_p95, 4), 0.12]))
    for sp_v in spread_grid:
        env = build_custom_env(case="B", seed=0, cell_spread_v=sp_v, ac_voltage_margin_pu=0.002, audit_ac_power_flow=False)
        flex_w = _mean_flex_width_kw(env)
        kf_pol = KFRollingPolicy(env.zeas)
        r_sac = compact_summary(evaluate_annual_closed_loop(env, sac_ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))
        r_kf = compact_summary(evaluate_annual_closed_loop(env, kf_pol, TEST_DAYS, reset_annual=True, seed=0, action_mode="physical"))
        spread_sweep.append({
            "cell_spread_v": float(sp_v),
            "p2_mean_flex_width_kw": flex_w,
            "cvar_sac": r_sac,
            "kf_rolling": r_kf,
        })
        print(f"  [P2 Spread={sp_v:.4f} V] flex_width={flex_w:.1f} kW | SAC cost={r_sac['mean_daily_cost']:.1f}, viol={r_sac['feeder_viol_pct']:.2f}%")

    # 2. P2+P3 端到端实车工况闭环压力测试（含真实牛顿 AC 潮流复核）
    regimes = [
        {
            "regime": "Nominal(CaseB+ACMargin)",
            "obs_noise_scale": 1.0,
            "packet_drop_rate": 0.0,
            "observer_init_unc": 0.015,
            "cell_spread_v": 0.0,
        },
        {
            "regime": "RealEV-Imbalance+ACI",
            "obs_noise_scale": 1.0,
            "packet_drop_rate": 0.0,
            "observer_init_unc": aci_delta_soh,
            "cell_spread_v": spread_p95,
        },
        {
            "regime": "RealEV-FullTelemetryStress",
            "obs_noise_scale": 2.0,
            "packet_drop_rate": max(0.15, emp_drop),
            "observer_init_unc": aci_delta_soh,
            "cell_spread_v": spread_p95,
        },
    ]

    stress_results: List[Dict[str, Any]] = []
    for cfg in regimes:
        env = build_custom_env(
            case="B",
            seed=0,
            obs_noise_scale=cfg["obs_noise_scale"],
            packet_drop_rate=cfg["packet_drop_rate"],
            observer_init_unc=cfg["observer_init_unc"],
            cell_spread_v=cfg["cell_spread_v"],
            ac_voltage_margin_pu=0.002,
            audit_ac_power_flow=True,
        )
        flex_w = _mean_flex_width_kw(env)
        kf_pol = KFRollingPolicy(env.zeas)
        aro_pol = AdaptiveRobustPolicy(env.zeas)
        row: Dict[str, Any] = {**cfg, "p2_mean_flex_width_kw": flex_w}
        for pname, pol, mode in [
            ("CVaR-SAC", sac_ag, "rl_norm"),
            ("GNN-MAPPO", gnn_ag, "rl_norm"),
            ("ARO", aro_pol, "physical"),
            ("KF-Rolling", kf_pol, "physical"),
        ]:
            summ = compact_summary(evaluate_annual_closed_loop(env, pol, TEST_DAYS, reset_annual=True, seed=0, action_mode=mode))
            row[pname] = summ
            print(
                f"  [{cfg['regime']:26s}] {pname:10s}: cost={summ['mean_daily_cost']:.1f}, "
                f"CVaR90={summ['cvar90_daily_cost']:.1f}, feeder_viol={summ['feeder_viol_pct']:.2f}%, ac_viol={summ['ac_viol_pct']:.2f}%"
            )
        stress_results.append(row)

    payload = {
        "field_telemetry_fault_stats": fault_stats,
        "calibrated_params": {
            "selected_tta_model": best_name,
            "spread_p50_v": spread_p50,
            "spread_p95_v": spread_p95,
            "empirical_fault_drop_rate": emp_drop,
            "e6_aci_delta_soh": aci_delta_soh,
        },
        "p2_cell_spread_derating_sweep": spread_sweep,
        "p3_field_stress_regimes_with_ac_audit": stress_results,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    json_path = OUT_DIR / "p3_s5_field_stress.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {json_path} ({payload['runtime_s']}s)")


if __name__ == "__main__":
    main()
