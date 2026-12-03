"""P2（电池/算力柔性域、两级安全护盾、因果日前包络与 LinDistFlow/AC 审计）实验主脚本。

运行输出保存至 results/v2/p2_flex_dispatch/*.json。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from v2g_v2.core.paths import REPO_ROOT, RESULTS_DIR
from v2g_v2.problem.battery import BatteryAgingSpec, BatteryElectricalSpec, BatteryThermalSpec
from v2g_v2.problem.battery.battery_contracts import BatteryStateSohEstimate
from v2g_v2.problem.dispatch import (
    AnnualCoupledDispatchEnv,
    ConstraintSpec,
    ProblemSpec,
    build_reinforced_ieee33_spec,
    build_scaled_zea_configs,
    load_annual_dataset,
    make_annual_case_spec,
)
from v2g_v2.runtime import evaluate_annual_closed_loop
from v2g_v2.solvers.dispatch import KFRollingPolicy
from v2g_v2.solvers.estimation import AggregateFleetBatteryObserver, ZEAKalmanBeliefFilter
from v2g_v2.solvers.flexibility import (
    AggregateFleetFlexSolver,
    TwoStageZEASafetyShield,
    synthesize_day_ahead_envelope,
)
from v2g_v2.solvers.network import LinDistFlowSolver, solve_ac_multi


OUT_DIR = RESULTS_DIR / "v2" / "p2_flex_dispatch"


class _AggressiveStressPolicy:
    """压力测试激进策略：故意把 EV 充电与算力推向高负荷上界，用于测试安全护盾防越限效果。"""

    name = "Aggressive-Unconstrained"
    style = "projected"

    def __init__(self, zeas: list) -> None:
        self.ev_hi = np.array([z.max_ev_charge_kw for z in zeas], dtype=np.float64)
        self.sv_hi = np.array([z.max_local_service_unit for z in zeas], dtype=np.float64)
        self.vfc_hi = np.array([z.max_vfc_support_unit for z in zeas], dtype=np.float64)

    def act(self, obs) -> np.ndarray:
        da = obs.day_ahead_slot
        return np.column_stack([
            0.95 * self.ev_hi,
            0.90 * self.sv_hi,
            0.50 * da["b_mig_bar"],
            0.30 * self.vfc_hi,
        ])


def _make_env(dataset, zeas, feeder, solver, *, legacy_soc: bool, cont_days: bool, use_shield: bool, audit_ac: bool = False) -> AnnualCoupledDispatchEnv:
    spec = ProblemSpec(
        seed=0,
        constraints=ConstraintSpec(
            allow_v2g=True,
            use_health_twin=True,
            use_safety_shield=use_shield,
            audit_ac_power_flow=audit_ac,
            legacy_soc_drain=legacy_soc,
            continuous_across_days=cont_days,
        ),
    )
    return AnnualCoupledDispatchEnv(
        dataset=dataset,
        spec=spec,
        feeder=feeder,
        feeder_solver=solver,
        battery_observer=AggregateFleetBatteryObserver(n_zones=len(zeas)),
        flex_solver=AggregateFleetFlexSolver(zeas=zeas),
        envelope_fn=synthesize_day_ahead_envelope,
        belief_filter=ZEAKalmanBeliefFilter(n_zones=len(zeas)),
        shield=TwoStageZEASafetyShield(zeas=zeas, feeder=feeder) if use_shield else None,
        ac_auditor=solve_ac_multi if audit_ac else None,
        zeas=zeas,
    )


def run_p2_e1_parity_and_defects(dataset, zeas, feeder, solver) -> Dict[str, Any]:
    """P2-E1：v1 golden_v1_baseline 对拍与能量守恒/跨日连续配置定量对比。"""
    golden_path = RESULTS_DIR / "golden_v1_baseline.json"
    v1_golden = json.loads(golden_path.read_text(encoding="utf-8"))["annual_kf_days_10_260"]

    # 与 golden_v1_baseline 同口径的两日对拍 [10, 260] + 完整 250 天 [10..259] 对照
    days_2 = [10, 260]
    days_250 = list(range(10, 260))
    kf_pol = KFRollingPolicy(zeas)
    env_leg = _make_env(dataset, zeas, feeder, solver, legacy_soc=True, cont_days=False, use_shield=True)
    res_leg_2d = evaluate_annual_closed_loop(env_leg, kf_pol, days_2, reset_annual=True, init_soh=0.97, seed=0)
    res_leg_250d = evaluate_annual_closed_loop(env_leg, kf_pol, days_250, reset_annual=True, init_soh=0.97, seed=0)

    env_fix = _make_env(dataset, zeas, feeder, solver, legacy_soc=False, cont_days=True, use_shield=True)
    res_fix_250d = evaluate_annual_closed_loop(env_fix, kf_pol, days_250, reset_annual=True, init_soh=0.97, seed=0)

    # 日前包络因果抽样审计（Days 0..30）
    soh = np.full(10, 0.97)
    causal_audit = []
    for d in range(31):
        da = synthesize_day_ahead_envelope(dataset, d, feeder, soh)
        max_hist = max(da.sampled_history_days) if da.sampled_history_days else -1
        pv_rmse = float(np.sqrt(np.mean((dataset.pv_forecast_kw[d] - dataset.pv_output_kw[d]) ** 2)))
        causal_audit.append({"day": d, "max_sampled_hist_day": int(max_hist), "strictly_causal": bool(max_hist < d), "pv_rmse_kw": pv_rmse})

    out = {
        "v1_golden_days_10_260": v1_golden,
        "v2_legacy_2day_10_260": res_leg_2d["summary"],
        "v2_legacy_250d_summary": res_leg_250d["summary"],
        "v2_fixed_causal_250d_summary": res_fix_250d["summary"],
        "causal_envelope_audit_0_30": causal_audit,
    }
    (OUT_DIR / "p2_e1_parity.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_p2_e2_shield_and_flex(dataset, zeas, feeder, solver) -> Dict[str, Any]:
    """P2-E2：106 天未见测试集安全护盾压力对比 + P2 热-健康-共形降额曲面扫描。"""
    test_days = list(range(259, 365))
    peak_day = int(259 + np.argmax(np.mean(dataset.ambient_temp_c[259:365], axis=1)))

    # 1. 无护盾 vs 完整两级护盾在激进策略下的 106 天未见轨压力测试
    stress_pol = _AggressiveStressPolicy(zeas)
    env_unshielded = _make_env(dataset, zeas, feeder, solver, legacy_soc=False, cont_days=True, use_shield=False)
    res_no_shield = evaluate_annual_closed_loop(
        env_unshielded, stress_pol, test_days, reset_annual=True, seed=0, record_traces_for_days=[peak_day]
    )
    env_shielded = _make_env(dataset, zeas, feeder, solver, legacy_soc=False, cont_days=True, use_shield=True)
    res_shield = evaluate_annual_closed_loop(
        env_shielded, stress_pol, test_days, reset_annual=True, seed=0, record_traces_for_days=[peak_day]
    )
    # 同环境中 KF-Rolling 正常基准
    kf_res = evaluate_annual_closed_loop(
        env_shielded, KFRollingPolicy(zeas), test_days, reset_annual=True, seed=0, record_traces_for_days=[peak_day]
    )

    # 2. P2 热-健康-共形不确定度降额扫描（SOH x Temp）
    flex_solver = AggregateFleetFlexSolver(zeas=zeas)
    a_spec = BatteryAgingSpec()
    soh_grid = np.linspace(0.80, 1.00, 11)
    temp_grid = np.linspace(-5.0, 45.0, 11)
    surface_hi_mw = np.zeros((len(soh_grid), len(temp_grid)), dtype=np.float64)
    surface_hi_conformal_mw = np.zeros((len(soh_grid), len(temp_grid)), dtype=np.float64)
    base_hi_sum = float(sum(z.max_ev_charge_kw for z in zeas)) / 1000.0
    spec_b = make_annual_case_spec("B", 10)
    for i, s_val in enumerate(soh_grid):
        for j, t_val in enumerate(temp_grid):
            est0 = BatteryStateSohEstimate(
                soh_est=np.full(10, s_val), soh_uncertainty=np.zeros(10),
                r0_est_ohm=np.full(10, 0.05), temp_est_c=np.full(10, t_val),
                soc_est=np.full(10, 0.50), marginal_aging_cny_kwh=np.full(10, 0.25),
                calendar_rate_pct_h=np.full(10, 1e-4), method="scan", chemistry="NMC", fidelity="aggregate", is_oracle=False,
            )
            est_c = BatteryStateSohEstimate(
                soh_est=np.full(10, s_val), soh_uncertainty=np.full(10, 0.02),
                r0_est_ohm=np.full(10, 0.05), temp_est_c=np.full(10, t_val),
                soc_est=np.full(10, 0.50), marginal_aging_cny_kwh=np.full(10, 0.25),
                calendar_rate_pct_h=np.full(10, 1e-4), method="scan", chemistry="NMC", fidelity="aggregate", is_oracle=False,
            )
            surface_hi_mw[i, j] = float(np.sum(flex_solver.compute(est0, spec_b).hi_kw)) / 1000.0
            surface_hi_conformal_mw[i, j] = float(np.sum(flex_solver.compute(est_c, spec_b).hi_kw)) / 1000.0

    out = {
        "peak_day_idx": peak_day,
        "unshielded_stress": res_no_shield["summary"],
        "shielded_stress": res_shield["summary"],
        "shielded_kf_rolling": kf_res["summary"],
        "unshielded_v_min_daily": [r["v_min_ldf"] for r in res_no_shield["daily"]],
        "shielded_v_min_daily": [r["v_min_ldf"] for r in res_shield["daily"]],
        "peak_day_trace_shielded_stress": res_shield["traces"][peak_day],
        "peak_day_trace_unshielded_stress": res_no_shield["traces"][peak_day],
        "peak_day_trace_kf": kf_res["traces"][peak_day],
        "flex_surface": {
            "soh_grid": soh_grid.tolist(),
            "temp_grid": temp_grid.tolist(),
            "base_hi_mw": base_hi_sum,
            "hi_mw_no_qhat": surface_hi_mw.tolist(),
            "hi_mw_qhat_002": surface_hi_conformal_mw.tolist(),
        },
    }
    (OUT_DIR / "p2_e2_shield_flex.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_p2_e3_ac_audit(dataset, zeas, feeder, solver) -> Dict[str, Any]:
    """P2-E3：106 天未见测试集 KF-Rolling 全时段 LinDistFlow vs 精确前推回代 AC 潮流审计。"""
    test_days = list(range(259, 365))
    env_ac = _make_env(dataset, zeas, feeder, solver, legacy_soc=False, cont_days=True, use_shield=True, audit_ac=True)
    res_ac = evaluate_annual_closed_loop(env_ac, KFRollingPolicy(zeas), test_days, reset_annual=True, seed=0)
    out = {
        "summary": res_ac["summary"],
        "daily_ac_max_diff": [r["ac_max_diff"] for r in res_ac["daily"]],
        "daily_v_min_ldf": [r["v_min_ldf"] for r in res_ac["daily"]],
    }
    (OUT_DIR / "p2_e3_ac_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_annual_dataset()
    zeas = build_scaled_zea_configs(10)
    feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas])
    solver = LinDistFlowSolver(feeder)

    print("[P2-E1] 运行 v1 对拍与能量守恒/连续演化对照...")
    e1 = run_p2_e1_parity_and_defects(dataset, zeas, feeder, solver)
    print(f"  [2d 10,260 对拍] v1 golden={e1['v1_golden_days_10_260']['mean_daily_cost']:.1f} (deg={e1['v1_golden_days_10_260']['mean_deg_cost']:.1f}) vs "
          f"v2 legacy_mode={e1['v2_legacy_2day_10_260']['mean_daily_cost']:.1f} (deg={e1['v2_legacy_2day_10_260']['mean_deg_cost']:.1f})")
    print(f"  [250d 对照] legacy_mode={e1['v2_legacy_250d_summary']['mean_daily_cost']:.1f} vs fixed_causal={e1['v2_fixed_causal_250d_summary']['mean_daily_cost']:.1f}")

    print("[P2-E2] 运行 106 天未见测试集安全护盾与柔性曲面消融...")
    e2 = run_p2_e2_shield_and_flex(dataset, zeas, feeder, solver)
    print(f"  无护盾激进策略: viol={e2['unshielded_stress']['feeder_viol_pct']:.2f}%, v_min={e2['unshielded_stress']['v_min_overall']:.4f} | "
          f"启用护盾: viol={e2['shielded_stress']['feeder_viol_pct']:.2f}%, v_min={e2['shielded_stress']['v_min_overall']:.4f}")

    print("[P2-E3] 运行 106 天 LinDistFlow vs 精确前推回代 AC 潮流审计...")
    e3 = run_p2_e3_ac_audit(dataset, zeas, feeder, solver)
    print(f"  AC 审计: max_ldf_ac_gap={e3['summary']['ac_max_voltage_diff']:.5f} p.u., ac_viol={e3['summary']['ac_viol_pct']:.2f}%")


if __name__ == "__main__":
    main()
