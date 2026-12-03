"""P3 阶段 2：全量关键参数敏感性分析（老化估值/分摊、risk_weight、日前 alpha、AC 安全裕度、护盾惩罚 lambda、KF 噪声信任度）。

输出至 results/p3_dispatch/p3_s2_sensitivity.json。
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

from p3_deep_common import (
    OUT_DIR,
    SAC_RN_CKPT,
    TEST_DAYS,
    TRAIN_DAYS,
    VAL_DAYS,
    build_custom_env,
    compact_summary,
    load_or_train_sac_seed0,
)
from v2g.runtime import evaluate_annual_closed_loop
from v2g.solvers.dispatch import AdaptiveRobustPolicy, KFRollingPolicy, train_annual_cvar_sac
from v2g.solvers.flexibility import DayAheadEnvelopeConfig


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== [Stage 2/4] 全量关键参数敏感性分析 ===")

    sac_agent = load_or_train_sac_seed0()
    out: Dict[str, Any] = {}

    # 2A. 电池老化单价 v_loss_cny_per_pt
    vloss_rows = []
    for v_pt in (800.0, 1200.0, 1600.0, 2000.0, 2400.0):
        env_v = build_custom_env(case="B", v_loss_cny_per_pt=v_pt)
        r_sac = evaluate_annual_closed_loop(env_v, sac_agent, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        r_aro = evaluate_annual_closed_loop(env_v, AdaptiveRobustPolicy(env_v.zeas), TEST_DAYS, reset_annual=True, seed=0, action_mode="physical")
        r_kf = evaluate_annual_closed_loop(env_v, KFRollingPolicy(env_v.zeas), TEST_DAYS, reset_annual=True, seed=0, action_mode="physical")
        vloss_rows.append({"v_loss_cny_per_pt": v_pt, "cvar_sac": compact_summary(r_sac), "aro": compact_summary(r_aro), "kf_rolling": compact_summary(r_kf)})
        print(f"  [Sens v_loss={v_pt:6.0f}] SAC={r_sac['summary']['mean_daily_cost']:.1f} (deg={r_sac['summary']['mean_deg_cost']:.1f}) | KF={r_kf['summary']['mean_daily_cost']:.1f}")
    out["v_loss_cny_per_pt"] = vloss_rows

    # 2B. 退化归属分摊系数 deg_cost_allocation_factor
    alloc_rows = []
    for fac in (0.35, 0.55, 0.75, 1.00):
        env_f = build_custom_env(case="B", deg_cost_allocation_factor=fac)
        r_sac = evaluate_annual_closed_loop(env_f, sac_agent, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        r_kf = evaluate_annual_closed_loop(env_f, KFRollingPolicy(env_f.zeas), TEST_DAYS, reset_annual=True, seed=0, action_mode="physical")
        alloc_rows.append({"deg_allocation_factor": fac, "cvar_sac": compact_summary(r_sac), "kf_rolling": compact_summary(r_kf)})
    out["deg_cost_allocation_factor"] = alloc_rows

    # 2C. CVaR-SAC 风险偏好系数 risk_weight（重训并缓存 risk_weight=0.0 供消融复用）
    rw_rows = []
    env_b = build_custom_env(case="B", seed=0)
    for rw in (0.0, 0.15, 0.30, 0.50, 0.70):
        if abs(rw - 0.30) < 1e-9:
            ag_rw = sac_agent
        else:
            ag_rw = train_annual_cvar_sac(
                env_b, TRAIN_DAYS, n_episodes=48, batch_size=128, risk_weight=rw,
                use_warm_start=True, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
            )
            if abs(rw) < 1e-9:
                ag_rw.save(str(SAC_RN_CKPT))
        res = evaluate_annual_closed_loop(env_b, ag_rw, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        s = compact_summary(res)
        rw_rows.append({"risk_weight": rw, **s})
        print(f"  [Sens risk_weight={rw:.2f}] mean={s['mean_daily_cost']:.1f}, CVaR90={s['cvar90_daily_cost']:.1f}, std={s['std_daily_cost']:.1f}")
    out["cvar_risk_weight"] = rw_rows

    # 2D. 日前包络置信度 cvar_alpha
    alpha_rows = []
    for alpha in (0.75, 0.85, 0.90, 0.95, 0.98):
        env_a = build_custom_env(case="B", da_cfg=DayAheadEnvelopeConfig(cvar_alpha=alpha))
        r_sac = evaluate_annual_closed_loop(env_a, sac_agent, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        r_aro = evaluate_annual_closed_loop(env_a, AdaptiveRobustPolicy(env_a.zeas), TEST_DAYS, reset_annual=True, seed=0, action_mode="physical")
        r_kf = evaluate_annual_closed_loop(env_a, KFRollingPolicy(env_a.zeas), TEST_DAYS, reset_annual=True, seed=0, action_mode="physical")
        alpha_rows.append({"cvar_alpha": alpha, "cvar_sac": compact_summary(r_sac), "aro": compact_summary(r_aro), "kf_rolling": compact_summary(r_kf)})
        print(f"  [Sens da_alpha={alpha:.2f}] SAC={r_sac['summary']['mean_daily_cost']:.1f} (CVaR90={r_sac['summary']['cvar90_daily_cost']:.1f}) | KF={r_kf['summary']['mean_daily_cost']:.1f}")
    out["day_ahead_cvar_alpha"] = alpha_rows

    # 2E. AC 潮流安全裕度 ac_voltage_margin_pu
    ac_rows = []
    for margin in (0.0, 0.001, 0.002, 0.004):
        env_ac = build_custom_env(case="B", audit_ac_power_flow=True, ac_voltage_margin_pu=margin)
        r_sac = evaluate_annual_closed_loop(env_ac, sac_agent, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        r_kf = evaluate_annual_closed_loop(env_ac, KFRollingPolicy(env_ac.zeas), TEST_DAYS, reset_annual=True, seed=0, action_mode="physical")
        ac_rows.append({"ac_voltage_margin_pu": margin, "cvar_sac": compact_summary(r_sac), "kf_rolling": compact_summary(r_kf)})
        print(f"  [Sens AC margin={margin:.3f}] SAC cost={r_sac['summary']['mean_daily_cost']:.1f}, AC_viol={r_sac['summary']['ac_viol_pct']:.2f}%, max_diff={r_sac['summary']['ac_max_voltage_diff']:.5f}")
    out["ac_voltage_margin_pu"] = ac_rows

    # 2F. 护盾干预惩罚系数 intervention_price_lambda
    lam_rows = []
    for lam in (0.0, 0.01, 0.05, 0.20):
        env_lam = build_custom_env(case="B", intervention_price_lambda=lam)
        ag_l = sac_agent if abs(lam - 0.05) < 1e-9 else train_annual_cvar_sac(
            env_lam, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
            val_days=VAL_DAYS, seed=0, prefer_cuda=True,
        )
        res = evaluate_annual_closed_loop(env_lam, ag_l, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        s = compact_summary(res)
        lam_rows.append({"intervention_price_lambda": lam, **s})
        print(f"  [Sens lambda={lam:.2f}] mean={s['mean_daily_cost']:.1f}, shield_trig={s['shield_trig_pct']:.2f}%, inv_norm={s['mean_intervention_norm']:.2f}")
    out["intervention_price_lambda"] = lam_rows

    # 2G. 区域信念 KF 量测噪声方差 obs_noise_var (Case C)
    kf_var_rows = []
    for var_r in (0.005, 0.025, 0.10, 0.25):
        env_kr = build_custom_env(case="C", kf_obs_noise_var=var_r)
        r_sac = evaluate_annual_closed_loop(env_kr, sac_agent, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        r_kf = evaluate_annual_closed_loop(env_kr, KFRollingPolicy(env_kr.zeas), TEST_DAYS, reset_annual=True, seed=0, action_mode="physical")
        kf_var_rows.append({"kf_obs_noise_var": var_r, "cvar_sac": compact_summary(r_sac), "kf_rolling": compact_summary(r_kf)})
        print(f"  [Sens KF obs_var={var_r:.3f}] SAC={r_sac['summary']['mean_daily_cost']:.1f} | KF={r_kf['summary']['mean_daily_cost']:.1f}")
    out["kf_obs_noise_var_case_c"] = kf_var_rows

    out["runtime_s"] = float(time.perf_counter() - t0)
    out_path = OUT_DIR / "p3_s2_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 2 完成] 耗时={out['runtime_s']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
