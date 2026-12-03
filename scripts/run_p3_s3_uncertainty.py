"""P3 阶段 3：端到端不确定性量化与传播分析 (P1 噪声/丢包误差 -> P2 共形裕度收缩 -> P3 成本与 16 分位 Critic 不确定度校准)。

输出至 results/p3_dispatch/p3_s3_uncertainty.json。
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from p3_deep_common import (
    OUT_DIR,
    TEST_DAYS,
    build_custom_env,
    load_or_train_gnn_seed0,
    load_or_train_sac_seed0,
)
from v2g.problem.dispatch import AnnualCoupledDispatchEnv
from v2g.solvers.dispatch import KFRollingPolicy


def _rollout_with_uq_diagnostics(
    env: AnnualCoupledDispatchEnv,
    policy: Any,
    days: Sequence[int],
    *,
    seed: int = 0,
    action_mode: str = "rl_norm",
    collect_quantiles: bool = False,
) -> Dict[str, Any]:
    """闭环不确定性审计（只读统计 P1/P2 误差与分位离散度，策略仍严格消费因果 Observation）。"""
    env.reset_annual(start_day_idx=int(days[0]), init_soh=0.97, seed=seed)
    daily_costs: List[float] = []
    daily_q_iqr: List[float] = []
    daily_q_q10_q90: List[float] = []
    daily_critic_epistemic_std: List[float] = []
    daily_cvar_pred: List[float] = []
    flex_widths_kw: List[float] = []
    soh_abs_errs: List[float] = []
    soc_abs_errs: List[float] = []
    viols = 0
    steps = 0

    for d in days:
        obs = env.reset_day(int(d))
        d_cost = 0.0
        done = False
        first_step = True
        while not done:
            flex_widths_kw.append(float(np.mean(obs.battery_flex.hi_kw - obs.battery_flex.lo_kw)))
            if first_step and collect_quantiles and hasattr(policy, "critics") and policy.critics is not None:
                c1, c2 = policy.critics
                policy.actor.eval(); c1.eval(); c2.eval()
                with torch.no_grad():
                    o_t = torch.as_tensor(policy.norm.normalize(obs.global_vec), device=policy.device).unsqueeze(0)
                    a_t, _ = policy.actor.sample(o_t, deterministic=True)
                    q1 = c1(o_t, a_t).squeeze(0).cpu().numpy()
                    q2 = c2(o_t, a_t).squeeze(0).cpu().numpy()
                q_min = np.minimum(q1, q2)
                daily_q_q10_q90.append(float(np.quantile(q_min, 0.90) - np.quantile(q_min, 0.10)))
                daily_q_iqr.append(float(np.quantile(q_min, 0.75) - np.quantile(q_min, 0.25)))
                daily_critic_epistemic_std.append(float(np.mean(np.abs(q1 - q2))))
                daily_cvar_pred.append(float(np.mean(np.sort(q_min)[:4])))
                first_step = False

            act = policy.act(obs)
            obs, _r, done, _, info = env.step_rl_action(act) if action_mode == "rl_norm" else env.step_physical_setpoints(act)
            d_cost += float(info["total_cost"])
            soh_abs_errs.append(abs(float(np.mean(obs.battery_est.soh_est)) - float(info["soh_mean_true"])))
            soc_abs_errs.append(abs(float(np.mean(obs.battery_est.soc_est)) - float(info["soc_mean_true"])))
            viols += int(bool(info["feeder_violation"]))
            steps += 1
        daily_costs.append(d_cost)

    c_arr = np.asarray(daily_costs, dtype=np.float64)
    tail_k = max(1, int(np.ceil(0.10 * len(c_arr))))
    out: Dict[str, Any] = {
        "mean_daily_cost": float(c_arr.mean()),
        "std_daily_cost": float(c_arr.std()),
        "cvar90_daily_cost": float(np.mean(np.sort(c_arr)[-tail_k:])),
        "feeder_viol_pct": 100.0 * float(viols) / float(max(1, steps)),
        "p1_soh_mae_pct": 100.0 * float(np.mean(soh_abs_errs)),
        "p1_soc_mae_pct": 100.0 * float(np.mean(soc_abs_errs)),
        "p2_mean_flex_width_kw": float(np.mean(flex_widths_kw)),
    }
    if collect_quantiles and daily_q_q10_q90:
        q_spread = np.asarray(daily_q_q10_q90, dtype=np.float64)
        ep_std = np.asarray(daily_critic_epistemic_std, dtype=np.float64)
        cvar_p = np.asarray(daily_cvar_pred, dtype=np.float64)
        top10_mask = c_arr >= np.quantile(c_arr, 0.90)
        corr_cost_spread = float(np.corrcoef(c_arr, q_spread)[0, 1]) if np.std(q_spread) > 1e-12 else 0.0
        corr_cost_cvar_pred = float(np.corrcoef(c_arr, -cvar_p)[0, 1]) if np.std(cvar_p) > 1e-12 else 0.0
        out["quantile_uq"] = {
            "mean_q90_minus_q10_scaled": float(q_spread.mean()),
            "mean_q75_minus_q25_scaled": float(np.mean(daily_q_iqr)),
            "mean_twin_critic_epistemic_gap": float(ep_std.mean()),
            "normal_days_q_spread": float(q_spread[~top10_mask].mean()),
            "tail10_days_q_spread": float(q_spread[top10_mask].mean()),
            "corr_realized_cost_vs_q_spread": corr_cost_spread,
            "corr_realized_cost_vs_neg_cvar_pred": corr_cost_cvar_pred,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== [Stage 3/4] 端到端不确定性量化与传播分析 (P1->P2->P3 + Quantile Critic) ===")

    sac_agent = load_or_train_sac_seed0()
    gnn_agent = load_or_train_gnn_seed0()

    # 3A. 噪声倍率 & 丢包率多尺度传播（3 部署种子）
    stress_levels = [
        ("ZeroNoise", 0.0, 0.00),
        ("Nominal(CaseB)", 1.0, 0.00),
        ("Stress(CaseC)", 1.8, 0.15),
        ("Severe(3x/25%)", 3.0, 0.25),
        ("Extreme(4x/35%)", 4.0, 0.35),
    ]
    stress_rows = []
    for label, n_sc, p_dr in stress_levels:
        env_u = build_custom_env(case="B", obs_noise_scale=n_sc, packet_drop_rate=p_dr)
        kf_pol = KFRollingPolicy(env_u.zeas)
        sac_s, gnn_s, kf_s = [], [], []
        for s in (0, 1, 2):
            sac_s.append(_rollout_with_uq_diagnostics(env_u, sac_agent, TEST_DAYS, seed=s, action_mode="rl_norm"))
            gnn_s.append(_rollout_with_uq_diagnostics(env_u, gnn_agent, TEST_DAYS, seed=s, action_mode="rl_norm"))
            kf_s.append(_rollout_with_uq_diagnostics(env_u, kf_pol, TEST_DAYS, seed=s, action_mode="physical"))

        def _agg(lst: List[Dict[str, Any]]) -> Dict[str, float]:
            return {
                "cost_mean": float(np.mean([x["mean_daily_cost"] for x in lst])),
                "cost_seed_std": float(np.std([x["mean_daily_cost"] for x in lst])),
                "cvar90_mean": float(np.mean([x["cvar90_daily_cost"] for x in lst])),
                "viol_pct": float(np.max([x["feeder_viol_pct"] for x in lst])),
                "p1_soh_mae_pct": float(np.mean([x["p1_soh_mae_pct"] for x in lst])),
                "p1_soc_mae_pct": float(np.mean([x["p1_soc_mae_pct"] for x in lst])),
                "p2_mean_flex_width_kw": float(np.mean([x["p2_mean_flex_width_kw"] for x in lst])),
            }

        row = {
            "regime": label, "obs_noise_scale": n_sc, "packet_drop_rate": p_dr,
            "cvar_sac": _agg(sac_s), "gnn_mappo": _agg(gnn_s), "kf_rolling": _agg(kf_s),
        }
        stress_rows.append(row)
        print(
            f"  [UQ {label:16s}] P1_SOC_MAE={row['cvar_sac']['p1_soc_mae_pct']:.3f}%, "
            f"P2_Flex={row['cvar_sac']['p2_mean_flex_width_kw']:.1f}kW | "
            f"SAC={row['cvar_sac']['cost_mean']:.1f}±{row['cvar_sac']['cost_seed_std']:.1f} | "
            f"KF={row['kf_rolling']['cost_mean']:.1f}, viol={row['cvar_sac']['viol_pct']:.2f}%"
        )

    # 3B. P1 -> P2 共形 SOH 不确定半径 init_unc 传播
    conformal_rows = []
    for unc in (0.00, 0.015, 0.03, 0.05, 0.08):
        env_c = build_custom_env(case="B", observer_init_unc=unc)
        diag_sac = _rollout_with_uq_diagnostics(env_c, sac_agent, TEST_DAYS, seed=0, action_mode="rl_norm")
        diag_kf = _rollout_with_uq_diagnostics(env_c, KFRollingPolicy(env_c.zeas), TEST_DAYS, seed=0, action_mode="physical")
        conformal_rows.append({"soh_conformal_unc": unc, "cvar_sac": diag_sac, "kf_rolling": diag_kf})
        print(f"  [Conformal delta_SOH={unc:.3f}] P2_FlexWidth={diag_sac['p2_mean_flex_width_kw']:.1f}kW | SAC={diag_sac['mean_daily_cost']:.1f}, CVaR90={diag_sac['cvar90_daily_cost']:.1f}")

    # 3C. 16 分位 Critic 不确定度校准分析
    env_b = build_custom_env(case="B", seed=0)
    critic_uq = _rollout_with_uq_diagnostics(env_b, sac_agent, TEST_DAYS, seed=0, action_mode="rl_norm", collect_quantiles=True)
    print(f"  [Quantile Critic UQ 106d] {critic_uq.get('quantile_uq', {})}")

    payload = {
        "noise_and_packet_drop_propagation": stress_rows,
        "conformal_soh_uncertainty_propagation": conformal_rows,
        "quantile_critic_uncertainty": critic_uq.get("quantile_uq", {}),
        "runtime_s": float(time.perf_counter() - t0),
    }
    out_path = OUT_DIR / "p3_s3_uncertainty.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 3 完成] 耗时={payload['runtime_s']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
