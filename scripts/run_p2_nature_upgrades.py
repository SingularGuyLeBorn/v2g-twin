"""P2 Nature 论文双项升级闭环消融验证：
1. Nature Communications 2024 改进：IEC 61851 最小 6A 电流门槛 (p_min_charge_kw) 与暂停唤醒失效率 (wake_fail_prob)；
2. Nature Energy 2025 改进：高 SOC 日历老化释放红利修正 (calendar_aware_cdeg_weight) 在 106 天闭环调度中的实测效果。

输出：results/p2_flexibility/p2_nature_upgrades.json。
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from p3_deep_common import (
    TEST_DAYS,
    build_custom_env,
    compact_summary,
    load_or_train_gnn_seed0,
    load_or_train_sac_seed0,
)
from v2g.core.paths import RESULTS_DIR
from v2g.runtime import evaluate_annual_closed_loop
from v2g.solvers.dispatch import AdaptiveRobustPolicy, KFRollingPolicy


OUT_DIR = RESULTS_DIR / "p2_flexibility"


def _flex_stats(env: Any) -> Dict[str, float]:
    env.reset_annual(start_day_idx=TEST_DAYS[0], init_soh=0.97, seed=0)
    obs = env.reset_day(TEST_DAYS[0])
    box = obs.battery_flex
    return {
        "mean_flex_width_kw": float(np.mean(box.hi_kw - box.lo_kw)),
        "mean_lo_kw": float(np.mean(box.lo_kw)),
        "mean_hi_kw": float(np.mean(box.hi_kw)),
        "mean_c_deg": float(np.mean(box.c_deg)),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== [P2 Nature Upgrades] 最小电流/唤醒失效约束 + 高 SOC 日历老化修正验证 ===")

    sac_ag = load_or_train_sac_seed0()
    gnn_ag = load_or_train_gnn_seed0()

    # 1. Nature Communications 2024: V1G (allow_v2g=False) & V2G (allow_v2g=True) 下最小电流与唤醒失效率对 P2/P3 的影响
    protocol_rows: List[Dict[str, Any]] = []
    for label, allow_v2g, p_min, w_fail in [
        ("Ideal-V1G(0A/0%)", False, 0.0, 0.0),
        ("IEC61851-V1G(6A-1ph/10%fail)", False, 1.38, 0.10),
        ("IEC61851-V1G(6A-3ph/20%fail)", False, 4.14, 0.20),
        ("Ideal-V2G(0A/0%)", True, 0.0, 0.0),
        ("IEC61851-V2G(6A-1ph/10%fail)", True, 1.38, 0.10),
        ("IEC61851-V2G(6A-3ph/20%fail)", True, 4.14, 0.20),
    ]:
        env = build_custom_env(
            case="B",
            seed=0,
            allow_v2g=allow_v2g,
            p_min_charge_kw=p_min,
            wake_fail_prob=w_fail,
            ac_voltage_margin_pu=0.002,
            audit_ac_power_flow=False,
        )
        fs = _flex_stats(env)
        kf_pol = KFRollingPolicy(env.zeas)
        aro_pol = AdaptiveRobustPolicy(env.zeas)
        r_sac = compact_summary(evaluate_annual_closed_loop(env, sac_ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))
        r_gnn = compact_summary(evaluate_annual_closed_loop(env, gnn_ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))
        r_aro = compact_summary(evaluate_annual_closed_loop(env, aro_pol, TEST_DAYS, reset_annual=True, seed=0, action_mode="physical"))
        r_kf = compact_summary(evaluate_annual_closed_loop(env, kf_pol, TEST_DAYS, reset_annual=True, seed=0, action_mode="physical"))
        protocol_rows.append({
            "scenario": label,
            "allow_v2g": allow_v2g,
            "p_min_charge_kw": p_min,
            "wake_fail_prob": w_fail,
            **fs,
            "CVaR-SAC": r_sac,
            "GNN-MAPPO": r_gnn,
            "ARO": r_aro,
            "KF-Rolling": r_kf,
        })
        print(
            f"  [{label:30s}] flex_w={fs['mean_flex_width_kw']:.1f} kW | "
            f"SAC={r_sac['mean_daily_cost']:.1f}, GNN={r_gnn['mean_daily_cost']:.1f}, "
            f"ARO={r_aro['mean_daily_cost']:.1f}, viol={r_sac['feeder_viol_pct']:.2f}%"
        )

    # 2. Nature Energy 2025: 高 SOC 日历老化修正权重对 106 天闭环经济性与真实电池衰退的影响
    calendar_rows: List[Dict[str, Any]] = []
    for cw in [0.0, 0.5, 1.0, 2.0]:
        env = build_custom_env(
            case="B",
            seed=0,
            allow_v2g=True,
            calendar_aware_cdeg_weight=cw,
            ac_voltage_margin_pu=0.002,
            audit_ac_power_flow=False,
        )
        fs = _flex_stats(env)
        kf_pol = KFRollingPolicy(env.zeas)
        aro_pol = AdaptiveRobustPolicy(env.zeas)
        r_sac = compact_summary(evaluate_annual_closed_loop(env, sac_ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"))
        r_aro = compact_summary(evaluate_annual_closed_loop(env, aro_pol, TEST_DAYS, reset_annual=True, seed=0, action_mode="physical"))
        r_kf = compact_summary(evaluate_annual_closed_loop(env, kf_pol, TEST_DAYS, reset_annual=True, seed=0, action_mode="physical"))
        calendar_rows.append({
            "calendar_aware_cdeg_weight": cw,
            **fs,
            "CVaR-SAC": r_sac,
            "ARO": r_aro,
            "KF-Rolling": r_kf,
        })
        print(
            f"  [CalWeight={cw:.1f}] c_deg={fs['mean_c_deg']:.4f} | "
            f"SAC={r_sac['mean_daily_cost']:.1f} (fade={r_sac['cum_soh_fade_pt']:.3f} pt), "
            f"ARO={r_aro['mean_daily_cost']:.1f}, KF={r_kf['mean_daily_cost']:.1f}"
        )

    payload = {
        "natcomm2024_protocol_ablation": protocol_rows,
        "natenergy2025_calendar_cdeg_ablation": calendar_rows,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    out_path = OUT_DIR / "p2_nature_upgrades.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_path} ({payload['runtime_s']}s)")


if __name__ == "__main__":
    main()
