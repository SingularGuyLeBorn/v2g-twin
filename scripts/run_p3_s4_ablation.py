"""P3 阶段 4：核心组件逐一消融实验 (Unseen 106d, Case B)。

独立验证 9 组消融（CVaR 尾部、Anchor 正则、Warm-Start、a_exec 回放、Kalman 信念、健康孪生、安全护盾、V2G 馈电），
输出至 results/p3_dispatch/p3_s4_ablation.json。
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from p3_deep_common import (
    OUT_DIR,
    TEST_DAYS,
    TRAIN_DAYS,
    VAL_DAYS,
    build_custom_env,
    compact_summary,
    load_or_train_risk_neutral_sac,
    load_or_train_sac_seed0,
)
from v2g.runtime import evaluate_annual_closed_loop
from v2g.solvers.dispatch import train_annual_cvar_sac
from v2g.solvers.flexibility import DayAheadEnvelopeConfig


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== [Stage 4/4] 核心组件消融实验 (Unseen 106d, Case B) ===")

    env_full = build_custom_env(case="B", seed=0)
    sac_agent = load_or_train_sac_seed0()
    rn_agent = load_or_train_risk_neutral_sac()
    rows: List[Dict[str, Any]] = []

    def _record(label: str, desc: str, res: Dict[str, Any]) -> None:
        s = compact_summary(res)
        rows.append({"variant": label, "description": desc, **s})
        print(
            f"  [{label:28s}] mean={s['mean_daily_cost']:9.1f}, CVaR90={s['cvar90_daily_cost']:9.1f}, "
            f"viol={s['feeder_viol_pct']:.2f}%, deg={s['mean_deg_cost']:7.1f}, ev_un={s['mean_ev_unserved_kwh']:6.1f}"
        )

    _record(
        "Full Proposed", "完整方案 (CVaR-SAC+KF+Twin+Shield+a_exec+Anchor)",
        evaluate_annual_closed_loop(env_full, sac_agent, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )
    _record(
        "w/o CVaR Tail Risk", "去除下尾 25% CVaR 风险权重 (risk_weight=0.0)",
        evaluate_annual_closed_loop(env_full, rn_agent, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    ag_no_anc = train_annual_cvar_sac(
        env_full, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
        use_anchor_loss=False, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    _record(
        "w/o Stage-2 Anchor Loss", "去除 Stage-2 策略锚定正则 (保留预热)",
        evaluate_annual_closed_loop(env_full, ag_no_anc, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    ag_scratch = train_annual_cvar_sac(
        env_full, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=False,
        use_anchor_loss=False, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    _record(
        "w/o Warm-Start & Anchor", "去除因果信念暖启动与锚定 (纯冷启动)",
        evaluate_annual_closed_loop(env_full, ag_scratch, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    ag_araw = train_annual_cvar_sac(
        env_full, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
        use_exec_action_replay=False, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    _record(
        "w/o a_exec Replay", "Critic 回放未映射动作 a_raw (传统无护盾对齐)",
        evaluate_annual_closed_loop(env_full, ag_araw, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    env_nokf = build_custom_env(case="B", use_belief_kf=False, observer_soc_gain=0.0)
    ag_nokf = train_annual_cvar_sac(
        env_nokf, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
        val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    _record(
        "w/o Kalman Belief & EKF", "去除 ZEA 卡尔曼信念滤波与端压闭环校正",
        evaluate_annual_closed_loop(env_nokf, ag_nokf, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    env_notwin = build_custom_env(case="B", use_health_twin=False, da_cfg=DayAheadEnvelopeConfig(use_health_twin=False))
    ag_notwin = train_annual_cvar_sac(
        env_notwin, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
        val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    _record(
        "w/o Health-Thermal Twin", "去除电池电热健康孪生降额与共形收缩",
        evaluate_annual_closed_loop(env_notwin, ag_notwin, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    env_noshield = build_custom_env(case="B", use_safety_shield=False)
    ag_noshield = train_annual_cvar_sac(
        env_noshield, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
        val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    _record(
        "w/o Two-Stage Shield", "去除两级安全护盾投影 (直接物理裁剪执行)",
        evaluate_annual_closed_loop(env_noshield, ag_noshield, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    env_nov2g = build_custom_env(case="B", allow_v2g=False, da_cfg=DayAheadEnvelopeConfig(allow_v2g=False))
    ag_nov2g = train_annual_cvar_sac(
        env_nov2g, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
        val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    _record(
        "w/o V2G Feedback", "禁用受控 V2G 反向馈电 (退化为单向充电)",
        evaluate_annual_closed_loop(env_nov2g, ag_nov2g, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm"),
    )

    base_cost = rows[0]["mean_daily_cost"]
    base_cvar = rows[0]["cvar90_daily_cost"]
    for row in rows:
        row["delta_cost_vs_full"] = float(row["mean_daily_cost"] - base_cost)
        row["delta_cvar90_vs_full"] = float(row["cvar90_daily_cost"] - base_cvar)

    payload = {"ablation_study": rows, "runtime_s": float(time.perf_counter() - t0)}
    out_path = OUT_DIR / "p3_s4_ablation.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 4 完成] 耗时={payload['runtime_s']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
