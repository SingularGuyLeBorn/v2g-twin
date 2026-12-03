"""P3 阶段 1：随机种子双维分析（训练种子 0..4 + 部署随机种子 0..9 on Case B / Case C）。

输出至 results/p3_dispatch/p3_s1_seeds.json，并缓存 seed=0 完整模型检查点供后续阶段直接复用。
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import numpy as np

from p3_deep_common import (
    CKPT_DIR,
    GNN_SEED0_CKPT,
    OUT_DIR,
    SAC_SEED0_CKPT,
    TEST_DAYS,
    TRAIN_DAYS,
    VAL_DAYS,
    build_custom_env,
    compact_summary,
)
from v2g.runtime import evaluate_annual_closed_loop
from v2g.solvers.dispatch import (
    AdaptiveRobustPolicy,
    AnnualCVaRSACAgent,
    AnnualGNNMAPPOAgent,
    KFRollingPolicy,
    train_annual_cvar_sac,
    train_annual_gnn_mappo,
    train_annual_ppo,
)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== [Stage 1/4] 随机种子双维分析 (Training Seeds 0..4 + Deployment Seeds 0..9) ===")

    env_b = build_custom_env(case="B", seed=0)
    train_seeds = [0, 1, 2, 3, 4]
    train_seed_results: Dict[str, Any] = {}

    sac_seed0: Optional[AnnualCVaRSACAgent] = None
    sac_runs: List[Dict[str, Any]] = []
    for s in train_seeds:
        ag = train_annual_cvar_sac(
            env_b, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
            val_days=VAL_DAYS, seed=s, prefer_cuda=True,
        )
        res = evaluate_annual_closed_loop(env_b, ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        row = {"seed": s, **compact_summary(res), "train_time_s": float(ag.train_time_s)}
        sac_runs.append(row)
        if s == 0:
            sac_seed0 = ag
            ag.save(str(SAC_SEED0_CKPT))
        print(f"  [Train Seed {s}] CVaR-SAC : mean={row['mean_daily_cost']:.1f}, cvar90={row['cvar90_daily_cost']:.1f}, viol={row['feeder_viol_pct']:.2f}%")

    ppo_runs: List[Dict[str, Any]] = []
    for s in train_seeds:
        ag = train_annual_ppo(
            env_b, TRAIN_DAYS, n_updates=12, episodes_per_update=4, val_days=VAL_DAYS, seed=s, prefer_cuda=True,
        )
        res = evaluate_annual_closed_loop(env_b, ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        row = {"seed": s, **compact_summary(res)}
        ppo_runs.append(row)
        print(f"  [Train Seed {s}] PPO      : mean={row['mean_daily_cost']:.1f}, cvar90={row['cvar90_daily_cost']:.1f}")

    gnn_seed0: Optional[AnnualGNNMAPPOAgent] = None
    gnn_runs: List[Dict[str, Any]] = []
    for s in train_seeds:
        ag = train_annual_gnn_mappo(
            env_b, TRAIN_DAYS, n_updates=14, episodes_per_update=4, seed=s, prefer_cuda=True,
        )
        res = evaluate_annual_closed_loop(env_b, ag, TEST_DAYS, reset_annual=True, seed=0, action_mode="rl_norm")
        row = {"seed": s, **compact_summary(res), "train_time_s": float(ag.train_time_s)}
        gnn_runs.append(row)
        if s == 0:
            gnn_seed0 = ag
            ag.save(str(GNN_SEED0_CKPT))
        print(f"  [Train Seed {s}] GNN-MAPPO: mean={row['mean_daily_cost']:.1f}, cvar90={row['cvar90_daily_cost']:.1f}")

    for name, runs in [("CVaR-SAC", sac_runs), ("Centralized-PPO", ppo_runs), ("GNN-MAPPO", gnn_runs)]:
        c_arr = np.array([r["mean_daily_cost"] for r in runs])
        v_arr = np.array([r["cvar90_daily_cost"] for r in runs])
        train_seed_results[name] = {
            "seeds": train_seeds,
            "runs": runs,
            "cost_mean": float(c_arr.mean()),
            "cost_std": float(c_arr.std()),
            "cost_min": float(c_arr.min()),
            "cost_max": float(c_arr.max()),
            "cvar90_mean": float(v_arr.mean()),
            "cvar90_std": float(v_arr.std()),
        }

    assert sac_seed0 is not None and gnn_seed0 is not None

    deploy_seeds = list(range(10))
    deploy_seed_results: Dict[str, Any] = {}
    for case_name in ("B", "C"):
        env_case = build_custom_env(case=case_name, seed=0)
        kf_pol = KFRollingPolicy(env_case.zeas)
        aro_pol = AdaptiveRobustPolicy(env_case.zeas)
        case_dict: Dict[str, Any] = {}
        for pol_name, pol, mode in [
            ("CVaR-SAC", sac_seed0, "rl_norm"),
            ("GNN-MAPPO", gnn_seed0, "rl_norm"),
            ("ARO", aro_pol, "physical"),
            ("KF-Rolling", kf_pol, "physical"),
        ]:
            d_runs = []
            for ds_idx in deploy_seeds:
                res = evaluate_annual_closed_loop(env_case, pol, TEST_DAYS, reset_annual=True, seed=ds_idx, action_mode=mode)
                d_runs.append({"deploy_seed": ds_idx, **compact_summary(res)})
            c_arr = np.array([r["mean_daily_cost"] for r in d_runs])
            v_arr = np.array([r["cvar90_daily_cost"] for r in d_runs])
            case_dict[pol_name] = {
                "deploy_seeds": deploy_seeds,
                "runs": d_runs,
                "cost_mean": float(c_arr.mean()),
                "cost_std": float(c_arr.std()),
                "cost_span": float(c_arr.max() - c_arr.min()),
                "cvar90_mean": float(v_arr.mean()),
                "cvar90_std": float(v_arr.std()),
                "max_viol_pct": float(max(r["feeder_viol_pct"] for r in d_runs)),
            }
            print(f"  [Deploy Case {case_name} | 10 Seeds] {pol_name:12s}: mean={c_arr.mean():.1f} ± {c_arr.std():.1f} (span={c_arr.max()-c_arr.min():.1f}), CVaR90={v_arr.mean():.1f} ± {v_arr.std():.1f}")
        deploy_seed_results[f"Case_{case_name}"] = case_dict

    payload = {
        "training_seeds": train_seed_results,
        "deployment_seeds": deploy_seed_results,
        "runtime_s": float(time.perf_counter() - t0),
    }
    out_path = OUT_DIR / "p3_s1_seeds.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 1 完成] 耗时={payload['runtime_s']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
