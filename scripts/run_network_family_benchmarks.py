"""10-ZEA IEEE 33 节点全网三大家族（数学规划 / 进化启发式 / 强化学习）统一基准评测脚本。

本脚本将以下 6 个新增全网级求解器拉入与 Case C 完全一致的 10-ZEA IEEE 33 节点耦合环境、
同一训练集划分（ANNUAL_TRAIN_DAYS，严格零测试泄露）与同一三条测试轨道：
  - 数学规划家族新增：Net-MPC（33 节点电压灵敏度联立求解全网 10 区 × 3 步 HiGHS LP）
  - 进化与启发式家族新增：Network-PSO、Network-DE、Network-CMA-ES（全网拓扑感知因果策略进化）
  - 强化学习家族新增：Network-TD3、Network-PPO（全网 112 维观测 / 40 维连续动作 GPU 训练）

并自动合并 results/energy_paper/case_c.json 中已验证的 7 个方法（KF-Rolling / SSD / ARO /
G-MPC / Vanilla-SAC / Safe-RL (CVaR-SAC) / GNN-MAPPO），输出完整的 13 方法三大家族全网对标报告：
  results/energy_paper/network_families_benchmark.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _energy_common import (
    ANNUAL_FULL_365_DAYS,
    ANNUAL_TRAIN_DAYS,
    ANNUAL_UNSEEN_TEST_DAYS,
    CKPT_DIR,
    NATIVE_TEST_DAYS,
    RESULTS_DIR,
    ensure_output_dirs,
)
from v2g.annual import (
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    CentralizedPPOAgent,
    CentralizedTD3Agent,
    DayAheadEnvelopeConfig,
    NetworkCoupledMPCPolicy,
    NetworkEATrainConfig,
    NetworkPPOTrainConfig,
    NetworkTD3TrainConfig,
    evaluate_multi_day_closed_loop,
    load_annual_dataset,
    train_network_ea_policy,
    train_network_ppo,
    train_network_td3,
)


def _make_full_network_env(dataset, seed: int = 42) -> AnnualCoupledZEAEnv:
    """构建标准 10-ZEA IEEE 33 节点健康感知全网闭环环境。"""
    return AnnualCoupledZEAEnv(
        dataset,
        AnnualCoupledEnvConfig(use_health_twin=True, use_safety_shield=True, allow_v2g=True, seed=seed),
        DayAheadEnvelopeConfig(
            cvar_alpha=0.90, use_coupled_envelope=True, use_cvar=True, use_health_twin=True, allow_v2g=True, seed=seed
        ),
    )


def _eval_three_tracks(dataset, policy) -> dict:
    """在全年 365 天、106 天未见四季、37 天原生实测三条轨道上完成闭环评估。"""
    res_365 = evaluate_multi_day_closed_loop(
        _make_full_network_env(dataset, 42), policy, ANNUAL_FULL_365_DAYS, seed=42, show_progress=True
    )
    res_106 = evaluate_multi_day_closed_loop(_make_full_network_env(dataset, 42), policy, ANNUAL_UNSEEN_TEST_DAYS, seed=42)
    res_37 = evaluate_multi_day_closed_loop(_make_full_network_env(dataset, 42), policy, NATIVE_TEST_DAYS, seed=42)
    return {
        "full_365d": res_365["summary"],
        "unseen_106d": res_106["summary"],
        "native_37d": res_37["summary"],
    }


def run_network_family_benchmarks(seeds=(0, 1)):
    """运行 10-ZEA 33 节点全网三大家族新增算法并汇总 13 方法总表。"""
    ensure_output_dirs()
    t_total = time.perf_counter()
    dataset = load_annual_dataset(n_zones=10)
    results = {}

    # 1. 数学规划家族：全网联立电压约束 Net-MPC（H=3）
    print("[1/6] 运行全网联立数学规划 Net-MPC (10-ZEA × 33-bus × H=3)...", flush=True)
    t0 = time.perf_counter()
    net_mpc_tracks = _eval_three_tracks(dataset, NetworkCoupledMPCPolicy(horizon_slots=3))
    results["Net-MPC"] = {
        "family": "数学规划",
        "train_time_s": 0.0,
        "eval_wall_s": round(time.perf_counter() - t0, 2),
        **net_mpc_tracks,
    }
    print(
        f"  Net-MPC | 365d={net_mpc_tracks['full_365d']['mean_daily_cost']:.1f} CNY/d | "
        f"CVaR90={net_mpc_tracks['full_365d']['cvar90_daily_cost']:.1f} | "
        f"Viol={net_mpc_tracks['full_365d']['feeder_viol_pct']:.2f}% | "
        f"ms={net_mpc_tracks['full_365d']['online_ms_per_slot_mean']:.2f}",
        flush=True,
    )

    # 2. 进化与启发式家族：Network-PSO / Network-DE / Network-CMA-ES
    for step_i, ea_name in enumerate(("PSO", "DE", "CMA-ES"), start=2):
        print(f"[{step_i}/6] 训练并评估全网进化策略 Network-{ea_name} (10-ZEA × 33-bus)...", flush=True)
        seed_tracks = []
        train_times = []
        best_thetas = []
        for s in seeds:
            env_tr = _make_full_network_env(dataset, seed=300 + s)
            pol = train_network_ea_policy(
                env_tr,
                ANNUAL_TRAIN_DAYS,
                cfg=NetworkEATrainConfig(
                    method=ea_name,
                    pop_size=14,
                    n_generations=15,
                    eval_days_per_cand=8,
                    cvar_weight=0.20,
                    seed=s,
                ),
            )
            train_times.append(pol.train_time_s)
            best_thetas.append(pol.theta.tolist())
            seed_tracks.append(_eval_three_tracks(dataset, pol))

        agg = {"family": "进化与启发式", "train_time_s": float(np.mean(train_times)), "best_theta_seed0": best_thetas[0]}
        for tr_key in ("full_365d", "unseen_106d", "native_37d"):
            agg[tr_key] = {
                k: float(np.mean([st[tr_key][k] for st in seed_tracks]))
                for k in seed_tracks[0][tr_key]
            }
        results[f"Network-{ea_name}"] = agg
        print(
            f"  Network-{ea_name:6s} | 365d={agg['full_365d']['mean_daily_cost']:.1f} CNY/d | "
            f"CVaR90={agg['full_365d']['cvar90_daily_cost']:.1f} | "
            f"Viol={agg['full_365d']['feeder_viol_pct']:.2f}% | "
            f"ms={agg['full_365d']['online_ms_per_slot_mean']:.2f} | train={agg['train_time_s']:.1f}s",
            flush=True,
        )

    # 3. 强化学习家族：Network-TD3（GPU）
    print("[5/6] 训练并评估全网集中式强化学习 Network-TD3 (10-ZEA × 33-bus, GPU)...", flush=True)
    td3_tracks = []
    td3_times = []
    for s in seeds:
        ckpt = CKPT_DIR / f"network_td3_z10_seed{s}.pt"
        if ckpt.exists():
            agent = CentralizedTD3Agent.load(str(ckpt))
        else:
            env_tr = _make_full_network_env(dataset, seed=400 + s)
            agent = train_network_td3(
                env_tr,
                ANNUAL_TRAIN_DAYS,
                cfg=NetworkTD3TrainConfig(n_episodes=200, seed=s),
            )
            agent.save(str(ckpt))
        td3_times.append(agent.train_time_s)
        td3_tracks.append(_eval_three_tracks(dataset, agent))
    agg_td3 = {"family": "强化学习", "train_time_s": float(np.mean(td3_times))}
    for tr_key in ("full_365d", "unseen_106d", "native_37d"):
        agg_td3[tr_key] = {k: float(np.mean([st[tr_key][k] for st in td3_tracks])) for k in td3_tracks[0][tr_key]}
    results["Network-TD3"] = agg_td3
    print(
        f"  Network-TD3    | 365d={agg_td3['full_365d']['mean_daily_cost']:.1f} CNY/d | "
        f"CVaR90={agg_td3['full_365d']['cvar90_daily_cost']:.1f} | "
        f"Viol={agg_td3['full_365d']['feeder_viol_pct']:.2f}% | "
        f"ms={agg_td3['full_365d']['online_ms_per_slot_mean']:.2f} | train={agg_td3['train_time_s']:.1f}s",
        flush=True,
    )

    # 4. 强化学习家族：Network-PPO（GPU）
    print("[6/6] 训练并评估全网集中式强化学习 Network-PPO (10-ZEA × 33-bus, GPU)...", flush=True)
    ppo_tracks = []
    ppo_times = []
    for s in seeds:
        ckpt = CKPT_DIR / f"network_ppo_z10_seed{s}.pt"
        if ckpt.exists():
            agent = CentralizedPPOAgent.load(str(ckpt))
        else:
            env_tr = _make_full_network_env(dataset, seed=500 + s)
            agent = train_network_ppo(
                env_tr,
                ANNUAL_TRAIN_DAYS,
                cfg=NetworkPPOTrainConfig(n_updates=50, episodes_per_update=6, seed=s),
            )
            agent.save(str(ckpt))
        ppo_times.append(agent.train_time_s)
        ppo_tracks.append(_eval_three_tracks(dataset, agent))
    agg_ppo = {"family": "强化学习", "train_time_s": float(np.mean(ppo_times))}
    for tr_key in ("full_365d", "unseen_106d", "native_37d"):
        agg_ppo[tr_key] = {k: float(np.mean([st[tr_key][k] for st in ppo_tracks])) for k in ppo_tracks[0][tr_key]}
    results["Network-PPO"] = agg_ppo
    print(
        f"  Network-PPO    | 365d={agg_ppo['full_365d']['mean_daily_cost']:.1f} CNY/d | "
        f"CVaR90={agg_ppo['full_365d']['cvar90_daily_cost']:.1f} | "
        f"Viol={agg_ppo['full_365d']['feeder_viol_pct']:.2f}% | "
        f"ms={agg_ppo['full_365d']['online_ms_per_slot_mean']:.2f} | train={agg_ppo['train_time_s']:.1f}s",
        flush=True,
    )

    # 合并 Case C 已验证的 7 个全网方法，形成 13 方法三大家族完整对标表
    case_c_path = RESULTS_DIR / "case_c.json"
    merged_all = dict(results)
    if case_c_path.exists():
        cc = json.loads(case_c_path.read_text(encoding="utf-8"))
        family_map = {
            "AE-Kalman": ("KF-Rolling", "数学规划/控制"),
            "SSD": ("SSD", "数学规划"),
            "ARO": ("ARO", "数学规划"),
            "G-MPC": ("G-MPC", "数学规划"),
            "Vanilla-SAC": ("Vanilla-SAC", "强化学习"),
            "Safe-RL": ("Safe-RL (CVaR-SAC)", "强化学习"),
            "GNN-MAPPO": ("GNN-MAPPO", "强化学习"),
        }
        for raw_key, (display_name, fam) in family_map.items():
            if raw_key in cc["full_365d"]:
                merged_all[display_name] = {
                    "family": fam,
                    "full_365d": cc["full_365d"][raw_key],
                    "unseen_106d": cc["unseen_106d"][raw_key],
                    "native_37d": cc["native_ae_37d"][raw_key],
                }

    out_path = RESULTS_DIR / "network_families_benchmark.json"
    out_path.write_text(
        json.dumps(
            {
                "n_zones": 10,
                "feeder": "20 kV reinforced IEEE 33-bus",
                "seeds": list(seeds),
                "total_wall_s": round(time.perf_counter() - t_total, 2),
                "methods": merged_all,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n=== 10-ZEA IEEE 33-bus 全网三大家族 13 方法总表（已落盘 {out_path}） ===")
    ordered = sorted(merged_all.items(), key=lambda kv: kv[1]["full_365d"]["mean_daily_cost"])
    for name, item in ordered:
        s365 = item["full_365d"]
        s106 = item["unseen_106d"]
        s37 = item["native_37d"]
        print(
            f"  {name:20s} [{item['family']:6s}] | 365d={s365['mean_daily_cost']:8.1f} | "
            f"CVaR90={s365['cvar90_daily_cost']:8.1f} | 106d={s106['mean_daily_cost']:8.1f} | "
            f"37d={s37['mean_daily_cost']:8.1f} | Viol={s365['feeder_viol_pct']:4.2f}% | ms={s365['online_ms_per_slot_mean']:5.2f}"
        )


if __name__ == "__main__":
    run_network_family_benchmarks()
