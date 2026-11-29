"""离线运行入口：跑一天 96 步，写出摘要、逐步 CSV 和一张图。"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .problem.env import OBS_DIM, V2GEnv  # noqa: E402
from .problem.rollout import run_episode  # noqa: E402
from .algorithms.policy import CEMPolicy, RuleBasedPolicy  # noqa: E402
from .algorithms.cem import train_cem  # noqa: E402


def parse_args():
    """CLI 参数解析（策略、种子、数据档位、输出目录）。"""
    parser = argparse.ArgumentParser(description="v2g-twin 最小闭环")
    parser.add_argument("--policy", choices=["rule", "cem"], default="rule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--cem-gens", type=int, default=3)
    parser.add_argument("--cem-pop", type=int, default=4)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--thermal", action="store_true")
    parser.add_argument("--zones", default="18")
    parser.add_argument("--out", default="results")
    return parser.parse_args()


def write_outputs(env, policy_name, runtime_s, out_dir: Path, train_s=0.0):
    """把 summary/timeseries 写成 JSON 与 CSV。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    final_soh = [s.h for s in env.states]
    max_violation = max(
        max(0.0, env.grid.v_min - h["v_min"], h["v_max"] - env.grid.v_max)
        for h in env.history
    )
    summary = {
        "policy": policy_name,
        "seed": env.seed,
        "n_ev": env.n_ev,
        "steps": len(env.history),
        "runtime_s": round(runtime_s, 3),
        "train_s": round(train_s, 3),
        "ledger": {k: round(v, 6) for k, v in env.ledger.items()},
        "public": env.public,
        "thermal": env.thermal,
        "zones": list(env.zone_buses),
        "final_mean_soh": round(sum(final_soh) / len(final_soh), 6),
        "final_min_soh": round(min(final_soh), 6),
        "max_voltage_violation_pu": round(max_violation, 6),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    fields = list(env.history[0].keys())
    with open(out_dir / "timeseries.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(env.history)

    steps = [h["step"] for h in env.history]
    p_total = [h["p_total_kw"] for h in env.history]
    v_min = [h["v_min"] for h in env.history]
    v_max = [h["v_max"] for h in env.history]
    mean_soc = [h["mean_soc"] for h in env.history]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax0 = axes[0]
    ax0.plot(steps, p_total, color="#185fa5", label="zone power")
    ax0.plot(steps, env.day.pv_kw, color="#0f6e56", label="PV")
    ax0.set_ylabel("kW")
    ax0.legend(loc="upper left")
    ax0_price = ax0.twinx()
    ax0_price.plot(steps, env.day.price_buy, color="#854f0b", linestyle="--", label="price")
    ax0_price.set_ylabel("yuan/kWh")

    axes[1].plot(steps, v_min, color="#a32d2d", label="v_min")
    axes[1].plot(steps, v_max, color="#0f6e56", label="v_max")
    axes[1].axhline(env.grid.v_min, color="#a32d2d", linestyle=":")
    axes[1].axhline(env.grid.v_max, color="#0f6e56", linestyle=":")
    axes[1].set_ylabel("voltage (pu)")
    axes[1].legend(loc="upper left")

    axes[2].plot(steps, mean_soc, color="#534ab7", label="mean SOC (estimate)")
    axes[2].set_ylabel("SOC")
    axes[2].set_xlabel("step (15 min)")
    axes[2].legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(out_dir / "closed_loop.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    """命令行入口：建环境 → 跑一天 → 打印并落盘结果。"""
    args = parse_args()
    zones = tuple(int(x) for x in args.zones.split(",") if x.strip())
    env = V2GEnv(
        seed=args.seed, n_ev=args.n_ev,
        public=args.public, thermal=args.thermal, zone_buses=zones,
    )

    train_s = 0.0
    if args.policy == "cem":
        policy = CEMPolicy(obs_dim=OBS_DIM, seed=args.seed)
        t0 = time.perf_counter()
        train_cem(
            policy,
            env,
            seed=args.seed,
            generations=args.cem_gens,
            population=args.cem_pop,
        )
        train_s = time.perf_counter() - t0
    else:
        policy = RuleBasedPolicy()

    # 训练和评估分开：评估用一份全新的环境，避免残留状态。
    env = V2GEnv(
        seed=args.seed, n_ev=args.n_ev,
        public=args.public, thermal=args.thermal, zone_buses=zones,
    )
    t0 = time.perf_counter()
    run_episode(env, policy)
    runtime_s = time.perf_counter() - t0

    summary = write_outputs(env, policy.name, runtime_s, Path(args.out), train_s)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", Path(args.out).resolve())


if __name__ == "__main__":
    main()
