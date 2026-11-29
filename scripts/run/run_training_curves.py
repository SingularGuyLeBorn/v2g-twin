"""重训全算法家族的长程训练曲线（GPU，3 种子，训到平台期收敛）。

动机：swanlog 里留存的 900-episode 曲线尚未收敛。本脚本用 HPO 最优超参
（results/hpo_rl/report.json 的 best_hp_config）在 GPU 上重训 7 个 RL 家族，
max_episodes 放宽到 2500，由 PlateauEscapeMonitor 判定真正收敛后才停；
进化算法用更大预算跑 3 个种子。

输出：results/training_curves/curves.json
    {"rl": {family: {seed: [episode_reward, ...]}},
     "heur": {algo: {seed: [best_reward_per_eval, ...]}}}

运行：.venv/Scripts/python.exe scripts/run/run_training_curves.py --device cuda
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.algorithms.rl import train_rl_adaptive  # noqa: E402
from v2g.algorithms.heuristics import (  # noqa: E402
    train_cma_es, train_de, train_de_adaptive, train_ga, train_pso, train_sa,
    train_sa_cma_es_adaptive,
)

RL_FAMILIES = [
    "PPO", "TD3", "SAC-Full", "QR-DQN", "GRU-IQN",
    "ShieldedWarmSAC", "Residual-MILP-PPO",
]

# 更大预算的进化算法配置（默认预算的 3-4 倍）
HEUR_RUNS = {
    "PSO": lambda env, s: train_pso(env, seed=s, pop_size=16, iters=60),
    "GA": lambda env, s: train_ga(env, seed=s, pop_size=16, generations=60),
    "DE": lambda env, s: train_de(env, seed=s, pop_size=16, generations=60),
    "SA": lambda env, s: train_sa(env, seed=s, steps=600),
    "CMA-ES": lambda env, s: train_cma_es(env, seed=s, pop_size=32, iters=80),
    "SA-CMA-ES": lambda env, s: train_sa_cma_es_adaptive(env, seed=s),
    "DE-Adaptive": lambda env, s: train_de_adaptive(env, seed=s),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-episodes", type=int, default=2500)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--skip-rl", action="store_true")
    p.add_argument("--skip-heur", action="store_true")
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "training_curves"))
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "curves.json"

    # 断点续跑：已有结果直接加载，只补缺失的 (family, seed)
    data = {"rl": {}, "heur": {}}
    if out_file.exists():
        data = json.loads(out_file.read_text(encoding="utf-8"))

    hpo = json.loads((REPO_ROOT / "results" / "hpo_rl" / "report.json").read_text(encoding="utf-8"))
    ckpt_dir = out_dir / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)

    if not args.skip_rl:
        for fam in RL_FAMILIES:
            hp_cfg = hpo.get(fam, {}).get("best_hp_config", {})
            data["rl"].setdefault(fam, {})
            for seed in seeds:
                if str(seed) in data["rl"][fam]:
                    print("skip", fam, "seed", seed, "(cached)")
                    continue
                env = V2GEnv(seed=seed, n_ev=20, reward_shaping=True)
                env.reset(seed=seed)
                t0 = time.perf_counter()
                _, hist, summary = train_rl_adaptive(
                    fam, env, hp_cfg, seed=seed,
                    train_seeds=(seed,), val_seeds=(100, 101),
                    max_episodes=args.max_episodes, device=args.device,
                    ckpt_path=ckpt_dir / ("%s_seed%d.pt" % (fam.replace("-", "_"), seed)),
                )
                dt = time.perf_counter() - t0
                data["rl"][fam][str(seed)] = [float(x) for x in hist]
                out_file.write_text(json.dumps(data), encoding="utf-8")
                print("done %s seed=%d: %d episodes, %.1f min, stop=%s, best=%.1f" % (
                    fam, seed, len(hist), dt / 60.0,
                    summary.get("stop_reason", "?"), summary.get("best_score", float("nan")),
                ), flush=True)

    if not args.skip_heur:
        for name, fn in HEUR_RUNS.items():
            data["heur"].setdefault(name, {})
            for seed in seeds:
                if str(seed) in data["heur"][name]:
                    print("skip", name, "seed", seed, "(cached)")
                    continue
                env = V2GEnv(seed=seed, n_ev=20, reward_shaping=False)
                env.reset(seed=seed)
                t0 = time.perf_counter()
                res = fn(env, seed)
                pol, curve = res[0], res[1]  # 兼容 2/3 元组返回（自适应版带 summary）
                dt = time.perf_counter() - t0
                # 进化策略的 ckpt 就是最优线性权重向量（KB 级）
                vec = pol.get_vector() if hasattr(pol, "get_vector") else None
                if vec is not None:
                    (ckpt_dir / ("%s_seed%d.json" % (name.replace("-", "_"), seed))).write_text(
                        json.dumps({"algo": name, "seed": seed, "vector": [float(x) for x in vec]}),
                        encoding="utf-8")
                # 统一成"每次适应度评估后的历史最优"
                best = np.maximum.accumulate(np.asarray(curve, dtype=float))
                data["heur"][name][str(seed)] = [float(x) for x in best]
                out_file.write_text(json.dumps(data), encoding="utf-8")
                print("done %s seed=%d: %d evals, %.1f min" % (
                    name, seed, len(best), dt / 60.0), flush=True)

    print("all curves saved to", out_file)


if __name__ == "__main__":
    main()
