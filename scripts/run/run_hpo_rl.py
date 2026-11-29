"""Method-A+B + ：多超参自适应 HPO + 平台期逃逸深训 DRL（CUDA + SwanLab）。

覆盖算法家族：
- ``Residual-MILP-PPO``（****）
- ``GRU-IQN``（****）
- ``QR-DQN``
- ``PPO``
- ``SAC-Full``
- ``ShieldedWarmSAC``

核心协议：
1. 取消固定 Epoch/Episode 上限（设置宽裕上限 ``max_episodes=900``，交由 ``PlateauEscapeMonitor``
   在验证集 ``val_seeds=(100,101)`` 上探测平台期 -> 学习率退火/探索重加热逃逸 -> 确认收敛后停止）；
2. 每个算法先用 ``AdaptiveHPO`` 在多种超参组合（``lr, hidden_dim, gamma, batch_size, clip/alpha``）上搜索，
   仅依据验证集挑选 Top-1 最优配置；
3. 再以 Top-1 最优配置跨 3 个训练种子 ``(0,1,2)`` 自适应深训，并在未见测试集 ``(0..4)`` 与 ``(10..14)``
   严格无塑形真值账本上交叉评测，全量记录上传 SwanLab（``hpo_rl_plateau``）。
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.problem.rollout import cvar
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.rl import train_rl_adaptive  # noqa: E402
from v2g.algorithms.tuning import AdaptiveHPO  # noqa: E402


def eval_on_seeds(pol, seeds):
    """在验证/测试种子集上评估 RL 策略。"""
    rows = []
    for s in seeds:
        env = V2GEnv(seed=int(s), n_ev=20, reward_shaping=False)
        run_episode(env, pol)
        rows.append({
            "seed": int(s),
            "reward": round(float(env.ledger["reward"]), 3),
            "aging_cost": round(float(env.ledger["aging_cost"]), 3),
            "shortfall_kwh": round(float(env.ledger["shortfall_kwh"]), 5),
        })
    rews = [r["reward"] for r in rows]
    ags = [r["aging_cost"] for r in rows]
    shs = [r["shortfall_kwh"] for r in rows]
    return {
        "reward_mean": round(float(np.mean(rews)), 3),
        "reward_std": round(float(np.std(rews)), 3),
        "cvar_02": round(cvar(rews, 0.2), 3),
        "aging_cost_mean": round(float(np.mean(ags)), 3),
        "shortfall_mean_kwh": round(float(np.mean(shs)), 5),
        "rows": rows,
    }


def main():
    """入口：7 个 RL 家族 × 多种子的 HPO 与盲测。"""
    p = argparse.ArgumentParser(description="HPO + Plateau-Escape DRL benchmark")
    p.add_argument("--hpo-init", type=int, default=3)
    p.add_argument("--hpo-refine", type=int, default=2)
    p.add_argument("--hpo-max-ep", type=int, default=360)
    p.add_argument("--refit-max-ep", type=int, default=900)
    p.add_argument("--train-seeds", default="0,1,2")
    p.add_argument("--algos", default="")
    p.add_argument("--out-file", default="report.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    t0 = time.perf_counter()
    tr_seeds = tuple(int(x) for x in args.train_seeds.split(",") if x.strip())
    val_seeds = (100, 101)
    test_seeds_a = (0, 1, 2, 3, 4)
    test_seeds_b = (10, 11, 12, 13, 14)

    sl = None
    if args.swanlab:
        import swanlab
        exp_n = f"hpo_rl_{args.out_file.replace('.json', '')}"
        sl = swanlab.init(
            project=args.swanlab_project,
            experiment_name=exp_n,
            config=vars(args),
        )

    algo_spaces = {
        "Residual-MILP-PPO": ("Residual-MILP-PPO", {
            "lr": ("log_uniform", 1e-4, 8e-4),
            "hidden_dim": ("choice", [128, 256]),
            "gamma": ("choice", [0.985, 0.99, 0.995]),
            "clip_eps": ("uniform", 0.12, 0.25),
            "ent_coef": ("uniform", 0.005, 0.025),
            "res_scale": ("uniform", 0.25, 0.45),
        }),
        "GRU-IQN": ("GRU-IQN", {
            "lr": ("log_uniform", 1.5e-4, 1e-3),
            "hidden_dim": ("choice", [128, 256]),
            "gamma": ("choice", [0.985, 0.99, 0.995]),
            "batch_size": ("choice", [64, 128]),
        }),
        "QR-DQN": ("QR-DQN", {
            "lr": ("log_uniform", 1.5e-4, 1e-3),
            "hidden_dim": ("choice", [128, 256]),
            "gamma": ("choice", [0.985, 0.99, 0.995]),
            "batch_size": ("choice", [128, 256]),
        }),
        "PPO": ("PPO", {
            "lr": ("log_uniform", 1e-4, 8e-4),
            "hidden_dim": ("choice", [128, 256]),
            "gamma": ("choice", [0.985, 0.99, 0.995]),
            "clip_eps": ("uniform", 0.12, 0.28),
            "ent_coef": ("uniform", 0.005, 0.03),
        }),
        "TD3": ("TD3", {
            "lr": ("log_uniform", 1e-4, 8e-4),
            "hidden_dim": ("choice", [128, 256]),
            "gamma": ("choice", [0.985, 0.99, 0.995]),
            "batch_size": ("choice", [128, 256]),
            "expl_std": ("uniform", 0.08, 0.22),
        }),
        "SAC-Full": ("SAC-Full", {
            "lr": ("log_uniform", 1e-4, 8e-4),
            "gamma": ("choice", [0.985, 0.99, 0.995]),
            "batch_size": ("choice", [128, 256]),
            "alpha": ("uniform", 0.04, 0.20),
            "aging_budget": ("choice", [180.0, 200.0, 220.0]),
        }),
        "ShieldedWarmSAC": ("ShieldedWarmSAC", {
            "lr": ("log_uniform", 1e-4, 8e-4),
            "gamma": ("choice", [0.985, 0.99, 0.995]),
            "batch_size": ("choice", [128, 256]),
            "alpha": ("uniform", 0.04, 0.18),
            "aging_budget": ("choice", [180.0, 195.0, 210.0]),
        }),
    }

    report = {}
    train_env = V2GEnv(seed=0, n_ev=20, reward_shaping=True)
    selected_algos = [a.strip() for a in args.algos.split(",") if a.strip()]

    for label, (algo_key, space) in algo_spaces.items():
        if selected_algos and algo_key not in selected_algos and label not in selected_algos:
            continue
        hpo = AdaptiveHPO(space, n_init=args.hpo_init, n_refine=args.hpo_refine, seed=hash(label) % 1000, maximize=True)

        def _eval_trial(cfg, tid):
            _, _, conv = train_rl_adaptive(
                algo_key, train_env, cfg, seed=tid,
                train_seeds=tr_seeds, val_seeds=val_seeds,
                max_episodes=args.hpo_max_ep, device=args.device,
            )
            if sl is not None:
                sl.log({f"hpo/{algo_key}_val": conv["best_score"], f"hpo/{algo_key}_best_ep": conv["best_step"]})
            return float(conv["best_score"]), conv

        hpo_res = hpo.search(_eval_trial)
        best_cfg = hpo_res["best_config"]

        # 使用筛选出的最优超参，在 3 个独立种子上进行无预设上限的平台期逃逸深训
        all_eval_a, all_eval_b, seed_convs = [], [], []
        # 严格按全局递增 step 记录该算法各训练种子曲线（避免 step 回退导致网页丢点）
        curve_step_map = {}
        for s_idx, ts in enumerate(tr_seeds):
            t_s0 = time.perf_counter()
            pol, hist, conv = train_rl_adaptive(
                algo_key, train_env, best_cfg, seed=ts,
                train_seeds=tr_seeds, val_seeds=val_seeds,
                max_episodes=args.refit_max_ep, device=args.device,
            )
            dt_s = round(time.perf_counter() - t_s0, 2)
            conv["train_s"] = dt_s
            seed_convs.append(conv)
            res_a = eval_on_seeds(pol, test_seeds_a)
            res_b = eval_on_seeds(pol, test_seeds_b)
            all_eval_a.extend(res_a["rows"])
            all_eval_b.extend(res_b["rows"])
            for ep_i, rw in enumerate(hist):
                if ep_i % 20 == 0 or ep_i == len(hist) - 1:
                    curve_step_map.setdefault(ep_i + 1, {})[f"curve_{algo_key}/seed{ts}"] = float(rw)
        if sl is not None:
            for ep_st in sorted(curve_step_map):
                sl.log(curve_step_map[ep_st])
            sl.log({
                f"final/{algo_key}_testA_mean": round(float(np.mean([r["reward"] for r in all_eval_a])), 3),
                f"final/{algo_key}_testB_mean": round(float(np.mean([r["reward"] for r in all_eval_b])), 3),
            })

        rew_a = [r["reward"] for r in all_eval_a]
        rew_b = [r["reward"] for r in all_eval_b]
        ag_a = [r["aging_cost"] for r in all_eval_a]
        sh_a = [r["shortfall_kwh"] for r in all_eval_a]
        report[label] = {
            "best_hp_config": best_cfg,
            "hpo_val_mean": hpo_res["val_score_mean"],
            "hpo_val_std": hpo_res["val_score_std"],
            "hpo_best_val": hpo_res["best_val_score"],
            "hpo_trials": [
                {"id": t["trial_id"], "val": round(t["val_score"], 3), "stop": t["info"]["stop_reason"], "escapes": t["info"]["escapes_used"], "cfg": t["config"]}
                for t in hpo_res["trials"]
            ],
            "refit_convergences": seed_convs,
            "test_0_4": {
                "n_evals": len(rew_a),
                "reward_mean": round(float(np.mean(rew_a)), 3),
                "reward_std": round(float(np.std(rew_a)), 3),
                "cvar_02": round(cvar(rew_a, 0.2), 3),
                "aging_cost_mean": round(float(np.mean(ag_a)), 3),
                "shortfall_mean_kwh": round(float(np.mean(sh_a)), 5),
                "rows": all_eval_a,
            },
            "unseen_test_10_14": {
                "n_evals": len(rew_b),
                "reward_mean": round(float(np.mean(rew_b)), 3),
                "reward_std": round(float(np.std(rew_b)), 3),
                "cvar_02": round(cvar(rew_b, 0.2), 3),
            },
        }
        print(label, "Test(0..4):", report[label]["test_0_4"]["reward_mean"], "±", report[label]["test_0_4"]["reward_std"],
              "| Unseen(10..14):", report[label]["unseen_test_10_14"]["reward_mean"], "| Escapes:", [c["escapes_used"] for c in seed_convs], flush=True)

    out_dir = REPO_ROOT / "results" / "hpo_rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    report["total_runtime_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / args.out_file).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_file == "report.json":
        # 绘图：左 多种子盲测终评均值±std，右 HPO 超参数分布箱线图
        labels = [k for k in report.keys() if k != "total_runtime_s"]
        means = [report[k]["test_0_4"]["reward_mean"] for k in labels]
        stds = [report[k]["test_0_4"]["reward_std"] for k in labels]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        axes[0].barh(range(len(labels)), means, xerr=stds, capsize=3, color="#185fa5")
        axes[0].set_yticks(range(len(labels)))
        axes[0].set_yticklabels(labels, fontsize=8)
        axes[0].set_xlabel("Unshaped Test Reward (Yuan/day, 15 evals)")
        axes[0].set_title("HPO-Tuned & Plateau-Converged DRL")
        axes[0].grid(axis="x", alpha=0.3)

        hpo_boxes = [[t["val"] for t in report[k]["hpo_trials"]] for k in labels]
        axes[1].boxplot(hpo_boxes, vert=False, labels=[l.split(" ")[0] for l in labels])
        axes[1].set_xlabel("Validation Score across HPO Configurations")
        axes[1].set_title("Multi-Config HPO Sensitivity (Val Seeds 100-101)")
        axes[1].grid(axis="x", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "hpo_and_rl_v3.png", dpi=150)
        plt.close(fig)
    if sl is not None:
        sl.finish()
    print("HPO DRL benchmark saved ->", out_dir / args.out_file, flush=True)


if __name__ == "__main__":
    main()
