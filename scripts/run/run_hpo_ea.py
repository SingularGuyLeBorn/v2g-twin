"""Method-A+B + ：启发式/进化算法多超参寻优（HPO）+ 平台期逃逸自适应收敛 + 三目标 NSGA-III。

严格分离：
- 训练集：``train_seeds=(0, 1)``
- 验证选优集（HPO & 平台期停训）：``val_seeds=(100, 101)``
- 盲测终评集：原测试 ``(0..4)`` 与独立泛化测试 ``(5..9)``

输出：``results/hpo_ea/report.json`` 与 ``results/hpo_ea/convergence_ea.png``。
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
from v2g.algorithms.heuristics import (  # noqa: E402
    train_de_adaptive,
    train_nsga3_3obj,
    train_sa_cma_es_adaptive,
)
from v2g.algorithms.tuning import AdaptiveHPO  # noqa: E402


def eval_policy_seeds(pol, seeds):
    """在多种子上评估一个参数化策略。"""
    rews, ags, shs = [], [], []
    for s in seeds:
        env = V2GEnv(seed=int(s), n_ev=20)
        run_episode(env, pol)
        rews.append(env.ledger["reward"])
        ags.append(env.ledger["aging_cost"])
        shs.append(env.ledger["shortfall_kwh"])
    return {
        "reward_mean": round(float(np.mean(rews)), 3),
        "reward_std": round(float(np.std(rews)), 3),
        "cvar_02": round(cvar(rews, 0.2), 3),
        "aging_cost_mean": round(float(np.mean(ags)), 3),
        "shortfall_sum": round(float(np.sum(shs)), 4),
    }


def main():
    """入口：进化算法超参搜索与收敛曲线缓存。"""
    p = argparse.ArgumentParser()
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    t0 = time.perf_counter()
    env = V2GEnv(seed=0, n_ev=20)
    train_seeds = (0, 1)
    val_seeds = (100, 101)
    test_in_seeds = (0, 1, 2, 3, 4)
    test_oos_seeds = (5, 6, 7, 8, 9)

    sl = None
    if args.swanlab:
        import swanlab
        sl = swanlab.init(project=args.swanlab_project, experiment_name="hpo_ea_plateau")

    report = {}

    # 1. SA-CMA-ES 多超参 HPO + 平台期逃逸
    cma_space = {
        "pop_size": ("choice", [18, 24, 30]),
        "sigma0": ("uniform", 0.30, 0.80),
        "cvar_pen": ("uniform", 0.05, 0.35),
    }
    hpo_cma = AdaptiveHPO(cma_space, n_init=4, n_refine=2, seed=11, maximize=True)

    def _eval_cma(cfg, tid):
        """SA-CMA-ES 的 HPO 评估函数。"""
        pol, curve, conv = train_sa_cma_es_adaptive(
            env, train_seeds=train_seeds, val_seeds=val_seeds,
            pop_size=cfg["pop_size"], max_iters=80,
            sigma0=cfg["sigma0"], cvar_pen=cfg["cvar_pen"], seed=tid,
        )
        if sl is not None:
            sl.log({"hpo/sa_cma_es_val": conv["best_score"], "hpo/sa_cma_es_iters": conv["best_step"]})
        return float(conv["best_score"]), conv

    cma_hpo_res = hpo_cma.search(_eval_cma)
    best_cma_cfg = cma_hpo_res["best_config"]
    best_cma_pol, best_cma_curve, best_cma_conv = train_sa_cma_es_adaptive(
        env, train_seeds=train_seeds, val_seeds=val_seeds,
        pop_size=best_cma_cfg["pop_size"], max_iters=90,
        sigma0=best_cma_cfg["sigma0"], cvar_pen=best_cma_cfg["cvar_pen"], seed=99,
    )
    report["SA-CMA-ES"] = {
        "hpo": {k: v for k, v in cma_hpo_res.items() if k != "trials"},
        "trials_summary": [{"id": t["trial_id"], "val": round(t["val_score"], 3), "cfg": t["config"], "stop": t["info"]["stop_reason"]} for t in cma_hpo_res["trials"]],
        "refit_convergence": best_cma_conv,
        "test_seeds_0_4": eval_policy_seeds(best_cma_pol, test_in_seeds),
        "unseen_test_seeds_5_9": eval_policy_seeds(best_cma_pol, test_oos_seeds),
    }
    print("SA-CMA-ES done:", report["SA-CMA-ES"]["test_seeds_0_4"], "OOS:", report["SA-CMA-ES"]["unseen_test_seeds_5_9"], flush=True)

    # 2. 自适应 DE 多超参 HPO + 平台期逃逸
    de_space = {
        "pop_size": ("choice", [18, 24, 30]),
        "f_weight": ("uniform", 0.45, 0.85),
        "cr": ("uniform", 0.60, 0.92),
        "cvar_pen": ("uniform", 0.05, 0.30),
    }
    hpo_de = AdaptiveHPO(de_space, n_init=4, n_refine=2, seed=22, maximize=True)

    def _eval_de(cfg, tid):
        """DE-Adaptive 的 HPO 评估函数。"""
        pol, curve, conv = train_de_adaptive(
            env, train_seeds=train_seeds, val_seeds=val_seeds,
            pop_size=cfg["pop_size"], max_iters=80,
            f_weight=cfg["f_weight"], cr=cfg["cr"], cvar_pen=cfg["cvar_pen"], seed=tid,
        )
        if sl is not None:
            sl.log({"hpo/de_val": conv["best_score"]})
        return float(conv["best_score"]), conv

    de_hpo_res = hpo_de.search(_eval_de)
    best_de_cfg = de_hpo_res["best_config"]
    best_de_pol, best_de_curve, best_de_conv = train_de_adaptive(
        env, train_seeds=train_seeds, val_seeds=val_seeds,
        pop_size=best_de_cfg["pop_size"], max_iters=90,
        f_weight=best_de_cfg["f_weight"], cr=best_de_cfg["cr"], cvar_pen=best_de_cfg["cvar_pen"], seed=99,
    )
    report["DE-Adaptive"] = {
        "hpo": {k: v for k, v in de_hpo_res.items() if k != "trials"},
        "trials_summary": [{"id": t["trial_id"], "val": round(t["val_score"], 3), "cfg": t["config"], "stop": t["info"]["stop_reason"]} for t in de_hpo_res["trials"]],
        "refit_convergence": best_de_conv,
        "test_seeds_0_4": eval_policy_seeds(best_de_pol, test_in_seeds),
        "unseen_test_seeds_5_9": eval_policy_seeds(best_de_pol, test_oos_seeds),
    }
    print("DE-Adaptive done:", report["DE-Adaptive"]["test_seeds_0_4"], "OOS:", report["DE-Adaptive"]["unseen_test_seeds_5_9"], flush=True)

    # 3. 三目标 NSGA-III
    nsga3_pts = train_nsga3_3obj(env, seed=0, pop_size=36, generations=24, n_div=4)
    report["NSGA-III"] = {"n_pareto_points": len(nsga3_pts), "pareto_3obj": nsga3_pts}
    report["runtime_s"] = round(time.perf_counter() - t0, 2)

    out_dir = REPO_ROOT / "results" / "hpo_ea"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    axes[0].plot(best_cma_curve, label="SA-CMA-ES (Plateau-Escape)", color="#0f6e56", linewidth=2)
    axes[0].plot(best_de_curve, label="DE-Adaptive", color="#185fa5", linewidth=1.8)
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("Train CVaR-Reg Reward")
    axes[0].set_title("Adaptive Plateau-Escape Convergence")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    t_vals_c = [t["val_score"] for t in cma_hpo_res["trials"]]
    t_vals_d = [t["val_score"] for t in de_hpo_res["trials"]]
    axes[1].boxplot([t_vals_c, t_vals_d], labels=["SA-CMA-ES", "DE-Adaptive"])
    axes[1].set_ylabel("Validation Reward (Val Seeds 100-101)")
    axes[1].set_title("HPO Multi-Config Sensitivity"); axes[1].grid(alpha=0.3)

    sc = axes[2].scatter(
        [pt["soh_loss_pct"] for pt in nsga3_pts],
        [pt["net_op_cost"] for pt in nsga3_pts],
        c=[pt["v_dev_pu"] for pt in nsga3_pts], cmap="viridis", s=55,
    )
    plt.colorbar(sc, ax=axes[2], label="Voltage Dev (p.u.)")
    axes[2].set_xlabel("SOH Loss (%-pt)"); axes[2].set_ylabel("Net Op Cost (Yuan)")
    axes[2].set_title("3-Obj NSGA-III Pareto"); axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "convergence_ea.png", dpi=150)
    plt.close(fig)
    if sl is not None:
        sl.finish()
    print("HPO EA saved ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
