"""物理理论极限求解（ExactTrajectoryCeilingSolver）与双端突破基准。

1. 用 ``ExactTrajectoryCeilingSolver`` 求解全知零近似误差的真实 ``V2GEnv`` 物理上限（Test 0..4 与 Unseen 10..14）；
2. 对比原 ``Rolling-MILP`` 与新 ``ReserveMaxMILPPolicy``（：缺口安全门控过充抑制 + 备用最大化）；
3. 严守 ``Train(0,1,2) / Val(100,101) / Test(0..4) / Unseen(10..14)`` 三集隔离，在 GPU 上对
   ``Reserve-Guided-TD3``（：ReserveMaxMILP 强示范 + Q-Filtered 优势门控 TD3+BC）执行
   ``AdaptiveHPO`` 与三训练种子完整评估，验证其能否突破原瓶颈向理论物理上限大幅逼近。

输出：``results/breakthrough/report.json``。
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
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.rl import train_reserve_guided_td3  # noqa: E402
from v2g.algorithms.solvers import (  # noqa: E402
    ExactTrajectoryCeilingSolver,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
)
from v2g.algorithms.tuning import AdaptiveHPO  # noqa: E402


def _eval_seeds(pol_or_fn, seeds, n_ev: int = 20, robust_tube: bool = True) -> dict:
    """在 Test/Unseen 种子集上评估一个策略。"""
    rews, engs, ages, ress, shorts, v_viols = [], [], [], [], [], []
    for s in seeds:
        e = V2GEnv(seed=int(s), n_ev=n_ev, robust_tube=robust_tube)
        pol = pol_or_fn(e) if callable(pol_or_fn) and not hasattr(pol_or_fn, "act") else pol_or_fn
        run_episode(e, pol)
        rews.append(float(e.ledger["reward"]))
        engs.append(float(e.ledger["energy_cost"]))
        ages.append(float(e.ledger["aging_cost"]))
        ress.append(float(e.ledger["reserve_revenue"]))
        shorts.append(float(e.ledger["shortfall_kwh"]))
        v_viols.append(float(e.ledger["violation_penalty"]))
    arr = np.asarray(rews, dtype=float)
    q20 = float(np.quantile(arr, 0.20))
    cvar = float(np.mean(arr[arr <= q20])) if np.any(arr <= q20) else q20
    return {
        "mean_reward": round(float(arr.mean()), 3),
        "std_reward": round(float(arr.std()), 3),
        "cvar_20": round(cvar, 3),
        "mean_energy_cost": round(float(np.mean(engs)), 3),
        "mean_aging": round(float(np.mean(ages)), 3),
        "mean_reserve_rev": round(float(np.mean(ress)), 3),
        "mean_shortfall_kwh": round(float(np.mean(shorts)), 5),
        "mean_violation": round(float(np.mean(v_viols)), 5),
        "per_seed": [round(x, 3) for x in rews],
    }


def _agg_multi_seed(runs: list) -> dict:
    """聚合多种子结果为均值±标准差。"""
    all_rews = np.concatenate([np.asarray(r["per_seed"], dtype=float) for r in runs])
    q20 = float(np.quantile(all_rews, 0.20))
    cvar = float(np.mean(all_rews[all_rews <= q20])) if np.any(all_rews <= q20) else q20
    return {
        "mean": round(float(all_rews.mean()), 3),
        "std": round(float(all_rews.std()), 3),
        "cvar_20": round(cvar, 3),
        "mean_aging": round(float(np.mean([r["mean_aging"] for r in runs])), 3),
        "mean_energy_cost": round(float(np.mean([r["mean_energy_cost"] for r in runs])), 3),
        "mean_reserve_rev": round(float(np.mean([r["mean_reserve_rev"] for r in runs])), 3),
        "mean_shortfall": round(float(np.mean([r["mean_shortfall_kwh"] for r in runs])), 5),
        "seed_means": [round(float(r["mean_reward"]), 3) for r in runs],
    }


def main():
    """入口：物理天花板测定 + ReserveMax/引导 TD3 突破基准。"""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-episodes", type=int, default=800)
    p.add_argument("--use-stage1-cache", action="store_true")
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin-clean")
    args = p.parse_args()

    t0 = time.perf_counter()
    sl = None
    if args.swanlab:
        import swanlab
        sl = swanlab.init(project=args.swanlab_project, experiment_name="ceiling_breakthrough")

    out_dir = REPO_ROOT / "results" / "breakthrough"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "stage1_cache.json"

    print("=== Stage 1: Exact Physical Ceiling & Deterministic Causal Solvers ===", flush=True)
    if args.use_stage1_cache and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        ceil_test = cache["ceil_test"]
        ceil_unseen = cache["ceil_unseen"]
        solvers_eval = cache["solvers_eval"]
        print(f"  [Loaded Stage 1 Cache] Ceiling Test={ceil_test['mean_reward']:.2f}, Unseen={ceil_unseen['mean_reward']:.2f}", flush=True)
    else:
        ceiling_solver = ExactTrajectoryCeilingSolver(n_ev=20, n_passes=2, n_grid=7)
        ceil_test = ceiling_solver.evaluate_seeds((0, 1, 2, 3, 4), max_workers=5)
        print(f"  TrueExactCeiling Test(0..4)  : {ceil_test['mean_reward']:.2f} ± {ceil_test['std_reward']:.2f} (sh={ceil_test['mean_shortfall_kwh']:.4f})", flush=True)
        ceil_unseen = ceiling_solver.evaluate_seeds((10, 11, 12, 13, 14), max_workers=5)
        print(f"  TrueExactCeiling Unseen(10..14): {ceil_unseen['mean_reward']:.2f} ± {ceil_unseen['std_reward']:.2f} (sh={ceil_unseen['mean_shortfall_kwh']:.4f})", flush=True)

        solvers_eval = {}
        for sname, builder, r_tube in [
            ("Rolling-MILP (H=8)", lambda e: RollingMILPPolicy(e.day, horizon=8), False),
            ("Rolling-MILP (H=10)", lambda e: RollingMILPPolicy(e.day, horizon=10), False),
            ("ReserveMax-MILP", lambda e: ReserveMaxMILPPolicy(e.day, horizon=10), False),
            ("ReserveMax-MILP+Tube", lambda e: ReserveMaxMILPPolicy(e.day, horizon=10), True),
        ]:
            t_stat = _eval_seeds(builder, (0, 1, 2, 3, 4), robust_tube=r_tube)
            u_stat = _eval_seeds(builder, (10, 11, 12, 13, 14), robust_tube=r_tube)
            solvers_eval[sname] = {"test_0_4": t_stat, "unseen_10_14": u_stat}
            print(
                f"  {sname:30s}: Test={t_stat['mean_reward']:.2f}±{t_stat['std_reward']:.2f} (sh={t_stat['mean_shortfall_kwh']:.4f}) | "
                f"Unseen={u_stat['mean_reward']:.2f}±{u_stat['std_reward']:.2f}",
                flush=True,
            )
        cache_path.write_text(json.dumps({"ceil_test": ceil_test, "ceil_unseen": ceil_unseen, "solvers_eval": solvers_eval}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Stage 2: GPU AdaptiveHPO for Reserve-Guided-TD3 on Val(100, 101) ===", flush=True)
    env_tr = V2GEnv(seed=0, reward_shaping=True, robust_tube=False)
    space = {
        "lr": ("log_uniform", 1.5e-4, 5.0e-4),
        "hidden_dim": ("choice", [192, 256]),
        "lam_bc": ("log_uniform", 1.2, 4.0),
        "bc_decay": ("choice", [0.988, 0.992, 0.995]),
        "expl_std": ("uniform", 0.08, 0.14),
    }
    hpo = AdaptiveHPO(space, n_init=4, n_refine=2, seed=26, maximize=True)

    def _trial(cfg, tid):
        """单次 HPO 试验：训练 Reserve-Guided-TD3 并验证集打分。"""
        pol, _, summ = train_reserve_guided_td3(
            env_tr,
            seed=tid,
            train_seeds=(0, 1, 2),
            val_seeds=(100, 101),
            n_demo_eps=12,
            offline_updates=260,
            max_episodes=min(480, args.max_episodes),
            lr=float(cfg["lr"]),
            hidden_dim=int(cfg["hidden_dim"]),
            batch_size=256,
            lam_bc=float(cfg["lam_bc"]),
            bc_decay=float(cfg["bc_decay"]),
            expl_std=float(cfg["expl_std"]),
            device=args.device,
        )
        val_stat = _eval_seeds(pol, (100, 101), robust_tube=False)
        obj = float(val_stat["mean_reward"]) - 0.10 * float(val_stat["std_reward"])
        if sl is not None:
            sl.log({
                "hpo_v5/val_reward": val_stat["mean_reward"],
                "hpo_v5/val_std": val_stat["std_reward"],
                "hpo_v5/best_step": summ["best_step"],
            })
        print(f"  [HPO trial {tid}] val={val_stat['mean_reward']:.2f}±{val_stat['std_reward']:.2f} best_ep={summ['best_step']}", flush=True)
        return obj, {"summ": summ, "val_stat": val_stat}

    hpo_res = hpo.search(_trial)
    best_cfg = hpo_res["best_config"]
    print(f"  Best Val Config: {best_cfg} (val_mean={hpo_res['val_score_mean']:.2f}±{hpo_res['val_score_std']:.2f})", flush=True)

    print("\n=== Stage 3: Multi-Seed Training (0, 1, 2) -> Blind Test(0..4) & Unseen(10..14) ===", flush=True)
    test_runs, unseen_runs, convs = [], [], []
    for sd in range(3):
        pol, rhist, summ = train_reserve_guided_td3(
            env_tr,
            seed=sd,
            train_seeds=(0, 1, 2),
            val_seeds=(100, 101),
            n_demo_eps=12,
            offline_updates=260,
            max_episodes=args.max_episodes,
            lr=float(best_cfg["lr"]),
            hidden_dim=int(best_cfg["hidden_dim"]),
            batch_size=256,
            lam_bc=float(best_cfg["lam_bc"]),
            bc_decay=float(best_cfg["bc_decay"]),
            expl_std=float(best_cfg["expl_std"]),
            device=args.device,
        )
        tr = _eval_seeds(pol, (0, 1, 2, 3, 4), robust_tube=False)
        ur = _eval_seeds(pol, (10, 11, 12, 13, 14), robust_tube=False)
        test_runs.append(tr)
        unseen_runs.append(ur)
        convs.append(summ)
        print(
            f"  [Train Seed {sd}] Test={tr['mean_reward']:.2f}±{tr['std_reward']:.2f} (CVaR={tr['cvar_20']:.2f}, sh={tr['mean_shortfall_kwh']:.4f}) | "
            f"Unseen={ur['mean_reward']:.2f}±{ur['std_reward']:.2f}",
            flush=True,
        )
        if sl is not None:
            sl.log({
                "seed/test_mean": tr["mean_reward"],
                "seed/test_std": tr["std_reward"],
                "seed/test_cvar20": tr["cvar_20"],
                "seed/unseen_mean": ur["mean_reward"],
                "seed/unseen_std": ur["std_reward"],
            })

    test_agg = _agg_multi_seed(test_runs)
    unseen_agg = _agg_multi_seed(unseen_runs)

    report = {
        "true_exact_ceiling": {"test_0_4": ceil_test, "unseen_10_14": ceil_unseen},
        "causal_solvers": solvers_eval,
        "best_hp_config": best_cfg,
        "hpo_val_mean": round(float(hpo_res["val_score_mean"]), 4),
        "hpo_val_std": round(float(hpo_res["val_score_std"]), 4),
        "reserve_guided_td3_test_0_4_agg": test_agg,
        "reserve_guided_td3_unseen_10_14_agg": unseen_agg,
        "per_train_seed_test": test_runs,
        "per_train_seed_unseen": unseen_runs,
        "refit_convergences": convs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if sl is not None:
        sl.log({
            "summary_v5/exact_ceiling_test": ceil_test["mean_reward"],
            "summary_v5/exact_ceiling_unseen": ceil_unseen["mean_reward"],
            "summary_v5/reserve_max_milp_test": solvers_eval["ReserveMax-MILP"]["test_0_4"]["mean_reward"],
            "summary_v5/reserve_guided_td3_test_mean": test_agg["mean"],
            "summary_v5/reserve_guided_td3_test_std": test_agg["std"],
            "summary_v5/reserve_guided_td3_test_cvar20": test_agg["cvar_20"],
            "summary_v5/reserve_guided_td3_unseen_mean": unseen_agg["mean"],
            "summary_v5/reserve_guided_td3_unseen_std": unseen_agg["std"],
        })
        sl.finish()

    print("\n=== FINAL SUMMARY ===")
    print(f"TrueExactCeiling Test(0..4)     : {ceil_test['mean_reward']:.2f} ± {ceil_test['std_reward']:.2f}")
    print(f"ReserveMax-MILP Test  : {solvers_eval['ReserveMax-MILP']['test_0_4']['mean_reward']:.2f} ± {solvers_eval['ReserveMax-MILP']['test_0_4']['std_reward']:.2f}")
    print(f"Reserve-Guided-TD3 Test: {test_agg['mean']:.2f} ± {test_agg['std']:.2f} (CVaR={test_agg['cvar_20']:.2f}, sh={test_agg['mean_shortfall']:.5f})")
    print(f"TrueExactCeiling Unseen(10..14) : {ceil_unseen['mean_reward']:.2f} ± {ceil_unseen['std_reward']:.2f}")
    print(f"ReserveMax-MILP Unseen(10..14)  : {solvers_eval['ReserveMax-MILP']['unseen_10_14']['mean_reward']:.2f} ± {solvers_eval['ReserveMax-MILP']['unseen_10_14']['std_reward']:.2f}")
    print(f"Reserve-Guided-TD3 Unseen(10..14): {unseen_agg['mean']:.2f} ± {unseen_agg['std']:.2f} (CVaR={unseen_agg['cvar_20']:.2f})")
    print(f"Saved: {out_dir / 'report.json'} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
