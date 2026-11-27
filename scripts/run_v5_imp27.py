"""V5.1 Imp-27：动态时变 Conformal 离站护盾（Imp-27a）+ 因果 AGC 4 步记忆外推（Imp-27b）。

验证：
1. 在静态 ``RobustTubeFlex`` 下跌至 -301.20 的问题如何通过时变护盾（``dynamic_tube=True, w=3, tm=0.08``）
   以 ``0.0000 kWh`` 零缺口保持 -256/-257 高收益；
2. 结合纯因果在线 AR(4) 岭回归预测 ``CausalAGCPredictor``：
   - 确定性求解器 ``CausalAGCReserveMaxMILPPolicy`` 在 Test(0..4) / Unseen(10..14) 的推进；
   - 27 维因果 AGC 记忆强化学习 ``Reserve-Guided-TD3-AGC`` 经 GPU HPO（Val 100,101）与
     3 训练种子（0, 1, 2）在严格零缺口下对物理极限 ``-207.39 / -205.27`` 的进一步逼近。

输出：``results/v5_imp27/report.json``。
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from v2g.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.rl_algos import train_reserve_guided_td3  # noqa: E402
from v2g.solvers import (  # noqa: E402
    CausalAGCReserveMaxMILPPolicy,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
)
from v2g.tuning import AdaptiveHPO  # noqa: E402


def _eval_seeds(pol_or_fn, seeds, n_ev: int = 20, **env_kw) -> dict:
    rews, engs, ages, ress, shorts, v_viols = [], [], [], [], [], []
    for s in seeds:
        e = V2GEnv(seed=int(s), n_ev=n_ev, **env_kw)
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
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-episodes", type=int, default=800)
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin-clean")
    args = p.parse_args()

    t0 = time.perf_counter()
    sl = None
    if args.swanlab:
        import swanlab
        sl = swanlab.init(project=args.swanlab_project, experiment_name="v5_imp27_dynamic_shield_causal_agc")

    dyn_kw = dict(robust_tube=True, dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.08)
    stat_kw = dict(robust_tube=True, dynamic_tube=False, tube_margin_kwh=0.35)

    print("=== Stage 1: Deterministic Causal Solvers under Dynamic Conformal Shield & Causal AGC ===", flush=True)
    solvers_eval = {}
    for sname, builder, e_kw in [
        ("Rolling-MILP (H=8)", lambda e: RollingMILPPolicy(e.day, horizon=8), {}),
        ("ReserveMax-MILP (NoTube)", lambda e: ReserveMaxMILPPolicy(e.day, horizon=10), {}),
        ("ReserveMax-MILP (StaticTube)", lambda e: ReserveMaxMILPPolicy(e.day, horizon=10), stat_kw),
        ("ReserveMax-MILP+DynShield (Imp-27a)", lambda e: ReserveMaxMILPPolicy(e.day, horizon=10), dyn_kw),
        ("CausalAGC-ReserveMax+DynShield (Imp-27b)", lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=10), dyn_kw),
    ]:
        t_st = _eval_seeds(builder, (0, 1, 2, 3, 4), **e_kw)
        u_st = _eval_seeds(builder, (10, 11, 12, 13, 14), **e_kw)
        v_st = _eval_seeds(builder, (100, 101), **e_kw)
        solvers_eval[sname] = {"val_100_101": v_st, "test_0_4": t_st, "unseen_10_14": u_st}
        print(
            f"  {sname:40s}: Test={t_st['mean_reward']:.2f}±{t_st['std_reward']:.2f}(sh={t_st['mean_shortfall_kwh']:.4f}) | "
            f"Unseen={u_st['mean_reward']:.2f}±{u_st['std_reward']:.2f}(sh={u_st['mean_shortfall_kwh']:.4f})",
            flush=True,
        )

    print("\n=== Stage 2: GPU AdaptiveHPO for Reserve-Guided-TD3-AGC (Imp-27b) on Val(100, 101) ===", flush=True)
    env_tr = V2GEnv(seed=0, reward_shaping=True, **dyn_kw)
    space = {
        "lr": ("log_uniform", 1.5e-4, 4.5e-4),
        "hidden_dim": ("choice", [192, 256]),
        "lam_bc": ("log_uniform", 1.5, 4.0),
        "bc_decay": ("choice", [0.988, 0.992, 0.995]),
        "expl_std": ("uniform", 0.08, 0.14),
    }
    hpo = AdaptiveHPO(space, n_init=4, n_refine=2, seed=27, maximize=True)

    def _trial(cfg, tid):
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
            use_agc_memory=True,
            device=args.device,
        )
        val_stat = _eval_seeds(pol, (100, 101), **dyn_kw)
        obj = float(val_stat["mean_reward"]) - 0.10 * float(val_stat["std_reward"])
        if sl is not None:
            sl.log({
                "hpo_imp27/val_reward": val_stat["mean_reward"],
                "hpo_imp27/val_std": val_stat["std_reward"],
                "hpo_imp27/val_sh": val_stat["mean_shortfall_kwh"],
            })
        print(f"  [HPO trial {tid}] val={val_stat['mean_reward']:.2f}±{val_stat['std_reward']:.2f} sh={val_stat['mean_shortfall_kwh']:.4f} best_ep={summ['best_step']}", flush=True)
        return obj, {"summ": summ, "val_stat": val_stat}

    hpo_res = hpo.search(_trial)
    best_cfg = hpo_res["best_config"]
    print(f"  Best Val Config: {best_cfg} (val_mean={hpo_res['val_score_mean']:.2f}±{hpo_res['val_score_std']:.2f})", flush=True)

    print("\n=== Stage 3: Multi-Seed Training (0, 1, 2) -> Blind Test(0..4) & Unseen(10..14) ===", flush=True)
    test_runs, unseen_runs, convs = [], [], []
    for sd in range(3):
        pol, _, summ = train_reserve_guided_td3(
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
            use_agc_memory=True,
            device=args.device,
        )
        tr = _eval_seeds(pol, (0, 1, 2, 3, 4), **dyn_kw)
        ur = _eval_seeds(pol, (10, 11, 12, 13, 14), **dyn_kw)
        test_runs.append(tr)
        unseen_runs.append(ur)
        convs.append(summ)
        print(
            f"  [Train Seed {sd}] Test={tr['mean_reward']:.2f}±{tr['std_reward']:.2f} (sh={tr['mean_shortfall_kwh']:.4f}, CVaR={tr['cvar_20']:.2f}) | "
            f"Unseen={ur['mean_reward']:.2f}±{ur['std_reward']:.2f} (sh={ur['mean_shortfall_kwh']:.4f})",
            flush=True,
        )
        if sl is not None:
            sl.log({
                "imp27_seed/test_mean": tr["mean_reward"],
                "imp27_seed/test_sh": tr["mean_shortfall_kwh"],
                "imp27_seed/unseen_mean": ur["mean_reward"],
                "imp27_seed/unseen_sh": ur["mean_shortfall_kwh"],
            })

    test_agg = _agg_multi_seed(test_runs)
    unseen_agg = _agg_multi_seed(unseen_runs)
    out_dir = REPO_ROOT / "results" / "v5_imp27"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dynamic_shield_params": dyn_kw,
        "solvers_eval": solvers_eval,
        "best_hp_config": best_cfg,
        "hpo_val_mean": round(float(hpo_res["val_score_mean"]), 4),
        "hpo_val_std": round(float(hpo_res["val_score_std"]), 4),
        "reserve_guided_td3_agc_test_0_4_agg": test_agg,
        "reserve_guided_td3_agc_unseen_10_14_agg": unseen_agg,
        "per_train_seed_test": test_runs,
        "per_train_seed_unseen": unseen_runs,
        "refit_convergences": convs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if sl is not None:
        sl.log({
            "summary_imp27/causal_agc_milp_test": solvers_eval["CausalAGC-ReserveMax+DynShield (Imp-27b)"]["test_0_4"]["mean_reward"],
            "summary_imp27/causal_agc_milp_unseen": solvers_eval["CausalAGC-ReserveMax+DynShield (Imp-27b)"]["unseen_10_14"]["mean_reward"],
            "summary_imp27/rl_agc_test_mean": test_agg["mean"],
            "summary_imp27/rl_agc_test_sh": test_agg["mean_shortfall"],
            "summary_imp27/rl_agc_unseen_mean": unseen_agg["mean"],
            "summary_imp27/rl_agc_unseen_sh": unseen_agg["mean_shortfall"],
        })
        sl.finish()

    print("\n=== FINAL IMP-27 SUMMARY ===")
    print(f"CausalAGC-ReserveMax+DynShield Test   : {solvers_eval['CausalAGC-ReserveMax+DynShield (Imp-27b)']['test_0_4']['mean_reward']:.2f} ± {solvers_eval['CausalAGC-ReserveMax+DynShield (Imp-27b)']['test_0_4']['std_reward']:.2f} (sh={solvers_eval['CausalAGC-ReserveMax+DynShield (Imp-27b)']['test_0_4']['mean_shortfall_kwh']:.4f})")
    print(f"CausalAGC-ReserveMax+DynShield Unseen : {solvers_eval['CausalAGC-ReserveMax+DynShield (Imp-27b)']['unseen_10_14']['mean_reward']:.2f} ± {solvers_eval['CausalAGC-ReserveMax+DynShield (Imp-27b)']['unseen_10_14']['std_reward']:.2f} (sh={solvers_eval['CausalAGC-ReserveMax+DynShield (Imp-27b)']['unseen_10_14']['mean_shortfall_kwh']:.4f})")
    print(f"Reserve-Guided-TD3-AGC Test(0..4)     : {test_agg['mean']:.2f} ± {test_agg['std']:.2f} (CVaR={test_agg['cvar_20']:.2f}, sh={test_agg['mean_shortfall']:.5f})")
    print(f"Reserve-Guided-TD3-AGC Unseen(10..14) : {unseen_agg['mean']:.2f} ± {unseen_agg['std']:.2f} (CVaR={unseen_agg['cvar_20']:.2f}, sh={unseen_agg['mean_shortfall']:.5f})")
    print(f"Saved: {out_dir / 'report.json'} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
