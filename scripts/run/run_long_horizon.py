"""Step 5：30 天跨日长周期验证（场景日×30 + 公开 30 天）与统计显著性检验。

比较：Rule、DP-MPC、Rolling-MILP、以及集成 B2(PG-Mamba)+B3(日历老化)+T3(CTM) 的全栈模型，
并在 30 天逐日配对样本与多种子横评上执行 Wilcoxon 符号秩检验、配对 t 检验与 95% Bootstrap 置信区间。

输出：``results/stats_and_30d/report.json`` 与 ``results/stats_and_30d/multiday_30d.png``。
"""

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
from scipy import stats  # noqa: E402

from v2g.problem.env import V2GEnv, load_days  # noqa: E402
from v2g.experiments import run_multiday  # noqa: E402
from v2g.battery.mamba_soh import MambaSohObserver, load_seq_sessions  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402
from v2g.algorithms.solvers import RollingMILPPolicy  # noqa: E402


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 0):
    """自助法置信区间。"""
    rng = np.random.RandomState(seed)
    means = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(n_boot)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def paired_tests(a, b):
    """配对显著性检验（Wilcoxon/符号检验）。"""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    diff = xa - xb
    t_stat, p_t = stats.ttest_rel(xa, xb)
    try:
        w_stat, p_w = stats.wilcoxon(diff)
    except ValueError:
        w_stat, p_w = 0.0, 1.0
    return {
        "mean_diff": round(float(np.mean(diff)), 4),
        "ci_95_bootstrap": bootstrap_ci(diff),
        "t_stat": round(float(t_stat), 4),
        "p_ttest": float(f"{p_t:.3e}"),
        "w_stat": round(float(w_stat), 4),
        "p_wilcoxon": float(f"{p_w:.3e}"),
    }


def run_integrated_30d(policy_factory, days=30, seed=0, day_profiles=None):
    """跑 30 天集成闭环并逐日记录。"""
    pg_ckpt = REPO_ROOT / "data" / "pg_mamba_soh_387.pt"
    mamba_obs = MambaSohObserver(ckpt_path=pg_ckpt, device="cpu")
    sessions = load_seq_sessions()
    env = V2GEnv(
        seed=seed, n_ev=20, soh_observer=mamba_obs, soh_sessions=sessions,
        calendar_aging=True, chemistry="NMC", traffic_layer="T3",
        zone_buses=(6, 18, 30),
    )
    soh, damage, rows = None, None, []
    for day in range(days):
        if day_profiles is not None:
            env.day = day_profiles[day % len(day_profiles)]
            env._grid_interval_cache = {}
        env.reset(seed=seed + day, soh=soh, damage_pct=damage)
        pol = policy_factory(env, day)
        done = False
        obs = env._observation()
        while not done:
            obs, _, done, _ = env.step(pol.act(obs))
        soh = [s.h for s in env.states]
        damage = [s.damage_pct for s in env.states]
        rows.append({
            "day": day,
            "reward": round(env.ledger["reward"], 6),
            "aging_cost": round(env.ledger["aging_cost"], 6),
            "shortfall_kwh": round(env.ledger["shortfall_kwh"], 6),
            "mean_soh": round(float(np.mean(soh)), 8),
            "cum_damage_pct": round(float(np.mean(damage)), 6),
        })
    return rows


def summarize_30d(rows, env_final=None):
    """汇总 30 天统计。"""
    if env_final is not None:
        soh_loss = float(np.mean([s.damage_pct for s in env_final.states]))
    elif "cum_damage_pct" in rows[-1]:
        soh_loss = float(rows[-1]["cum_damage_pct"])
    else:
        soh_loss = float((rows[0]["mean_soh"] - rows[-1]["mean_soh"]) * 100.0)
    return {
        "reward_sum": round(float(sum(r["reward"] for r in rows)), 3),
        "aging_cost_sum": round(float(sum(r["aging_cost"] for r in rows)), 3),
        "shortfall_sum_kwh": round(float(sum(r["shortfall_kwh"] for r in rows)), 4),
        "soh_loss_pct": round(soh_loss, 5),
        "final_mean_soh": rows[-1]["mean_soh"],
    }


def main():
    """入口：长周期统计检验与 30 天对照。"""
    t0 = time.perf_counter()
    public_days = load_days()

    # 1. 场景日 × 30 天
    scen_rule, env_sr = run_multiday(lambda e, d: RuleBasedPolicy(), days=30, seed=0)
    scen_mpc, env_sm = run_multiday(lambda e, d: MPCPolicy(e.day), days=30, seed=0)
    scen_milp, env_s4 = run_multiday(lambda e, d: RollingMILPPolicy(e.day, horizon=8), days=30, seed=0)
    scen_full_mpc = run_integrated_30d(lambda e, d: MPCPolicy(e.day), days=30, seed=0)
    scen_full_milp = run_integrated_30d(lambda e, d: RollingMILPPolicy(e.day, horizon=8), days=30, seed=0)

    # 2. 公开 30 天 (OPSD/Open-Meteo)
    pub_rule, env_pr = run_multiday(lambda e, d: RuleBasedPolicy(), days=30, seed=0, day_profiles=public_days)
    pub_mpc, env_pm = run_multiday(lambda e, d: MPCPolicy(e.day), days=30, seed=0, day_profiles=public_days)
    pub_milp, env_p4 = run_multiday(lambda e, d: RollingMILPPolicy(e.day, horizon=8), days=30, seed=0, day_profiles=public_days)

    stats_tests = {
        "30d_scenario_Imp4_vs_DPMPC": paired_tests(
            [r["reward"] for r in scen_milp], [r["reward"] for r in scen_mpc]
        ),
        "30d_scenario_Imp4_vs_Rule": paired_tests(
            [r["reward"] for r in scen_milp], [r["reward"] for r in scen_rule]
        ),
        "30d_public_Imp4_vs_DPMPC": paired_tests(
            [r["reward"] for r in pub_milp], [r["reward"] for r in pub_mpc]
        ),
        "30d_full_stack_Imp4_vs_MPC": paired_tests(
            [r["reward"] for r in scen_full_milp], [r["reward"] for r in scen_full_mpc]
        ),
    }

    # 若 G3/Solvers 报告已就绪，补充多策略配对显著性检验
    sol_p = REPO_ROOT / "results" / "solvers" / "report.json"
    if sol_p.exists():
        sol = json.loads(sol_p.read_text(encoding="utf-8"))
        stats_tests["5seed_Imp4_vs_StdMILP"] = paired_tests(
            [r["reward"] for r in sol["Rolling-MILP"]["per_seed"]],
            [r["reward"] for r in sol["Std-MILP"]["per_seed"]],
        )
        stats_tests["5seed_Imp4_vs_DPMPC"] = paired_tests(
            [r["reward"] for r in sol["Rolling-MILP"]["per_seed"]],
            [r["reward"] for r in sol["DP-MPC"]["per_seed"]],
        )

    rl_p = REPO_ROOT / "results" / "rl" / "report.json"
    if rl_p.exists():
        rl = json.loads(rl_p.read_text(encoding="utf-8"))
        k_warmsac = "ShieldedWarmSAC"
        k_sac = "SAC-Full"
        if k_warmsac in rl and k_sac in rl:
            key_list = "per_eval" if "per_eval" in rl[k_warmsac] else "per_seed"
            if len(rl[k_warmsac][key_list]) == len(rl[k_sac][key_list]):
                stats_tests["DRL_Imp6_vs_SACFull"] = paired_tests(
                    [r["reward"] for r in rl[k_warmsac][key_list]],
                    [r["reward"] for r in rl[k_sac][key_list]],
                )

    report = {
        "scenario_30d": {
            "Rule": summarize_30d(scen_rule, env_sr),
            "DP-MPC": summarize_30d(scen_mpc, env_sm),
            "Rolling-MILP": summarize_30d(scen_milp, env_s4),
            "FullStack(B2+B3+T3)+MPC": summarize_30d(scen_full_mpc),
            "FullStack(B2+B3+T3)+Imp4": summarize_30d(scen_full_milp),
        },
        "public_30d": {
            "Rule": summarize_30d(pub_rule, env_pr),
            "DP-MPC": summarize_30d(pub_mpc, env_pm),
            "Rolling-MILP": summarize_30d(pub_milp, env_p4),
        },
        "statistical_tests": stats_tests,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_dir = REPO_ROOT / "results" / "stats_and_30d"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    days_x = np.arange(1, 31)
    axes[0].plot(days_x, np.cumsum([r["reward"] for r in scen_rule]), label="Rule", color="#777")
    axes[0].plot(days_x, np.cumsum([r["reward"] for r in scen_mpc]), label="DP-MPC", color="#185fa5")
    axes[0].plot(days_x, np.cumsum([r["reward"] for r in scen_milp]), label="Rolling-MILP", color="#0f6e56", linewidth=2)
    axes[0].set_xlabel("Day")
    axes[0].set_ylabel("Cumulative 30-Day Reward (Yuan)")
    axes[0].set_title("30-Day Scenario Cumulative Reward")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(days_x, [r["mean_soh"] for r in scen_rule], label="Rule", color="#777")
    axes[1].plot(days_x, [r["mean_soh"] for r in scen_mpc], label="DP-MPC", color="#185fa5")
    axes[1].plot(days_x, [r["mean_soh"] for r in scen_milp], label="Rolling-MILP", color="#0f6e56", linewidth=2)
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Fleet Mean SOH")
    axes[1].set_title("30-Day Cumulative Battery SOH Trajectory")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "multiday_30d.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
