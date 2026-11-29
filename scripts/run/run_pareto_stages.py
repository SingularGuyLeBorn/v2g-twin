"""D 层：阶梯合并实验、2×2 交互归因、敏感性分析与经济-寿命 Pareto 前沿。

合并序列：
  Stage 0: B1(真值) + T0 + G0(Rule)
  Stage 1: B1(真值) + T0 + G2(DP-MPC)
  Stage 2: B2(PG-Mamba序列观测) + T1(双人群Logit) + G2(DP-MPC)
  Stage 3: + B3(Arrhenius日历老化) + T2(Wardrop均衡)
  Stage 4: + T3(CTM路网交通流) + (健康感知Rolling-MILP)
  Stage 5: 全合并 + (ShieldedWarmSAC) 对照

并产出：
- 2×2 因子归因：(Health Envelope ON/OFF) × (Traffic Feedback T0/T3)
- 经济成本 vs SOH 损失 Pareto 前沿（扫老化惩罚倍率 v_loss_mult）
- 电价与高温热应力敏感性扫描
- 四大家族总榜汇总

输出：``results/causal_pareto/report.json`` 与 ``results/causal_pareto/pareto_and_stages.png``。
"""

import argparse
import json
import sys
import time
from dataclasses import replace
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
from v2g.algorithms.heuristics import train_memetic_health_psode  # noqa: E402
from v2g.battery.mamba_soh import MambaSohObserver, load_seq_sessions  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402
from v2g.algorithms.rl import train_shielded_warm_sac  # noqa: E402
from v2g.algorithms.solvers import RollingMILPPolicy  # noqa: E402


def eval_stage(env_fn, pol_fn, seeds=(0, 1, 2, 3, 4)):
    """评估某一集成阶段的收益。"""
    rewards, agings, energies, reserves, shorts, soh_losses = [], [], [], [], [], []
    for s in seeds:
        env = env_fn(s)
        pol = pol_fn(env, s)
        run_episode(env, pol)
        rewards.append(env.ledger["reward"])
        agings.append(env.ledger["aging_cost"])
        energies.append(env.ledger["energy_cost"])
        reserves.append(env.ledger["reserve_revenue"])
        shorts.append(env.ledger["shortfall_kwh"])
        loss = float(np.mean([st.damage_pct for st in env.states]))
        soh_losses.append(loss)
    return {
        "reward_mean": round(float(np.mean(rewards)), 3),
        "reward_std": round(float(np.std(rewards)), 3),
        "cvar_02": round(cvar(rewards, 0.2), 3),
        "energy_cost_mean": round(float(np.mean(energies)), 3),
        "aging_cost_mean": round(float(np.mean(agings)), 3),
        "reserve_rev_mean": round(float(np.mean(reserves)), 3),
        "shortfall_sum": round(float(np.sum(shorts)), 4),
        "soh_loss_pct_mean": round(float(np.mean(soh_losses)), 5),
    }


def main():
    """入口：分阶段集成（staged merge）与 Pareto 前沿数据生成。"""
    p = argparse.ArgumentParser(description="D: Staged merge & mechanism mining")
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--swanlab-project", default="v2g-twin")
    args = p.parse_args()

    t0 = time.perf_counter()
    seeds = (0, 1, 2, 3, 4)

    pg_ckpt = REPO_ROOT / "data" / "pg_mamba_soh_387.pt"
    mamba_ckpt = pg_ckpt if pg_ckpt.exists() else (REPO_ROOT / "data" / "mamba_soh_387.pt")
    seq_sessions = load_seq_sessions()
    mamba_obs = MambaSohObserver(ckpt_path=mamba_ckpt, device="cpu")

    # 1. 阶梯合并序列
    stages = {}
    stages["S0: B1+T0+Rule"] = eval_stage(
        lambda s: V2GEnv(seed=s, n_ev=20),
        lambda e, s: RuleBasedPolicy(),
        seeds,
    )
    stages["S1: B1+T0+MPC"] = eval_stage(
        lambda s: V2GEnv(seed=s, n_ev=20),
        lambda e, s: MPCPolicy(e.day),
        seeds,
    )
    stages["S2: B2(PG-Mamba)+T1+MPC"] = eval_stage(
        lambda s: V2GEnv(seed=s, n_ev=20, soh_observer=mamba_obs,
                         soh_sessions=seq_sessions, traffic_layer="T1"),
        lambda e, s: MPCPolicy(e.day),
        seeds,
    )
    stages["S3: B2+B3(Cal)+T2+MPC"] = eval_stage(
        lambda s: V2GEnv(seed=s, n_ev=20, soh_observer=mamba_obs,
                         soh_sessions=seq_sessions, calendar_aging=True,
                         chemistry="NMC", traffic_layer="T2",
                         zone_buses=(6, 18, 30)),
        lambda e, s: MPCPolicy(e.day),
        seeds,
    )
    stages["S4: B2+B3+T3+RollingMILP"] = eval_stage(
        lambda s: V2GEnv(seed=s, n_ev=20, soh_observer=mamba_obs,
                         soh_sessions=seq_sessions, calendar_aging=True,
                         chemistry="NMC", traffic_layer="T3",
                         zone_buses=(6, 18, 30)),
        lambda e, s: RollingMILPPolicy(e.day, horizon=8),
        seeds,
    )

    # 预训练 在全合并环境（S5）上的表现
    tr_full = V2GEnv(
        seed=0, n_ev=20, soh_observer=mamba_obs, soh_sessions=seq_sessions,
        calendar_aging=True, chemistry="NMC", traffic_layer="T3",
        zone_buses=(6, 18, 30), reward_shaping=True,
    )
    warm_sac_pol, _ = train_shielded_warm_sac(tr_full, episodes=150, seed=0, device="cuda")
    stages["S5: B2+B3+T3+ShieldedWarmSAC"] = eval_stage(
        lambda s: V2GEnv(seed=s, n_ev=20, soh_observer=mamba_obs,
                         soh_sessions=seq_sessions, calendar_aging=True,
                         chemistry="NMC", traffic_layer="T3",
                         zone_buses=(6, 18, 30)),
        lambda e, s: warm_sac_pol,
        seeds,
    )
    print("Staged merge done.", flush=True)

    # 2. 2×2 交互归因：Health Envelope (ON/OFF) × Traffic Feedback (T0/T3)
    attr_2x2 = {}
    for he in (True, False):
        for tl in ("T0", "T3"):
            key = f"Health={'ON' if he else 'OFF'} | Traffic={tl}"
            attr_2x2[key] = eval_stage(
                lambda s, _he=he, _tl=tl: V2GEnv(
                    seed=s, n_ev=20, health_envelope=_he,
                    aging_price="binned" if _he else "linear",
                    calendar_aging=True, chemistry="NMC",
                    traffic_layer=_tl, zone_buses=(6, 18, 30),
                ),
                lambda e, s: RollingMILPPolicy(e.day, horizon=8),
                seeds,
            )
    # 交互项：([ON,T3] - [OFF,T3]) - ([ON,T0] - [OFF,T0])
    gain_t0 = attr_2x2["Health=ON | Traffic=T0"]["reward_mean"] - attr_2x2["Health=OFF | Traffic=T0"]["reward_mean"]
    gain_t3 = attr_2x2["Health=ON | Traffic=T3"]["reward_mean"] - attr_2x2["Health=OFF | Traffic=T3"]["reward_mean"]
    interaction = round(gain_t3 - gain_t0, 3)

    # 3. 经济-寿命 Pareto 前沿（扫老化价格权重）
    pareto = {}
    v_mults = (0.25, 0.5, 1.0, 2.0, 4.0)
    for label, pol_factory in [
        ("Rule", lambda e, s: RuleBasedPolicy()),
        ("DP-MPC", lambda e, s: MPCPolicy(e.day)),
        ("Rolling-MILP", lambda e, s: RollingMILPPolicy(e.day, horizon=8)),
    ]:
        pts = []
        for vm in v_mults:
            def _make_env(s, _vm=vm):
                e = V2GEnv(seed=s, n_ev=20, calendar_aging=True, chemistry="NMC")
                e.aging = replace(e.aging, v_loss_yuan_per_pct=e.aging.v_loss_yuan_per_pct * _vm)
                return e
            res = eval_stage(_make_env, pol_factory, seeds=(0, 1, 2))
            pts.append({
                "v_loss_mult": vm,
                "net_op_cost": round(res["energy_cost_mean"] - res["reserve_rev_mean"], 3),
                "soh_loss_pct": res["soh_loss_pct_mean"],
                "reward_mean": res["reward_mean"],
            })
        pareto[label] = pts

    # 4. 敏感性扫描（电价倍率 & 环境温度）
    sensitivity = {"price_mult": {}, "temp_shift_c": {}}
    for pm in (0.7, 1.0, 1.4):
        def _env_p(s, _pm=pm):
            e = V2GEnv(seed=s, n_ev=20, calendar_aging=True, traffic_layer="T1")
            e.day.price_buy = e.day.price_buy * _pm
            e.day.price_sell = e.day.price_sell * _pm
            return e
        sensitivity["price_mult"][str(pm)] = eval_stage(
            _env_p, lambda e, s: RollingMILPPolicy(e.day, horizon=8), seeds=(0, 1, 2)
        )
    for dt_c in (0.0, 10.0, 15.0):
        def _env_t(s, _dt=dt_c):
            e = V2GEnv(seed=s, n_ev=20, thermal=True, calendar_aging=True, chemistry="NMC")
            e.day.temp_c = e.day.temp_c + _dt
            return e
        sensitivity["temp_shift_c"][f"+{int(dt_c)}C"] = eval_stage(
            _env_t, lambda e, s: RollingMILPPolicy(e.day, horizon=8), seeds=(0, 1, 2)
        )

    # 汇总各独立模块报告形成全景总榜
    def _load_opt(rel):
        """读取已优化的阶段产物。"""
        fp = REPO_ROOT / rel
        return json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}

    report = {
        "staged_merge": stages,
        "attribution_2x2": {
            "cells": attr_2x2,
            "health_gain_under_T0": round(gain_t0, 3),
            "health_gain_under_T3": round(gain_t3, 3),
            "interaction_T3_minus_T0": interaction,
        },
        "pareto_frontier": pareto,
        "sensitivity": sensitivity,
        "sub_reports_summary": {
            "pg_mamba": _load_opt("results/pg_mamba/report.json"),
            "transfer": _load_opt("results/transfer/report.json").get("methods", {}),
            "solvers": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_seed", "per_eval")}
                          for k, v in _load_opt("results/solvers/report.json").items()},
            "heuristics": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_seed", "per_eval")}
                             for k, v in _load_opt("results/heuristics/report.json").items()},
            "rl": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_seed", "per_eval")}
                      for k, v in _load_opt("results/rl/report.json").items()},
            "stats_and_30d": _load_opt("results/stats_and_30d/report.json"),
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_dir = REPO_ROOT / "results" / "causal_pareto"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    st_names = list(stages.keys())
    st_rew = [stages[k]["reward_mean"] for k in st_names]
    axes[0].barh(range(len(st_names)), st_rew, color=["#6b7280", "#185fa5", "#2563eb", "#854f0b", "#0f6e56", "#047857"])
    axes[0].set_yticks(range(len(st_names)))
    axes[0].set_yticklabels(st_names, fontsize=8)
    axes[0].set_xlabel("5-Seed Mean Reward (Yuan, higher is better)")
    axes[0].set_title("Staged Integration Progression (S0 -> S5)")
    axes[0].grid(axis="x", alpha=0.3)

    for label, col, mk in [
        ("Rule", "#777777", "s"),
        ("DP-MPC", "#185fa5", "o"),
        ("Rolling-MILP", "#0f6e56", "^"),
    ]:
        xs = [pt["soh_loss_pct"] for pt in pareto[label]]
        ys = [pt["net_op_cost"] for pt in pareto[label]]
        axes[1].plot(xs, ys, marker=mk, linewidth=1.8, color=col, label=label)
    axes[1].set_xlabel("Mean Daily SOH Loss (%-pt, incl. Calendar Aging)")
    axes[1].set_ylabel("Net Energy + Reserve Cost (Yuan)")
    axes[1].set_title("Economic Cost vs Battery Degradation Pareto Frontier")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "pareto_and_stages.png", dpi=150)
    plt.close(fig)

    if args.swanlab:
        import swanlab
        swanlab.init(
            project=args.swanlab_project,
            experiment_name="d_staged_merge_mining",
            config={"seeds": list(seeds), "v_mults": list(v_mults)},
        )
        for k, v in stages.items():
            tag = k.split(":")[0]
            swanlab.log({f"stage_reward/{tag}": v["reward_mean"],
                         f"stage_aging/{tag}": v["aging_cost_mean"]})
        swanlab.log({
            "attr/health_gain_T0": gain_t0,
            "attr/health_gain_T3": gain_t3,
            "attr/interaction": interaction,
        })
        swanlab.finish()

    print("Staged merge & mining completed ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
