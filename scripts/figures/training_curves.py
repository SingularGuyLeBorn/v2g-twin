"""训练过程曲线图：RL 学习曲线、进化算法收敛与多目标 Pareto 前沿。

数学规划族（MILP/MPC/DP）是一次性求解器，不存在随训练步数变化的
reward 曲线，因此不参与本图；它们的对比在耗时-收益散点图（solvers_comparison）。
"""

import json
from pathlib import Path

from .common import *  # noqa: F401,F403

RL_FIG_COLORS = {
    "PPO": "#64748b",
    "TD3": "#1d4ed8",
    "SAC-Full": "#0f766e",
    "QR-DQN": "#d97706",
    "GRU-IQN": "#7c3aed",
    "ShieldedWarmSAC": "#be123c",
    "Residual-MILP-PPO": "#0369a1",
}


def _load_rl_family_curves():
    """从 swanlog 本地日志抽取各 RL 家族逐种子训练曲线。

    返回 {家族名: {step: [各种子 reward]}}；家族名剥离历史版本后缀。
    """
    from scripts.replay_swanlab_curves import _extract_swanlab_curves

    files = sorted(REPO_ROOT.glob("swanlog/run-*/run-*.swanlab"))
    raw = _extract_swanlab_curves(files)
    fams = {}
    for step, kv in raw.items():
        for key, val in kv.items():
            fam = key.split("/")[0].replace("curve_", "")
            fam = fam.split(" (")[0]  # 去掉历史版本后缀
            fams.setdefault(fam, {}).setdefault(int(step), []).append(float(val))
    return fams


def _load_or_run_heuristic_curves():
    """读取/重跑小规模进化算法收敛曲线（best reward vs 评估次数）。"""
    cache = RES_DIR / "heuristics" / "curves_cache.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from v2g.algorithms.heuristics import (
        train_cma_es, train_de, train_ga, train_pso, train_sa,
    )
    env = V2GEnv(seed=0, n_ev=20, reward_shaping=False)
    env.reset(seed=0)
    out = {}
    for name, fn in [("PSO", train_pso), ("GA", train_ga), ("DE", train_de),
                     ("SA", train_sa), ("CMA-ES", train_cma_es)]:
        _, curve = fn(env, seed=0)
        out[name] = [float(x) for x in curve]
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def render_training_curves():
    """训练过程三联图：(a) RL 学习曲线 (b) 进化收敛 (c) NSGA-III Pareto 前沿。"""
    fams = _load_rl_family_curves()
    heur = _load_or_run_heuristic_curves()
    ea_cache = json.loads((RES_DIR / "hpo_ea" / "curves_cache.json").read_text(encoding="utf-8"))
    hpo_ea = json.loads((RES_DIR / "hpo_ea" / "report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    # (a) RL 家族：reward vs 训练步（3 种子均值 ± 标准差）
    ax = axes[0]
    for fam, color in RL_FIG_COLORS.items():
        if fam not in fams:
            continue
        steps = sorted(fams[fam].keys())
        mean = [float(np.mean(fams[fam][s])) for s in steps]
        std = [float(np.std(fams[fam][s])) for s in steps]
        ax.plot(steps, mean, color=color, lw=1.6, label=fam)
        ax.fill_between(steps, np.array(mean) - np.array(std),
                        np.array(mean) + np.array(std), color=color, alpha=0.12, lw=0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode reward (yuan)")
    ax.set_title("DRL families: training reward")
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    _clean_grid(ax)
    _panel_tag(ax, "a")

    # (b) 进化算法：最优适应度 vs 评估次数
    ax = axes[1]
    ea_styles = {
        "PSO": ("#64748b", "o"), "GA": ("#94a3b8", "s"), "DE": ("#d97706", "^"),
        "SA": ("#7c3aed", "v"), "CMA-ES": ("#0f766e", "D"),
    }
    for name, (color, mk) in ea_styles.items():
        if name not in heur:
            continue
        c = np.asarray(heur[name], dtype=float)
        best = np.maximum.accumulate(c)  # 历史最优（收益越大越好）
        x = np.arange(1, len(best) + 1)
        ax.plot(x, best, color=color, lw=1.4, marker=mk, ms=3, markevery=max(1, len(best) // 8), label=name)
    for name, key, color in [("SA-CMA-ES", "cma_curve", "#be123c"),
                             ("DE-Adaptive", "de_curve", "#1d4ed8")]:
        c = np.asarray(ea_cache[key], dtype=float)
        best = np.maximum.accumulate(c)
        ax.plot(np.arange(1, len(best) + 1), best, color=color, lw=2.0, ls="--", label=name)
    ax.set_xscale("log")  # CMA-ES 评估次数远多于其他算法，log 轴避免压缩
    ax.set_xlabel("Fitness evaluations (log)")
    ax.set_ylabel("Best reward so far (yuan)")
    ax.set_title("Evolutionary: convergence")
    ax.legend(fontsize=7, frameon=False)
    _clean_grid(ax)
    _panel_tag(ax, "b")

    # (c) 多目标：NSGA-III 三目标 Pareto 前沿（成本-老化 2D 投影，颜色=电压偏移）
    ax = axes[2]
    pts = hpo_ea["NSGA-III"]["pareto_3obj"]
    cost = [p["net_op_cost"] for p in pts]
    soh = [p["soh_loss_pct"] * 100.0 for p in pts]  # 百分点
    vdev = [p["v_dev_pu"] for p in pts]
    sc = ax.scatter(cost, soh, c=vdev, cmap="viridis", s=42, edgecolor="white", lw=0.6, zorder=3)
    order = np.argsort(cost)
    ax.plot(np.asarray(cost)[order], np.asarray(soh)[order], color="#94a3b8", lw=1.0, zorder=2)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Voltage deviation (p.u.)", fontsize=8)
    ax.set_xlabel("Net operating cost (yuan/day)")
    ax.set_ylabel("SOH loss (%)")
    ax.set_title("NSGA-III: 3-objective Pareto front")
    _clean_grid(ax)
    _panel_tag(ax, "c")

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(FIG_DIR / "training_curves.png")
    fig.savefig(RES_DIR / "heuristics" / "training_curves.png")
    plt.close(fig)
