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
    """加载各 RL 家族逐种子训练曲线，返回 {家族名: {episode: [各种子 reward]}}。

    优先读重训的长程收敛曲线（results/training_curves/curves.json，
    GPU 3 种子、训到平台期收敛）；不存在时回退到 swanlog 历史日志。
    """
    retrain = RES_DIR / "training_curves" / "curves.json"
    if retrain.exists():
        data = json.loads(retrain.read_text(encoding="utf-8"))["rl"]
        fams = {}
        for fam, by_seed in data.items():
            for series in by_seed.values():
                for ep, val in enumerate(series):
                    fams.setdefault(fam, {}).setdefault(ep, []).append(float(val))
        return fams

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
    """加载进化算法多种子收敛曲线，返回 {算法: {评估序号: [各种子最优 reward]}}。

    优先读重训的 3 种子大预算曲线（results/training_curves/curves.json）；
    不存在时回退到单种子小预算缓存（results/heuristics/curves_cache.json）。
    """
    retrain = RES_DIR / "training_curves" / "curves.json"
    if retrain.exists():
        data = json.loads(retrain.read_text(encoding="utf-8"))["heur"]
        out = {}
        for name, by_seed in data.items():
            for series in by_seed.values():
                for i, val in enumerate(series):
                    out.setdefault(name, {}).setdefault(i, []).append(float(val))
        return out

    cache = RES_DIR / "heuristics" / "curves_cache.json"
    if cache.exists():
        old = json.loads(cache.read_text(encoding="utf-8"))
        return {k: {i: [v] for i, v in enumerate(series)} for k, series in old.items()}
    return {}


def render_training_curves():
    """训练过程三联图：(a) RL 学习曲线 (b) 进化收敛 (c) NSGA-III Pareto 前沿。"""
    fams = _load_rl_family_curves()
    heur = _load_or_run_heuristic_curves()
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

    # (b) 进化算法：多种子历史最优 reward vs 评估次数（均值 ± 标准差）
    ax = axes[1]
    ea_styles = {
        "PSO": ("#64748b", "o"), "GA": ("#94a3b8", "s"), "DE": ("#d97706", "^"),
        "SA": ("#7c3aed", "v"), "CMA-ES": ("#0f766e", "D"),
        "SA-CMA-ES": ("#be123c", "P"), "DE-Adaptive": ("#1d4ed8", "X"),
    }
    for name, (color, mk) in ea_styles.items():
        if name not in heur:
            continue
        by_eval = heur[name]
        xs = sorted(by_eval.keys())
        mean = [float(np.mean(by_eval[x])) for x in xs]
        std = [float(np.std(by_eval[x])) for x in xs]
        x = np.asarray(xs) + 1
        ax.plot(x, mean, color=color, lw=1.5, marker=mk, ms=3,
                markevery=max(1, len(xs) // 8), label=name)
        ax.fill_between(x, np.array(mean) - np.array(std),
                        np.array(mean) + np.array(std), color=color, alpha=0.12, lw=0)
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
