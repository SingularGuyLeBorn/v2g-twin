"""4 s AGC 跟踪分析：规则与 MPC 的备用申报在秒级信号下的误差。

运行：python scripts/run/run_agc_tracking.py
输出：results/agc/summary.json、tracking.png
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from v2g.problem.agc import track_day  # noqa: E402
from v2g.problem.env import V2GEnv  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.algorithms.policy import RuleBasedPolicy  # noqa: E402


def parse_args():
    """解析爬坡率/信号种子等参数。"""
    parser = argparse.ArgumentParser(description="4 s AGC 跟踪")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--out", default="results/agc")
    return parser.parse_args()


def main():
    """把 96 步调度结果展开成 4 s AGC 跟踪并输出误差指标。"""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ramp_kw_per_s = args.n_ev * 4.0 / 900.0

    results = {}
    curves = {}
    for name, make_policy in (
        ("rule", lambda env: RuleBasedPolicy()),
        ("mpc", lambda env: MPCPolicy(env.day)),
    ):
        env = V2GEnv(seed=args.seed, n_ev=args.n_ev)
        policy = make_policy(env)
        run_episode(env, policy)
        metrics = track_day(env.history, ramp_kw_per_s=ramp_kw_per_s,
                            seed=args.seed)
        curves[name] = metrics
        results[name] = {
            key: round(float(value), 6)
            for key, value in metrics.items()
            if key not in ("command", "actual")
        }
        results[name]["ramp_kw_per_s"] = round(ramp_kw_per_s, 6)

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    window = int(600 / 4)  # 前 10 min
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for name in ("rule", "mpc"):
        curve = curves[name]
        t = range(window)
        axes[0].plot(t, curve["command"][:window], label=name + " command")
        axes[0].plot(t, curve["actual"][:window], linestyle="--", label=name + " actual")
        error = curve["command"][:window] - curve["actual"][:window]
        axes[1].plot(t, error, label=name + " error")
    axes[0].set_ylabel("zone power (kW)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("tracking error (kW)")
    axes[1].set_xlabel("4 s step (first 10 min)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "tracking.png", dpi=150)
    plt.close(fig)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
