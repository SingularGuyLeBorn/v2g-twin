"""PINN 会话观测器接入闭环。

与完全可观（零偏差）观测器对照：同一批留出电芯会话、同一规则策略。
运行：python scripts/run/run_pinn_soh.py
输出：results/pinn_soh/summary.json、timeseries.csv、per_ev.csv、
soh_tracking.png
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from v2g.experiments import run_pinn_case  # noqa: E402
from v2g.battery.soh import (  # noqa: E402
    PinnSohObserver,
    SohObserver,
    load_soh_sessions,
)


def parse_args():
    """解析输出目录。"""
    parser = argparse.ArgumentParser(description="PINN 会话观测器闭环")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ev", type=int, default=20)
    parser.add_argument("--out", default="results/pinn_soh")
    return parser.parse_args()


def write_timeseries(env_pinn, env_truth, path: Path):
    """落盘逐车 SOH 时间序列 CSV。"""
    fields = [
        "step", "p_total_kw", "price_buy", "mean_soc",
        "mean_soh_pinn", "mean_soh_est_pinn",
        "mean_soh_truth", "mean_soh_est_truth",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for a, b in zip(env_pinn.history, env_truth.history):
            writer.writerow({
                "step": a["step"],
                "p_total_kw": a["p_total_kw"],
                "price_buy": a["price_buy"],
                "mean_soc": a["mean_soc"],
                "mean_soh_pinn": a["mean_soh"],
                "mean_soh_est_pinn": a["mean_soh_est"],
                "mean_soh_truth": b["mean_soh"],
                "mean_soh_est_truth": b["mean_soh_est"],
            })


def write_per_ev(env, path: Path):
    """落盘逐车汇总 CSV。"""
    rows = []
    for i, (ev, state) in enumerate(zip(env.fleet, env.states)):
        session = env.sessions[i]
        rows.append({
            "index": i,
            "cell": session["cell"] if session else "",
            "cycle": session["cycle"] if session else "",
            "true_soh_initial": round(env.soh_init_true[i], 6),
            "est_soh_initial": round(env.soh_init_est[i], 6),
            "initial_error": round(abs(env.soh_init_est[i] - env.soh_init_true[i]), 6),
            "true_soh_final": round(state.h, 6),
            "est_soh_final": round(env.h_est[i], 6),
            "final_error": round(abs(env.h_est[i] - state.h), 6),
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_figure(env_pinn, env_truth, path: Path):
    """绘制 SOH 跟踪图。"""
    steps = [h["step"] for h in env_pinn.history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(steps, [h["mean_soh"] for h in env_pinn.history],
                 color="#185fa5", label="true SOH (PINN run)")
    axes[0].plot(steps, [h["mean_soh_est"] for h in env_pinn.history],
                 color="#a32d2d", linestyle="--", label="PINN estimate")
    axes[0].plot(steps, [h["mean_soh_est"] for h in env_truth.history],
                 color="#0f6e56", linestyle=":", label="fully observed")
    axes[0].set_xlabel("step (15 min)")
    axes[0].set_ylabel("mean SOH")
    axes[0].legend(loc="lower left")
    axes[0].set_title("SOH tracking in closed loop")

    err = [abs(e - t) for e, t in zip(env_pinn.soh_init_est, env_pinn.soh_init_true)]
    axes[1].bar(range(len(err)), err, color="#854f0b")
    axes[1].set_xlabel("EV index")
    axes[1].set_ylabel("initial |error|")
    axes[1].set_title("PINN session estimate error")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """入口：PINN 观测器接入闭环的 SOH 跟踪实验。"""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sessions = load_soh_sessions()

    env_pinn, row_pinn = run_pinn_case(
        seed=args.seed, n_ev=args.n_ev,
        observer=PinnSohObserver(), sessions=sessions,
    )
    env_truth, row_truth = run_pinn_case(
        seed=args.seed, n_ev=args.n_ev,
        observer=SohObserver(), sessions=sessions,
    )

    summary = {
        "dataset": "XJTU 24 cells (PINN4SOH preprocessed, held-out sessions)",
        "sessions": len(sessions),
        "seed": args.seed,
        "n_ev": args.n_ev,
        "pinn": row_pinn,
        "fully_observed": row_truth,
        "total_runtime_s": round(
            row_pinn["runtime_s"] + row_truth["runtime_s"], 3),
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    write_timeseries(env_pinn, env_truth, out / "timeseries.csv")
    write_per_ev(env_pinn, out / "per_ev.csv")
    write_figure(env_pinn, env_truth, out / "soh_tracking.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("outputs:", out.resolve())


if __name__ == "__main__":
    main()
