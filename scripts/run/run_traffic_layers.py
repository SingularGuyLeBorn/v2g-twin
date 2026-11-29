"""T0 / T1 / T2 / T3 阶梯化交通侧独立评测与闭环对照脚本（含 双人群行为检验）。

输出：
- ``results/traffic_layers/report.json``：每层独立交通指标 + 接入 ``V2GEnv`` (MPC) 的电网/调度指标
- ``results/traffic_layers/traffic_profiles.png``：到达/启充分布、排队与路网拥堵指标对比图
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from v2g.core.contracts import TrafficRequest  # noqa: E402
from v2g.problem.env import V2GEnv, load_day  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.algorithms.mpc import MPCPolicy  # noqa: E402
from v2g.traffic import generate_traffic_fleet  # noqa: E402


def main():
    """入口：T0-T3 交通层逐级耦合对比。"""
    day = load_day()
    zone_buses = (6, 18, 30)
    req_base = TrafficRequest(
        n_ev=20, seed=0, zone_buses=zone_buses,
        price_buy=tuple(day.price_buy),
        base_price_buy=tuple(day.price_buy),
    )
    req_peak = TrafficRequest(
        n_ev=20, seed=0, zone_buses=zone_buses,
        price_buy=tuple(day.price_buy * 1.6),
        base_price_buy=tuple(day.price_buy),
    )

    layers = ("T0", "T1", "T2", "T3")
    report_layers = {}
    hists = {}

    for layer in layers:
        resp = generate_traffic_fleet(layer, req_base)
        resp_hi = generate_traffic_fleet(layer, req_peak)
        hists[layer] = resp.arrival_hist

        env = V2GEnv(seed=0, n_ev=len(resp.fleet), zone_buses=zone_buses)
        env.fleet = resp.fleet
        env.n_ev = len(resp.fleet)
        run_episode(env, MPCPolicy(env.day))

        report_layers[layer] = {
            "traffic_metrics": {
                "active_ev": len(resp.fleet),
                "participation_rate": resp.participation_rate,
                "participation_rate_high_price": resp_hi.participation_rate,
                "mean_arrival_step": round(resp.mean_arrival_step, 3),
                "mean_dwell_steps": round(resp.mean_dwell_steps, 3),
                "mean_wait_min": resp.mean_wait_min,
                "max_queue_len": resp.max_queue_len,
                "road_density_veh_per_km": resp.road_density_veh_per_km,
                "congestion_index": resp.congestion_index,
                "bus_shares": resp.bus_shares,
            },
            "grid_mpc_metrics": {
                "reward": round(env.ledger["reward"], 4),
                "energy_cost": round(env.ledger["energy_cost"], 4),
                "aging_cost": round(env.ledger["aging_cost"], 4),
                "shortfall_kwh": round(env.ledger["shortfall_kwh"], 4),
                "v_min": round(min(h["v_min"] for h in env.history), 5),
                "v_max": round(max(h["v_max"] for h in env.history), 5),
            },
        }

    out_dir = REPO_ROOT / "results" / "traffic_layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps({"layers": report_layers}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    hours = np.arange(96) * 0.25
    for layer, col in zip(layers, ["#555555", "#185fa5", "#854f0b", "#0f6e56"]):
        axes[0].plot(hours, hists[layer], label=layer, color=col, linewidth=1.8)
    axes[0].set_xlim(4, 16)
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Effective Plug-in / Arriving EVs per 15-min")
    axes[0].set_title("T0-T3 Dual-Group Plug-in & Arrival Shift")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    waits = [report_layers[l]["traffic_metrics"]["mean_wait_min"] for l in layers]
    rewards = [report_layers[l]["grid_mpc_metrics"]["reward"] for l in layers]
    ax2 = axes[1].twinx()
    axes[1].bar(np.arange(4) - 0.18, waits, width=0.35, color="#d97706", label="Mean wait (min)")
    ax2.bar(np.arange(4) + 0.18, rewards, width=0.35, color="#185fa5", label="MPC Reward")
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(layers)
    axes[1].set_ylabel("Mean Wait (min)", color="#d97706")
    ax2.set_ylabel("MPC Reward (Yuan)", color="#185fa5")
    axes[1].set_title("Traffic Delay vs Grid MPC Reward")
    fig.tight_layout()
    fig.savefig(out_dir / "traffic_profiles.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report_layers, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
