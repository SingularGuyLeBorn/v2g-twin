"""真实开源多源验证（PJM RegD 2s/15m + PJM RT 电价 + 深圳 UrbanEV 充电价/负荷）。

对比合成场景与三项真实公开实测流在闭环中的表现：
1. 生成轻量可离线复现切片 ``data/real_public_case_v5.csv``（96 步）与 ``data/pjm_regd_4s.csv``（21600 步）；
2. 在 **Real PJM RegD + PJM RT** 与 **Real PJM RegD + UrbanEV 深圳真实零售价/到达需求** 两组真实驱动日上，
   验证 ``Rolling-MILP (H=8)``、``ReserveMax-MILP+DynShield`` 与 ``CausalAGC-ReserveMax+DynShield``；
3. 验证真实 4 s PJM RegD 高频调频波形下，纯 EV 车队与混合 BESS的跟踪误差跃升。

输出：``results/real_public/report.json``。
"""

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from v2g.problem.agc import track_day, track_day_hybrid_bess  # noqa: E402
from v2g.problem.env import DayProfile, V2GEnv, load_day  # noqa: E402
from v2g.experiments import run_episode  # noqa: E402
from v2g.core.model import STEPS_PER_DAY  # noqa: E402
from v2g.algorithms.solvers import (  # noqa: E402
    CausalAGCReserveMaxMILPPolicy,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
)


def build_real_fixtures() -> tuple[Path, Path]:
    """从原始公开数据构建 PJM/UrbanEV 评测切片。"""
    raw_dir = REPO_ROOT / "data_raw" / "public_v5"
    out_case = REPO_ROOT / "data" / "real_public_case_v5.csv"
    out_4s = REPO_ROOT / "data" / "pjm_regd_4s.csv"

    if (raw_dir / "pjm_regd_day21.csv").exists() and (raw_dir / "pjm_rt_2022_07.csv").exists():
        regd_2s = np.loadtxt(raw_dir / "pjm_regd_day21.csv", comments="#")
        # 2s -> 4s 平均重采样（21600 点 = 24h * 900 点/h）
        regd_4s = regd_2s[: 21600 * 2].reshape(21600, 2).mean(axis=1)
        np.savetxt(out_4s, regd_4s, fmt="%.6f", header="regd_4s", comments="")
        regd_15m = regd_2s[: 96 * 450].reshape(96, 450).mean(axis=1)

        # PJM 2022-07 第 15 日（夏季典型高波动日）24 小时 RT 电价（$/MWh -> CNY/kWh 按 ~7.0/1000，并限幅保障数值域）
        with open(raw_dir / "pjm_rt_2022_07.csv", newline="", encoding="utf-8") as f:
            rt_rows = list(csv.DictReader(f))
        day15_usd = np.array([float(r["price_usd_per_mwh"]) for r in rt_rows[14 * 24 : 15 * 24]], dtype=float)
        pjm_cny_96 = np.repeat(np.clip(day15_usd * 7.0 / 1000.0, 0.15, 2.50), 4)

        # 深圳 UrbanEV 2022-09-01 平均站级零售电价与真实充电量曲线（前 24 小时，275 站均值）
        def _read_urbanev_day(fname: str) -> np.ndarray:
            with open(raw_dir / fname, newline="", encoding="utf-8") as f:
                rdr = csv.reader(f)
                next(rdr)
                vals = []
                for idx, row in enumerate(rdr):
                    if idx >= 24:
                        break
                    nums = [float(x) for x in row[1:] if x != ""]
                    vals.append(float(np.mean(nums)))
            return np.asarray(vals, dtype=float)

        ep_24 = _read_urbanev_day("urbanev_e_price.csv")
        vol_24 = _read_urbanev_day("urbanev_volume.csv")
        dur_24 = _read_urbanev_day("urbanev_duration.csv")
        urb_price_96 = np.repeat(ep_24, 4)
        vol_96 = np.repeat(vol_24, 4)
        dur_96 = np.repeat(dur_24, 4)
        vol_norm_96 = vol_96 / max(1e-6, float(np.max(vol_96)))

        with open(out_case, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "pjm_regd_15m", "pjm_rt_cny_kwh", "urbanev_price_cny_kwh", "urbanev_vol_norm", "urbanev_kw_per_pile"])
            for k in range(STEPS_PER_DAY):
                kw_pile = float(vol_96[k] / max(1e-6, dur_96[k]))
                w.writerow([
                    k,
                    f"{regd_15m[k]:.6f}",
                    f"{pjm_cny_96[k]:.5f}",
                    f"{urb_price_96[k]:.5f}",
                    f"{vol_norm_96[k]:.5f}",
                    f"{kw_pile:.4f}",
                ])
    return out_case, out_4s


def load_real_public_suite() -> dict:
    """加载真实多源数据套件（供其他脚本复用）。"""
    case_path, regd4s_path = build_real_fixtures()
    with open(case_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {
        "pjm_regd_15m": np.array([float(r["pjm_regd_15m"]) for r in rows], dtype=float),
        "pjm_rt_cny_kwh": np.array([float(r["pjm_rt_cny_kwh"]) for r in rows], dtype=float),
        "urbanev_price_cny_kwh": np.array([float(r["urbanev_price_cny_kwh"]) for r in rows], dtype=float),
        "urbanev_vol_norm": np.array([float(r["urbanev_vol_norm"]) for r in rows], dtype=float),
        "urbanev_kw_per_pile": np.array([float(r["urbanev_kw_per_pile"]) for r in rows], dtype=float),
        "pjm_regd_4s": np.loadtxt(regd4s_path, comments="#", skiprows=1),
    }


def main():
    """入口：真实 PJM RegD/RT + UrbanEV 验证。"""
    suite = load_real_public_suite()
    base_pub = load_day(filename="day_public.csv")
    dyn_kw = dict(robust_tube=True, dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.08)

    cases = {
        "PJM_RegD_Plus_PJM_RT": DayProfile(
            load_mult=base_pub.load_mult.copy(),
            pv_kw=base_pub.pv_kw.copy(),
            temp_c=base_pub.temp_c.copy(),
            price_buy=suite["pjm_rt_cny_kwh"].copy(),
            price_sell=0.80 * suite["pjm_rt_cny_kwh"],
            reserve_price=base_pub.reserve_price.copy(),
            agc=suite["pjm_regd_15m"].copy(),
        ),
        "PJM_RegD_Plus_UrbanEV_Shenzhen": DayProfile(
            load_mult=np.clip(0.40 + 0.20 * suite["urbanev_vol_norm"], 0.40, 0.60),
            pv_kw=base_pub.pv_kw.copy(),
            temp_c=base_pub.temp_c.copy(),
            price_buy=suite["urbanev_price_cny_kwh"].copy(),
            price_sell=0.80 * suite["urbanev_price_cny_kwh"],
            reserve_price=base_pub.reserve_price.copy(),
            agc=suite["pjm_regd_15m"].copy(),
        ),
    }

    report = {
        "data_stats": {
            "pjm_regd_15m_min": round(float(suite["pjm_regd_15m"].min()), 4),
            "pjm_regd_15m_max": round(float(suite["pjm_regd_15m"].max()), 4),
            "pjm_regd_4s_std": round(float(suite["pjm_regd_4s"].std()), 4),
            "pjm_rt_cny_range": [round(float(suite["pjm_rt_cny_kwh"].min()), 4), round(float(suite["pjm_rt_cny_kwh"].max()), 4)],
            "urbanev_price_range": [round(float(suite["urbanev_price_cny_kwh"].min()), 4), round(float(suite["urbanev_price_cny_kwh"].max()), 4)],
            "urbanev_mean_kw_per_pile": round(float(suite["urbanev_kw_per_pile"].mean()), 3),
        },
        "benchmarks": {},
    }

    for cname, day_prof in cases.items():
        report["benchmarks"][cname] = {}
        print(f"\n=== Real Public Case: {cname} ===", flush=True)
        for pol_name, builder, e_kw in [
            ("Rolling-MILP (H=8)", lambda e: RollingMILPPolicy(e.day, horizon=8), {}),
            ("ReserveMax+DynShield", lambda e: ReserveMaxMILPPolicy(e.day, horizon=10), dyn_kw),
            ("CausalAGC-ReserveMax+DynShield", lambda e: CausalAGCReserveMaxMILPPolicy(e.day, horizon=10), dyn_kw),
        ]:
            rews, engs, ages, ress, shs = [], [], [], [], []
            for sd in range(5):
                env = V2GEnv(seed=sd, n_ev=20, public=False, **e_kw)
                env.day = day_prof
                run_episode(env, builder(env))
                rews.append(float(env.ledger["reward"]))
                engs.append(float(env.ledger["energy_cost"]))
                ages.append(float(env.ledger["aging_cost"]))
                ress.append(float(env.ledger["reserve_revenue"]))
                shs.append(float(env.ledger["shortfall_kwh"]))
            rec = {
                "mean_reward": round(float(np.mean(rews)), 3),
                "std_reward": round(float(np.std(rews)), 3),
                "mean_energy_cost": round(float(np.mean(engs)), 3),
                "mean_aging": round(float(np.mean(ages)), 3),
                "mean_reserve_rev": round(float(np.mean(ress)), 3),
                "mean_shortfall_kwh": round(float(np.mean(shs)), 5),
                "per_seed": [round(x, 3) for x in rews],
            }
            report["benchmarks"][cname][pol_name] = rec
            print(
                f"  {pol_name:42s}: rew={rec['mean_reward']:.2f}±{rec['std_reward']:.2f} "
                f"(eng={rec['mean_energy_cost']:.1f}, age={rec['mean_aging']:.1f}, res={rec['mean_reserve_rev']:.1f}, sh={rec['mean_shortfall_kwh']:.4f})",
                flush=True,
            )

    # 真实 4s PJM RegD 高频跟踪复核（直接调用 v2g.agc 统一引擎）
    env_ref = V2GEnv(seed=0, n_ev=20, public=False, **dyn_kw)
    env_ref.day = cases["PJM_RegD_Plus_UrbanEV_Shenzhen"]
    run_episode(env_ref, CausalAGCReserveMaxMILPPolicy(env_ref.day, horizon=10))
    ramp_4s = sum(ev.ramp_kw_per_step for ev in env_ref.fleet) / 900.0
    pjm_4s = suite["pjm_regd_4s"]

    ev_tr = track_day(env_ref.history, ramp_kw_per_s=ramp_4s, agc_signal=pjm_4s)
    bess_tr = track_day_hybrid_bess(
        env_ref.history, ramp_kw_per_s=ramp_4s, bess_power_kw=75.0, bess_kwh=25.0, agc_signal=pjm_4s
    )
    report["real_pjm_4s_tracking"] = {
        "ev_only": {"nrmse": round(ev_tr["normalized_rms"], 4), "sat_pct": round(100.0 * ev_tr["saturation_fraction"], 2)},
        "ev_plus_bess_75kw": {"nrmse": round(bess_tr["normalized_rms"], 4), "sat_pct": round(100.0 * bess_tr["saturation_fraction"], 2)},
    }
    print(f"\n=== Real 4s PJM RegD Tracking: EV Only={report['real_pjm_4s_tracking']['ev_only']} | EV+BESS={report['real_pjm_4s_tracking']['ev_plus_bess_75kw']} ===")

    out_dir = REPO_ROOT / "results" / "real_public"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
