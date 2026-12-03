"""统一闭环运行时装配与评测引擎（runtime 层：连接 problem 与 solvers 的运行入口）。

运行约定：
- 独立统计纯策略推理耗时 (policy_ms_mean / policy_ms_p95) 与环境步进耗时 (env_ms_mean)；
- 区分 259 训练日 / 106 独立测试日，结果附带 ProblemSpec 序列化签名与 split 标签；
- 闭环向 policy.act(obs) 传入因果 Observation 契约。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.protocols import Policy
from ..problem.dispatch.annual_data_loader import SEASON_NAMES
from ..problem.dispatch.edge_workload import compute_service_power_kw
from ..problem.dispatch.instance import AnnualCoupledDispatchEnv, SingleStationDispatchEnv
from .evaluate import compute_upper_cvar


def evaluate_annual_closed_loop(
    env: AnnualCoupledDispatchEnv,
    policy: Policy,
    days: Sequence[int],
    *,
    reset_annual: bool = True,
    init_soh: float = 0.97,
    seed: int = 0,
    action_mode: str = "physical",  # "physical" | "rl_norm"
    record_traces_for_days: Optional[Sequence[int]] = None,
    split_label: str = "unseen_test",
) -> Dict[str, Any]:
    """在 AnnualCoupledDispatchEnv 上执行严格因果闭环多日评测。"""
    if len(days) == 0:
        raise ValueError("days 不能为空")
    if reset_annual:
        env.reset_annual(start_day_idx=int(days[0]), init_soh=init_soh, seed=seed)

    trace_day_set = set(int(d) for d in (record_traces_for_days or ()))
    daily_records: List[Dict[str, Any]] = []
    hourly_traces: Dict[int, Dict[str, Any]] = {}
    policy_ms: List[float] = []
    env_ms: List[float] = []
    seasonal_buckets: Dict[str, List[Dict[str, Any]]] = {name: [] for name in SEASON_NAMES.values()}

    for day_idx_raw in days:
        day_idx = int(day_idx_raw)
        obs = env.reset_day(day_idx)
        day_cost = day_elec = day_deg = day_dev = day_edge = day_ev_unserved = 0.0
        day_mig = day_vfc = day_cyc_pt = day_cal_pt = 0.0
        day_fdl_miss: List[float] = []
        day_bdl_bl: List[float] = []
        day_viol = day_ac_viol = day_shield_trig = 0
        day_inv_norms: List[float] = []
        day_ac_diff = 0.0
        day_vmin = 2.0
        day_soh_end = float(np.mean(obs.battery_est.soh_est))
        day_soh_est_end = day_soh_end

        should_trace = day_idx in trace_day_set
        if should_trace:
            day_trace: Dict[str, List[Any]] = {
                "ev_req": [], "ev_ref": [], "ev_hi": [], "ev_lo": [],
                "ev_served": [], "ev_v2g": [], "svc_req": [], "svc_ref": [],
                "svc_hi": [], "svc_served": [], "bdl_backlog": [], "ev_unserved": [],
                "slot_cost": [], "v_min_ldf": [], "intervention_norm": [],
                "p_inj_zone": [], "p_req_zone": [], "soh_true": [], "soh_est": [],
            }

        done = False
        while not done:
            h_cur = int(obs.clock.slot_idx)
            da_slot = obs.day_ahead_slot

            if getattr(policy, "uses_privileged_info", False) and hasattr(policy, "set_privileged_context"):
                policy.set_privileged_context(env.privileged_context(horizon_slots=getattr(policy, "horizon_slots", 24)))

            t_pol0 = time.perf_counter()
            act = policy.act(obs)
            t_pol1 = time.perf_counter()
            policy_ms.append((t_pol1 - t_pol0) * 1000.0)

            t_env0 = time.perf_counter()
            if action_mode == "rl_norm":
                obs, _rew, done, _trunc, info = env.step_rl_action(act)
            else:
                obs, _rew, done, _trunc, info = env.step_physical_setpoints(act)
            t_env1 = time.perf_counter()
            env_ms.append((t_env1 - t_env0) * 1000.0)

            day_cost += float(info["total_cost"])
            day_elec += float(info["elec_cost"])
            day_deg += float(info["deg_cost"])
            day_dev += float(info["dev_cost"])
            day_edge += float(info["edge_cost"])
            day_ev_unserved += float(info["ev_unserved_kwh"])
            day_fdl_miss.append(float(info["fdl_miss_rate"]))
            day_bdl_bl.append(float(info["bdl_backlog"]))
            day_mig += float(info["idl_mig_unit"])
            day_vfc += float(info["vfc_unit"])
            day_cyc_pt += float(info["soh_cycle_fade_pt"])
            day_cal_pt += float(info["soh_cal_fade_pt"])
            day_viol += int(bool(info["feeder_violation"]))
            day_ac_viol += int(float(info.get("ac_viol", 0.0)) > 0.5)
            day_shield_trig += int(bool(info["shield_triggered"]))
            day_inv_norms.append(float(info["intervention_norm"]))
            day_ac_diff = max(day_ac_diff, float(info.get("ac_max_diff", 0.0)))
            day_vmin = min(day_vmin, float(info["v_min"]))
            day_soh_end = float(info["soh_mean_true"])
            day_soh_est_end = float(np.mean(obs.battery_est.soh_est))

            if should_trace:
                day_trace["ev_req"].append(float(info["ev_req_kw"]))
                day_trace["ev_ref"].append(float(np.sum(da_slot["p_ref_ch"])))
                day_trace["ev_hi"].append(float(np.sum(da_slot["p_ref_ch"] + da_slot["r_up_ch"])))
                day_trace["ev_lo"].append(float(np.sum(da_slot["p_ref_ch"] - da_slot["r_down_ch"])))
                day_trace["ev_served"].append(float(info["ev_served_kw"]))
                day_trace["ev_v2g"].append(float(info["ev_v2g_kw"]))
                day_trace["svc_req"].append(float(info["svc_req_unit"]))
                day_trace["svc_ref"].append(float(np.sum(da_slot["s_ref"])))
                day_trace["svc_hi"].append(float(np.sum(da_slot["s_ref"] + da_slot["r_up_sv"])))
                day_trace["svc_served"].append(float(info["svc_served_unit"]))
                day_trace["bdl_backlog"].append(float(info["bdl_backlog"]))
                day_trace["ev_unserved"].append(float(info["ev_unserved_kwh"]))
                day_trace["slot_cost"].append(float(info["total_cost"]))
                day_trace["v_min_ldf"].append(float(info["v_min"]))
                day_trace["intervention_norm"].append(float(info["intervention_norm"]))
                day_trace["p_inj_zone"].append(np.asarray(info["p_inj_per_zone"]).tolist())
                zonal_raw_kw = (
                    env.dataset.ev_arrival_kwh[day_idx, h_cur]
                    + compute_service_power_kw(
                        env.dataset.fdl_arrival_unit[day_idx, h_cur]
                        + env.dataset.bdl_arrival_unit[day_idx, h_cur]
                        + env.dataset.idl_arrival_unit[day_idx, h_cur],
                        env.zeas,
                    )
                    + env.dataset.zonal_bg_load_kw[day_idx, h_cur]
                )
                day_trace["p_req_zone"].append(zonal_raw_kw.tolist())
                day_trace["soh_true"].append(float(info["soh_mean_true"]))
                day_trace["soh_est"].append(float(np.mean(obs.battery_est.soh_est)))

        season_label = SEASON_NAMES[int(env.dataset.season_id[day_idx])]
        day_record = {
            "day": day_idx,
            "season": season_label,
            "cost": day_cost,
            "cost_elec": day_elec,
            "cost_deg": day_deg,
            "cost_dev": day_dev,
            "cost_edge": day_edge,
            "ev_unserved_kwh": day_ev_unserved,
            "fdl_miss_rate": float(np.mean(day_fdl_miss)),
            "bdl_backlog": float(np.mean(day_bdl_bl)),
            "idl_mig": day_mig,
            "vfc_unit": day_vfc,
            "soh_cycle_pt": day_cyc_pt,
            "soh_cal_pt": day_cal_pt,
            "soh_fade_pt": day_cyc_pt + day_cal_pt,
            "soh_end_true": day_soh_end,
            "soh_end_est": day_soh_est_end,
            "temp_mean": float(np.mean(env.dataset.ambient_temp_c[day_idx])),
            "viol_rate": float(day_viol) / 24.0,
            "v_min_ldf": day_vmin,
            "ac_max_diff": day_ac_diff,
            "ac_viol_rate": float(day_ac_viol) / 24.0,
            "shield_trig_rate": float(day_shield_trig) / 24.0,
            "mean_intervention_norm": float(np.mean(day_inv_norms)),
        }
        daily_records.append(day_record)
        seasonal_buckets[season_label].append(day_record)
        if should_trace:
            hourly_traces[day_idx] = day_trace

    daily_costs = np.array([r["cost"] for r in daily_records], dtype=np.float64)
    summary = {
        "n_days": len(days),
        "total_cost_kcny": float(np.sum(daily_costs) / 1000.0),
        "mean_daily_cost": float(np.mean(daily_costs)),
        "std_daily_cost": float(np.std(daily_costs)),
        "cvar90_daily_cost": compute_upper_cvar(daily_costs, alpha=0.90),
        "mean_elec_cost": float(np.mean([r["cost_elec"] for r in daily_records])),
        "mean_deg_cost": float(np.mean([r["cost_deg"] for r in daily_records])),
        "mean_ev_unserved_kwh": float(np.mean([r["ev_unserved_kwh"] for r in daily_records])),
        "mean_fdl_miss_rate": float(np.mean([r["fdl_miss_rate"] for r in daily_records])),
        "mean_bdl_backlog": float(np.mean([r["bdl_backlog"] for r in daily_records])),
        "cum_soh_cycle_pt": float(np.sum([r["soh_cycle_pt"] for r in daily_records])),
        "cum_soh_cal_pt": float(np.sum([r["soh_cal_pt"] for r in daily_records])),
        "cum_soh_fade_pt": float(np.sum([r["soh_fade_pt"] for r in daily_records])),
        "soh_final_true": float(daily_records[-1]["soh_end_true"]),
        "soh_final_est": float(daily_records[-1]["soh_end_est"]),
        "feeder_viol_pct": 100.0 * float(np.mean([r["viol_rate"] for r in daily_records])),
        "v_min_overall": float(np.min([r["v_min_ldf"] for r in daily_records])),
        "ac_max_voltage_diff": float(np.max([r["ac_max_diff"] for r in daily_records])),
        "ac_viol_pct": 100.0 * float(np.mean([r["ac_viol_rate"] for r in daily_records])),
        "shield_trig_pct": 100.0 * float(np.mean([r["shield_trig_rate"] for r in daily_records])),
        "mean_intervention_norm": float(np.mean([r["mean_intervention_norm"] for r in daily_records])),
        "policy_ms_mean": float(np.mean(policy_ms)),
        "policy_ms_p95": float(np.percentile(policy_ms, 95)),
        "env_ms_mean": float(np.mean(env_ms)),
        "online_ms_per_slot_mean": float(np.mean(policy_ms) + np.mean(env_ms)),
    }

    seasons: Dict[str, Dict[str, float]] = {}
    for s_name, rows in seasonal_buckets.items():
        if not rows:
            continue
        sc = np.array([r["cost"] for r in rows], dtype=np.float64)
        seasons[s_name] = {
            "n_days": len(rows),
            "mean_daily_cost": float(np.mean(sc)),
            "cvar90_daily_cost": compute_upper_cvar(sc, 0.90),
            "soh_fade_pt": float(np.sum([r["soh_fade_pt"] for r in rows])),
            "feeder_viol_pct": 100.0 * float(np.mean([r["viol_rate"] for r in rows])),
        }

    return {
        "policy": getattr(policy, "name", policy.__class__.__name__),
        "style": getattr(policy, "style", "embedded"),
        "uses_privileged_info": bool(getattr(policy, "uses_privileged_info", False)),
        "split": split_label,
        "problem_spec_json": env.spec.to_json(),
        "summary": summary,
        "seasons": seasons,
        "daily": daily_records,
        "traces": hourly_traces,
    }


def evaluate_single_station_closed_loop(
    env: SingleStationDispatchEnv,
    policy: Any,
    seed: int = 0,
) -> Dict[str, Any]:
    """在 15 min 单站逐车环境上执行单日 96 步闭环评测（严格分离推理耗时与步进耗时）。"""
    obs = env.reset(seed=seed)
    done = False
    total_reward = total_deg = total_viol = 0.0
    v_min_all = 2.0
    inv_norms: List[float] = []
    perf_scores: List[float] = []
    policy_ms: List[float] = []
    env_ms: List[float] = []

    while not done:
        t0 = time.perf_counter()
        act = policy.act(obs)
        policy_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        obs, rew, done, _trunc, info = env.step(act)
        env_ms.append((time.perf_counter() - t1) * 1000.0)

        total_reward += float(rew)
        total_deg += float(info["deg_cost"])
        total_viol += float(info["viol_cost"])
        v_min_all = min(v_min_all, float(info["v_min"]))
        inv_norms.append(float(info["intervention_norm"]))
        perf_scores.append(float(info["perf_score"]))

    return {
        "policy": getattr(policy, "name", policy.__class__.__name__),
        "style": getattr(policy, "style", "embedded"),
        "problem_spec_json": env.spec.to_json(),
        "total_reward": total_reward,
        "total_cost": -total_reward,
        "deg_cost": total_deg,
        "viol_cost": total_viol,
        "v_min": v_min_all,
        "mean_perf_score": float(np.mean(perf_scores)),
        "mean_intervention_norm": float(np.mean(inv_norms)),
        "policy_ms_mean": float(np.mean(policy_ms)),
        "env_ms_mean": float(np.mean(env_ms)),
    }
