"""主流外部对比基准控制器、消融策略与全年多日闭环评测统计引擎。

本模块包含：
  - OpenLoopStaticPolicy：开环静态基线跟踪（Abl-1，无实时滚动反馈）
  - KFRollingPolicy：线性卡尔曼滤波滚动控制基线（KF-Rolling）
  - StochasticDispatchPolicy：情景随机规划期望追索调度（SSD，风险中性对照）
  - AdaptiveRobustPolicy：自适应鲁棒盒式对冲调度（ARO，最坏情形保守对照）
  - GridAwareMPCPolicy：配电网感知滚动时域线性模型预测控制（G-MPC，基于 SciPy HiGHS）
  - 统一多日（365 天 / 181 天）闭环仿真评测引擎、上尾 CVaR_90 风险指标及配对 Wilcoxon 显著性检验
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.stats import wilcoxon

from ..edge_service.kf_rolling_policy import KFRollingLinearController
from ..edge_service.zea_workload import (
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
)
from .annual_coupled_env import AnnualCoupledZEAEnv
from .annual_dataset import SEASON_NAMES
from .training_progress import TrainingProgressMonitor


class OpenLoopStaticPolicy:
    """Abl-1：纯开环静态跟踪日前参考曲线，关闭一切实时滚动纠偏反馈。"""

    name = "OpenLoop"

    def propose_physical_setpoints(
        self, env: AnnualCoupledZEAEnv
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """直接输出当日日前参考充放功率与算力速率，不响应实时误差。"""
        da_slot = env.day_ahead_env.at_slot(env.current_slot)
        return (
            da_slot["p_ref_ch"].copy(),
            da_slot["s_ref"].copy(),
            0.20 * da_slot["b_mig_bar"],
            np.zeros(env.n_zones, dtype=float),
        )


class KFRollingPolicy:
    """KF-Rolling：线性卡尔曼滤波信念 + 固定线性反馈增益滚动控制基线。"""

    name = "KF-Rolling"

    def __init__(self, use_kalman_filter: bool = True):
        self.use_kalman_filter = use_kalman_filter
        self._controller: Optional[KFRollingLinearController] = None

    def propose_physical_setpoints(
        self, env: AnnualCoupledZEAEnv
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """调用线性卡尔曼滚动控制器给出原始设定点（由环境两级安全层负责投影）。"""
        if self._controller is None or len(self._controller.service_scale) != env.n_zones:
            self._controller = KFRollingLinearController(env.zeas)
        da_slot = env.day_ahead_env.at_slot(env.current_slot)
        return self._controller.compute_linear_correction(
            env.belief_state,
            da_slot["x_bar_da"],
            da_slot,
            use_kalman_filter=self.use_kalman_filter,
            raw_obs_norm=env.raw_telemetry_norm,
        )


class StochasticDispatchPolicy:
    """SSD：情景随机规划期望追索调度（风险中性、无滤波与电池老化感知）。"""

    name = "SSD"

    def propose_physical_setpoints(
        self, env: AnnualCoupledZEAEnv
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """按含噪实时观测的期望代理值做风险中性加权追索。"""
        da_slot = env.day_ahead_env.at_slot(env.current_slot)
        ev_req_est = env.raw_telemetry_norm[:, 0] * env.max_ev_charge_kw
        svc_req_est = env.raw_telemetry_norm[:, 1] * env.max_service_unit
        bdl_queue_est = env.raw_telemetry_norm[:, 2] * env.max_service_unit

        ev_kw = 0.55 * da_slot["p_ref_ch"] + 0.45 * ev_req_est
        sv_unit = 0.50 * da_slot["s_ref"] + 0.50 * (0.82 * svc_req_est + 0.35 * bdl_queue_est)
        mig_unit = np.clip(0.32 * np.maximum(svc_req_est - sv_unit, 0.0), 0.0, da_slot["b_mig_bar"])
        vfc_unit = np.clip(
            0.18 * np.maximum(svc_req_est + bdl_queue_est - sv_unit - mig_unit, 0.0),
            0.0,
            env.max_vfc_unit,
        )
        return ev_kw, sv_unit, mig_unit, vfc_unit


class AdaptiveRobustPolicy:
    """ARO：自适应鲁棒盒式对冲调度（按最坏上界冗余备载，抑制违约但抬高能耗与折寿）。"""

    name = "ARO"

    def propose_physical_setpoints(
        self, env: AnnualCoupledZEAEnv
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """按需求不确定盒上界预留冗余功率与算力，并规避不确定性下的反向 V2G 放电。"""
        da_slot = env.day_ahead_env.at_slot(env.current_slot)
        ev_upper_hedge = 1.14 * env.belief_state[:, 0] * env.max_ev_charge_kw
        svc_upper_hedge = 1.12 * (env.raw_telemetry_norm[:, 1] * env.max_service_unit)
        bdl_queue_est = env.belief_state[:, 1] * env.max_service_unit

        ev_kw = np.maximum(
            da_slot["p_ref_ch"],
            np.minimum(ev_upper_hedge, da_slot["p_ref_ch"] + 0.85 * da_slot["r_up_ch"]),
        )
        # 保守鲁棒策略不主动触发 V2G 反向放电
        ev_kw = np.maximum(ev_kw, 0.0)
        sv_unit = np.maximum(
            da_slot["s_ref"],
            np.minimum(0.90 * svc_upper_hedge + 0.45 * bdl_queue_est, da_slot["s_ref"] + 0.85 * da_slot["r_up_sv"]),
        )
        mig_unit = np.clip(0.50 * da_slot["b_mig_bar"], 0.0, da_slot["b_mig_bar"])
        vfc_unit = np.clip(0.35 * np.maximum(svc_upper_hedge - sv_unit, 0.0), 0.0, env.max_vfc_unit)
        return ev_kw, sv_unit, mig_unit, vfc_unit


class GridAwareMPCPolicy:
    """G-MPC：配电网感知滚动时域模型预测控制（每拍求解多步 HiGHS 线性规划）。

    在严格因果前提下，仅使用当前卡尔曼信念状态、未来 H-1 步的日前预测曲线、
    已发布的日前包络、电池边际折寿单价以及线性化馈线电压紧度惩罚，
    对每个区域求解 H 步联立 LP 并执行首步设定点。
    """

    name = "G-MPC"

    def __init__(self, horizon_slots: int = 3):
        self.horizon_slots = max(1, int(horizon_slots))

    def propose_physical_setpoints(
        self, env: AnnualCoupledZEAEnv
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """在当前时段求解各区 H 步滚动线性规划并返回第 1 步最优控制量。"""
        slot_idx = env.current_slot
        day_idx = env.current_day
        n_zones = env.n_zones
        horizon = min(self.horizon_slots, env.ds.n_slots - slot_idx)
        da_now = env.day_ahead_env.at_slot(slot_idx)
        twin_ev_lo, twin_ev_hi, marginal_deg_price = env.compute_battery_flexibility_and_price(slot_idx)

        # 单区每步决策变量顺序（共 8*H 个变量）：
        # [0: p_charge_pos, 1: p_v2g_neg, 2: sv_unit, 3: mig_unit,
        #  4: vfc_unit, 5: ev_unserved, 6: bdl_backlog, 7: fdl_idl_shortfall]
        ev_out = np.zeros(n_zones, dtype=float)
        sv_out = np.zeros(n_zones, dtype=float)
        mig_out = np.zeros(n_zones, dtype=float)
        vfc_out = np.zeros(n_zones, dtype=float)

        # 基于当前因果信念与含噪量测估计即时 EV 与算力缺口
        ev_now_est = np.clip(0.55 * env.belief_state[:, 0] + 0.45 * env.raw_telemetry_norm[:, 0], 0.0, 2.5) * env.max_ev_charge_kw
        bdl_now_est = np.clip(env.belief_state[:, 1], 0.0, 2.5) * env.max_service_unit
        svc_now_est = np.clip(env.raw_telemetry_norm[:, 1], 0.0, 2.5) * env.max_service_unit
        fc_total_svc = np.maximum(
            env.ds.fdl_forecast_unit[day_idx, slot_idx]
            + env.ds.bdl_forecast_unit[day_idx, slot_idx]
            + env.ds.idl_forecast_unit[day_idx, slot_idx],
            1e-6,
        )
        fdl_ratio = env.ds.fdl_forecast_unit[day_idx, slot_idx] / fc_total_svc
        idl_ratio = env.ds.idl_forecast_unit[day_idx, slot_idx] / fc_total_svc

        # 若上一拍母线电压逼近 0.94 p.u. 红线，则施加温和的馈线紧度影子价
        feeder_tension_price = max(0.0, (0.952 - env.prev_v_min_pu) * 18.0)

        for z_idx in range(n_zones):
            n_vars = 8 * horizon
            cost_vec = np.zeros(n_vars, dtype=float)
            var_bounds = []
            a_ub_rows = []
            b_ub_vals = []

            for step_h in range(horizon):
                kh = slot_idx + step_h
                da_h = env.day_ahead_env.at_slot(kh)
                off = 8 * step_h
                buy_p = float(env.ds.buy_price_cny_kwh[day_idx, kh])
                sell_p = float(env.ds.sell_price_cny_kwh[day_idx, kh])
                rho_sv = float(compute_marginal_service_power_kw_per_unit(da_h["s_ref"], env.zeas)[z_idx])
                vfc_kw_coef = float(env.vfc_kw_coef[z_idx])

                # 线性化目标权重：购售电成本 + 电池边际折寿 + 算力/迁移/VFC + 违约罚金 + 馈线紧度
                cost_vec[off + 0] = buy_p + float(marginal_deg_price[z_idx]) * 0.65 + 0.15 * feeder_tension_price
                cost_vec[off + 1] = -sell_p + float(marginal_deg_price[z_idx]) * 0.95
                cost_vec[off + 2] = buy_p * rho_sv + 0.008
                cost_vec[off + 3] = env.cfg.c_idl_migration_cny
                cost_vec[off + 4] = env.cfg.c_vfc_support_cny + buy_p * vfc_kw_coef
                cost_vec[off + 5] = env.cfg.c_ev_unserved_cny_kwh * 0.85
                cost_vec[off + 6] = env.cfg.c_bdl_backlog_cny * (1.2 if step_h == horizon - 1 else 1.0)
                cost_vec[off + 7] = env.cfg.c_fdl_miss_cny * 0.75

                ev_lo_z = float(max(da_h["u_ch_lo"][z_idx], da_h["p_ref_ch"][z_idx] - da_h["r_down_ch"][z_idx]))
                ev_hi_z = float(min(da_h["u_ch_hi"][z_idx], da_h["p_ref_ch"][z_idx] + da_h["r_up_ch"][z_idx]))
                if step_h == 0:
                    ev_lo_z = max(ev_lo_z, float(twin_ev_lo[z_idx]))
                    ev_hi_z = min(ev_hi_z, float(twin_ev_hi[z_idx]))
                ev_lo_z = min(ev_lo_z, ev_hi_z)

                p_pos_upper = max(0.0, ev_hi_z)
                p_neg_upper = max(0.0, -ev_lo_z)
                sv_lo_z = float(max(0.0, da_h["s_ref"][z_idx] - da_h["r_down_sv"][z_idx]))
                sv_hi_z = float(max(sv_lo_z, min(da_h["u_sv_hi"][z_idx], da_h["s_ref"][z_idx] + da_h["r_up_sv"][z_idx])))

                var_bounds.extend([
                    (0.0, p_pos_upper),
                    (0.0, p_neg_upper),
                    (sv_lo_z, sv_hi_z),
                    (0.0, float(da_h["b_mig_bar"][z_idx])),
                    (0.0, float(env.max_vfc_unit[z_idx])),
                    (0.0, None),
                    (0.0, None),
                    (0.0, None),
                ])

                # 约束 1：EV 充电能量覆盖（含跨时段未满足滚存）
                ev_need_h = float(ev_now_est[z_idx]) if step_h == 0 else float(env.ds.ev_forecast_kwh[day_idx, kh, z_idx])
                row_ev = np.zeros(n_vars, dtype=float)
                row_ev[off + 0] = -float(env.eta_ch[z_idx])
                row_ev[off + 1] = 1.0 / float(env.eta_dis[z_idx])
                row_ev[off + 5] = -1.0
                if step_h > 0:
                    row_ev[8 * (step_h - 1) + 5] = 0.65
                a_ub_rows.append(row_ev)
                b_ub_vals.append(-ev_need_h)

                # 约束 2：关键 FDL + 交互 IDL 算力即时覆盖
                if step_h == 0:
                    fi_need = float(svc_now_est[z_idx] * (fdl_ratio[z_idx] + idl_ratio[z_idx]))
                    bdl_need = float(bdl_now_est[z_idx] + svc_now_est[z_idx] * max(0.0, 1.0 - fdl_ratio[z_idx] - idl_ratio[z_idx]))
                else:
                    fi_need = float(env.ds.fdl_forecast_unit[day_idx, kh, z_idx] + env.ds.idl_forecast_unit[day_idx, kh, z_idx])
                    bdl_need = float(env.ds.bdl_forecast_unit[day_idx, kh, z_idx])

                row_fi = np.zeros(n_vars, dtype=float)
                row_fi[off + 2] = -1.0
                row_fi[off + 3] = -1.0
                row_fi[off + 4] = -1.0
                row_fi[off + 7] = -1.0
                a_ub_rows.append(row_fi)
                b_ub_vals.append(-fi_need)

                # 约束 3：批量 BDL 队列动态平衡
                row_bdl = np.zeros(n_vars, dtype=float)
                row_bdl[off + 2] = -1.0
                row_bdl[off + 3] = -1.0
                row_bdl[off + 4] = -1.0
                row_bdl[off + 6] = -1.0
                if step_h > 0:
                    row_bdl[8 * (step_h - 1) + 6] = 1.0
                a_ub_rows.append(row_bdl)
                b_ub_vals.append(-(fi_need + bdl_need))

                # 约束 4：区域共享并网功率红线
                idle_kw = float(env.zeas[z_idx].server_idle_kw)
                bg_kw = float(env.ds.zonal_bg_load_kw[day_idx, kh, z_idx])
                row_cap = np.zeros(n_vars, dtype=float)
                row_cap[off + 0] = 1.0
                row_cap[off + 1] = -1.0
                row_cap[off + 2] = rho_sv
                row_cap[off + 4] = vfc_kw_coef
                a_ub_rows.append(row_cap)
                b_ub_vals.append(float(da_h["u_tot"][z_idx]) - bg_kw - idle_kw)

            lp_res = linprog(
                c=cost_vec,
                A_ub=np.asarray(a_ub_rows, dtype=float),
                b_ub=np.asarray(b_ub_vals, dtype=float),
                bounds=var_bounds,
                method="highs",
            )
            if lp_res.success and lp_res.x is not None:
                ev_out[z_idx] = float(lp_res.x[0] - lp_res.x[1])
                sv_out[z_idx] = float(lp_res.x[2])
                mig_out[z_idx] = float(lp_res.x[3])
                vfc_out[z_idx] = float(lp_res.x[4])
            else:
                ev_out[z_idx] = float(da_now["p_ref_ch"][z_idx])
                sv_out[z_idx] = float(da_now["s_ref"][z_idx])
                mig_out[z_idx] = float(0.25 * da_now["b_mig_bar"][z_idx])
                vfc_out[z_idx] = 0.0

        return ev_out, sv_out, mig_out, vfc_out


def compute_upper_cvar(cost_series: np.ndarray, alpha: float = 0.90) -> float:
    """计算经验上尾条件风险价值 CVaR_alpha（对成本而言越大越差，取最差 1-alpha 分位均值）。"""
    sorted_vals = np.sort(np.asarray(cost_series, dtype=float))
    tail_count = max(1, int(np.ceil((1.0 - alpha) * len(sorted_vals))))
    return float(np.mean(sorted_vals[-tail_count:]))


def compute_paired_wilcoxon_ci(
    cost_proposed: Sequence[float], cost_baseline: Sequence[float], seed: int = 0
) -> Dict[str, float]:
    """计算配对日成本差（baseline - proposed）的 Wilcoxon 符号秩检验 p 值与 95% 自助法置信区间。"""
    arr_prop = np.asarray(cost_proposed, dtype=float)
    arr_base = np.asarray(cost_baseline, dtype=float)
    cost_saving = arr_base - arr_prop  # 正值表示 proposed 成本低于 baseline
    mean_saving = float(np.mean(cost_saving))
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(cost_saving, size=(2000, len(cost_saving)), replace=True).mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    try:
        if np.allclose(cost_saving, 0.0):
            p_value = 1.0
        else:
            _, p_raw = wilcoxon(cost_saving)
            p_value = float(p_raw)
    except Exception:
        p_value = 1.0
    return {
        "mean_cost_reduction": mean_saving,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_wilcoxon": p_value,
    }


def evaluate_multi_day_closed_loop(
    env: AnnualCoupledZEAEnv,
    policy: Any,
    days: Sequence[int],
    reset_health_before: bool = True,
    seed: int = 0,
    record_traces_for_days: Optional[Sequence[int]] = None,
    show_progress: bool = False,
) -> Dict[str, Any]:
    """在统一物理环境与单一真实账本下执行多日（181 天 / 365 天）连续闭环评测。

    返回字典包含：
      - summary：全年/测试集汇总指标（总成本、日均成本、CVaR90、累计循环/日历 SOH 衰减、越限率、在线耗时等）
      - seasons：按四季（Autumn / Winter / Spring / Summer）拆分的统计汇总
      - daily：逐日明细账本与健康演进轨迹
      - traces：指定典型日的逐小时包络、实发功率、电压与区域负荷轨迹（供论文绘图）
    """
    if reset_health_before:
        env.reset_annual(seed=seed)

    trace_day_set = set(record_traces_for_days or [])
    daily_records: List[Dict[str, float]] = []
    hourly_traces: Dict[int, Dict[str, Any]] = {}
    slot_latency_ms: List[float] = []
    seasonal_buckets: Dict[str, List[Dict[str, float]]] = {name: [] for name in SEASON_NAMES.values()}

    is_rl_agent = hasattr(policy, "select_rl_action")
    pol_name = getattr(policy, "name", policy.__class__.__name__)
    pbar = TrainingProgressMonitor(f"Eval-{pol_name} {len(days)}d", len(days), enabled=show_progress)

    for day_pos, day_idx in enumerate(days, start=1):
        global_obs, zone_obs = env.reset_day(int(day_idx), reset_health=False)
        day_cost = 0.0
        day_elec = 0.0
        day_deg = 0.0
        day_ev_unserved = 0.0
        day_fdl_miss = []
        day_bdl = []
        day_mig = 0.0
        day_vfc = 0.0
        day_cyc_fade = 0.0
        day_cal_fade = 0.0
        day_viol = 0.0
        day_ac_diff = 0.0
        day_ac_viol = 0.0
        day_vmin = 2.0

        should_trace = int(day_idx) in trace_day_set
        if should_trace:
            day_trace = {
                "ev_req": [], "ev_ref": [], "ev_hi": [], "ev_lo": [], "ev_served": [], "ev_v2g": [],
                "svc_req": [], "svc_ref": [], "svc_hi": [], "svc_served": [],
                "bdl_backlog": [], "ev_unserved": [], "slot_cost": [], "v_min_ldf": [],
                "p_inj_zone": [], "p_req_zone": [],
            }

        done = False
        while not done:
            slot_cur = env.current_slot
            da_slot = env.day_ahead_env.at_slot(slot_cur)
            t_start = time.perf_counter()
            if is_rl_agent:
                act_norm = policy.select_rl_action(global_obs, zone_obs, env)
                global_obs, zone_obs, _rew, done, info = env.step_rl_action(act_norm)
            else:
                ev_raw, sv_raw, mig_raw, vfc_raw = policy.propose_physical_setpoints(env)
                global_obs, zone_obs, _rew, done, info = env.step_physical_setpoints(ev_raw, sv_raw, mig_raw, vfc_raw)
            slot_latency_ms.append((time.perf_counter() - t_start) * 1000.0)

            day_cost += info["total_cost"]
            day_elec += info["cost_elec"]
            day_deg += info["cost_deg"]
            day_ev_unserved += info["ev_unserved_kwh"]
            day_fdl_miss.append(info["fdl_miss_rate"])
            day_bdl.append(info["bdl_backlog"])
            day_mig += info["idl_mig_unit"]
            day_vfc += info["vfc_unit"]
            day_cyc_fade += info["soh_cycle_fade_pt"]
            day_cal_fade += info["soh_cal_fade_pt"]
            day_viol += info["net_viol"]
            day_ac_diff = max(day_ac_diff, info["ac_max_diff"])
            day_ac_viol += info["ac_viol"]
            day_vmin = min(day_vmin, info["v_min_ldf"])

            if should_trace:
                day_trace["ev_req"].append(info["ev_req_kw"])
                day_trace["ev_ref"].append(float(np.sum(da_slot["p_ref_ch"])))
                day_trace["ev_hi"].append(float(np.sum(da_slot["p_ref_ch"] + da_slot["r_up_ch"])))
                day_trace["ev_lo"].append(float(np.sum(da_slot["p_ref_ch"] - da_slot["r_down_ch"])))
                day_trace["ev_served"].append(info["ev_served_kw"])
                day_trace["ev_v2g"].append(info["ev_v2g_kw"])
                day_trace["svc_req"].append(info["svc_req_unit"])
                day_trace["svc_ref"].append(float(np.sum(da_slot["s_ref"])))
                day_trace["svc_hi"].append(float(np.sum(da_slot["s_ref"] + da_slot["r_up_sv"])))
                day_trace["svc_served"].append(info["svc_served_unit"])
                day_trace["bdl_backlog"].append(info["bdl_backlog"])
                day_trace["ev_unserved"].append(info["ev_unserved_kwh"])
                day_trace["slot_cost"].append(info["total_cost"])
                day_trace["v_min_ldf"].append(info["v_min_ldf"])
                day_trace["p_inj_zone"].append(info["p_inj_per_zone"].tolist())
                zonal_raw_demand_kw = (
                    env.ds.ev_arrival_kwh[int(day_idx), slot_cur]
                    + compute_service_power_kw(
                        env.ds.fdl_arrival_unit[int(day_idx), slot_cur]
                        + env.ds.bdl_arrival_unit[int(day_idx), slot_cur]
                        + env.ds.idl_arrival_unit[int(day_idx), slot_cur],
                        env.zeas,
                    )
                    + env.ds.zonal_bg_load_kw[int(day_idx), slot_cur]
                )
                day_trace["p_req_zone"].append(zonal_raw_demand_kw.tolist())

        season_label = SEASON_NAMES[int(env.ds.season_id[int(day_idx)])]
        day_record = {
            "day": int(day_idx),
            "season": season_label,
            "cost": day_cost,
            "cost_elec": day_elec,
            "cost_deg": day_deg,
            "ev_unserved_kwh": day_ev_unserved,
            "fdl_miss_rate": float(np.mean(day_fdl_miss)),
            "bdl_backlog": float(np.mean(day_bdl)),
            "idl_mig": day_mig,
            "vfc_unit": day_vfc,
            "soh_cycle_pt": day_cyc_fade,
            "soh_cal_pt": day_cal_fade,
            "soh_fade_pt": day_cyc_fade + day_cal_fade,
            "soh_end": float(np.mean(env.soh_true)),
            "temp_mean": float(np.mean(env.ds.ambient_temp_c[int(day_idx)])),
            "viol_rate": day_viol / float(env.ds.n_slots),
            "v_min_ldf": day_vmin,
            "ac_max_diff": day_ac_diff,
            "ac_viol_rate": day_ac_viol / float(env.ds.n_slots),
        }
        daily_records.append(day_record)
        seasonal_buckets[season_label].append(day_record)
        if should_trace:
            hourly_traces[int(day_idx)] = day_trace
        pbar.update(day_pos, {"day_cost": day_cost, "soh_pct": day_record["soh_end"] * 100.0})

    pbar.close()

    daily_costs = np.array([r["cost"] for r in daily_records], dtype=float)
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
        "mean_idl_mig": float(np.mean([r["idl_mig"] for r in daily_records])),
        "mean_vfc_unit": float(np.mean([r["vfc_unit"] for r in daily_records])),
        "cum_soh_cycle_pt": float(np.sum([r["soh_cycle_pt"] for r in daily_records])),
        "cum_soh_cal_pt": float(np.sum([r["soh_cal_pt"] for r in daily_records])),
        "cum_soh_fade_pt": float(np.sum([r["soh_fade_pt"] for r in daily_records])),
        "soh_final": float(daily_records[-1]["soh_end"]) if daily_records else 1.0,
        "feeder_viol_pct": 100.0 * float(np.mean([r["viol_rate"] for r in daily_records])),
        "v_min_overall": float(np.min([r["v_min_ldf"] for r in daily_records])),
        "ac_max_voltage_diff": float(np.max([r["ac_max_diff"] for r in daily_records])),
        "ac_viol_pct": 100.0 * float(np.mean([r["ac_viol_rate"] for r in daily_records])),
        "online_ms_per_slot_mean": float(np.mean(slot_latency_ms)),
        "online_ms_per_slot_p95": float(np.percentile(slot_latency_ms, 95)),
    }

    seasons_summary: Dict[str, Dict[str, float]] = {}
    for season_label, rows in seasonal_buckets.items():
        if not rows:
            continue
        s_costs = np.array([r["cost"] for r in rows], dtype=float)
        seasons_summary[season_label] = {
            "n_days": len(rows),
            "total_cost_kcny": float(np.sum(s_costs) / 1000.0),
            "mean_daily_cost": float(np.mean(s_costs)),
            "cvar90_daily_cost": compute_upper_cvar(s_costs, alpha=0.90),
            "soh_cycle_pt": float(np.sum([r["soh_cycle_pt"] for r in rows])),
            "soh_cal_pt": float(np.sum([r["soh_cal_pt"] for r in rows])),
            "soh_fade_pt": float(np.sum([r["soh_fade_pt"] for r in rows])),
            "feeder_viol_pct": 100.0 * float(np.mean([r["viol_rate"] for r in rows])),
            "mean_temp_c": float(np.mean([r["temp_mean"] for r in rows])),
        }

    return {
        "summary": summary,
        "seasons": seasons_summary,
        "daily": daily_records,
        "traces": hourly_traces,
    }
