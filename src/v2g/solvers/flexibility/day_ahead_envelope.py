"""P2 日前风险感知（CVaR）健康耦合基线包络合成与协同 PSO 求解器。

因果场景采样规则：
- day_idx == 0：以当日日前预测叠加参数化零均值扰动构造场景集合；
- 1 <= day_idx < 14：从早于当日的历史日 [0, day_idx) 有放回抽样；
- day_idx >= 14：从滑动历史窗 [max(0, day_idx - 60), day_idx) 抽样。
实际抽样历史日序号记录于 DayAheadEnvelope.sampled_history_days 供审计验证。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ...problem.dispatch.annual_data_loader import AnnualDataset
from ...problem.dispatch.edge_workload import (
    ZEAConfig,
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
)
from ...problem.dispatch.grid_model import GridFeederSpec
from ...problem.flexibility.flex_contracts import DayAheadEnvelope
from ...problem.flexibility.flex_definition import compute_health_thermal_derating_factors
from ..network.lindistflow_solver import LinDistFlowSolver


@dataclass
class DayAheadEnvelopeConfig:
    """日前风险感知基线包络合成配置参数。"""

    cvar_alpha: float = 0.90
    risk_weight: float = 0.35
    use_coupled_envelope: bool = True
    use_cvar: bool = True
    use_health_twin: bool = True
    allow_v2g: bool = True
    use_pso_search: bool = False
    pso_swarm_size: int = 24
    pso_iterations: int = 30
    scenario_batch_size: int = 20
    v_min_pu: float = 0.942
    max_loading: float = 0.98
    cold_start_cv: float = 0.12  # 第 0 天无历史池时的参数化预测不确定度变异系数 [工程整定]
    seed: int = 0


def _sample_causal_residual_scenarios(
    dataset: AnnualDataset,
    day_idx: int,
    n_scenarios: int,
    rng: np.random.Generator,
    cold_start_cv: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, ...]]:
    """构造因果联合场景集 (S, T, Z)，全部采样自严格早于 day_idx 的历史窗口。"""
    n_t, n_z = dataset.n_slots, dataset.n_zones
    if day_idx <= 0:
        # 冷启动第 0 天：使用当日日前预测叠加参数化扰动构造场景集
        shape = (n_scenarios, n_t, n_z)
        ev_scen = np.maximum(dataset.ev_forecast_kwh[0][None] * (1.0 + rng.normal(0.0, cold_start_cv, shape)), 0.5)
        fdl_scen = np.maximum(dataset.fdl_forecast_unit[0][None] * (1.0 + rng.normal(0.0, cold_start_cv, shape)), 0.5)
        bdl_scen = np.maximum(dataset.bdl_forecast_unit[0][None] * (1.0 + rng.normal(0.0, cold_start_cv, shape)), 0.5)
        idl_scen = np.maximum(dataset.idl_forecast_unit[0][None] * (1.0 + rng.normal(0.0, cold_start_cv, shape)), 0.5)
        return ev_scen, fdl_scen, bdl_scen, idl_scen, ()

    lo_day = max(0, day_idx - 60) if day_idx >= 14 else 0
    hist_pool = np.arange(lo_day, day_idx, dtype=int)  # 严格 < day_idx
    sampled_days = rng.choice(hist_pool, size=n_scenarios, replace=(len(hist_pool) < n_scenarios))

    ev_res = dataset.ev_arrival_kwh[sampled_days] - dataset.ev_forecast_kwh[sampled_days]
    fdl_res = dataset.fdl_arrival_unit[sampled_days] - dataset.fdl_forecast_unit[sampled_days]
    bdl_res = dataset.bdl_arrival_unit[sampled_days] - dataset.bdl_forecast_unit[sampled_days]
    idl_res = dataset.idl_arrival_unit[sampled_days] - dataset.idl_forecast_unit[sampled_days]

    ev_scen = np.maximum(dataset.ev_forecast_kwh[day_idx][None] + ev_res, 0.5)
    fdl_scen = np.maximum(dataset.fdl_forecast_unit[day_idx][None] + fdl_res, 0.5)
    bdl_scen = np.maximum(dataset.bdl_forecast_unit[day_idx][None] + bdl_res, 0.5)
    idl_scen = np.maximum(dataset.idl_forecast_unit[day_idx][None] + idl_res, 0.5)
    return ev_scen, fdl_scen, bdl_scen, idl_scen, tuple(int(d) for d in sampled_days)


def _trim_references_for_feeder_feasibility(
    ref_ev_kw: np.ndarray,
    ref_sv_unit: np.ndarray,
    ev_lower_kw: np.ndarray,
    load_mult_forecast: np.ndarray,
    pv_kw_day: np.ndarray,
    zeas: List[ZEAConfig],
    feeder: GridFeederSpec,
    v_min_pu: float,
    max_loading: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """通过 LinDistFlow 逐时段筛查日前参考轨线，并在越限时温和裁剪。"""
    solver = LinDistFlowSolver(feeder)
    n_t = ref_ev_kw.shape[0]
    trimmed_ev, trimmed_sv = ref_ev_kw.copy(), ref_sv_unit.copy()
    feasible_slots = 0
    for t in range(n_t):
        for _ in range(8):
            sv_kw = compute_service_power_kw(trimmed_sv[t], zeas)
            inj = {z.feeder_bus_idx: float(trimmed_ev[t, i] + sv_kw[i]) for i, z in enumerate(zeas)}
            grid_res = solver.solve_multi(p_by_bus=inj, load_mult=float(load_mult_forecast[t]), pv_kw=float(pv_kw_day[t]))
            if grid_res.v_min >= v_min_pu and grid_res.max_loading <= max_loading:
                feasible_slots += 1
                break
            v_gap = max(0.0, v_min_pu - grid_res.v_min)
            l_gap = max(0.0, grid_res.max_loading - max_loading)
            trim = min(0.28, max(0.06, 4.5 * v_gap + 0.55 * l_gap))
            trimmed_ev[t] = np.maximum(ev_lower_kw[t], trimmed_ev[t] * (1.0 - trim) - 12.0 * trim)
            if v_gap > 0.008 or l_gap > 0.08:
                trimmed_sv[t] = trimmed_sv[t] * (1.0 - 0.35 * trim)
        else:
            sv_kw = compute_service_power_kw(trimmed_sv[t], zeas)
            inj = {z.feeder_bus_idx: float(trimmed_ev[t, i] + sv_kw[i]) for i, z in enumerate(zeas)}
            grid_res = solver.solve_multi(p_by_bus=inj, load_mult=float(load_mult_forecast[t]), pv_kw=float(pv_kw_day[t]))
            if grid_res.v_min >= v_min_pu - 0.003 and grid_res.max_loading <= max_loading + 0.02:
                feasible_slots += 1
    return trimmed_ev, trimmed_sv, feasible_slots / float(n_t)


def synthesize_day_ahead_envelope(
    dataset: AnnualDataset,
    day_idx: int,
    feeder: GridFeederSpec,
    observed_soh: np.ndarray,
    config: Optional[DayAheadEnvelopeConfig] = None,
) -> DayAheadEnvelope:
    """合成指定运行日的严格因果风险感知基线包络（输入光伏使用因果预测 pv_forecast_kw）。"""
    cfg = config or DayAheadEnvelopeConfig()
    if cfg.use_pso_search:
        return solve_day_ahead_cvar_pso(dataset, day_idx, feeder, observed_soh, cfg)

    t_start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed + 1009 * day_idx)
    zeas = dataset.zeas
    n_t, n_z = dataset.n_slots, dataset.n_zones

    ev_cap = np.array([z.max_ev_charge_kw for z in zeas], dtype=np.float64)[None, :]
    v2g_cap = np.array([z.max_ev_v2g_kw for z in zeas], dtype=np.float64)[None, :]
    sv_cap = np.array([z.max_local_service_unit for z in zeas], dtype=np.float64)[None, :]
    mig_cap = np.array([z.max_idl_migration_unit for z in zeas], dtype=np.float64)[None, :]
    shared_cap = np.array([z.shared_access_limit_kw for z in zeas], dtype=np.float64)[None, :]

    derate_mat = compute_health_thermal_derating_factors(
        observed_soh, dataset.ambient_temp_c[day_idx], use_health_twin=cfg.use_health_twin
    )
    u_ch_hi = ev_cap * derate_mat
    u_ch_lo = -(v2g_cap * derate_mat) if (cfg.allow_v2g and cfg.use_health_twin) else np.zeros((n_t, n_z), dtype=np.float64)
    u_sv_hi = np.broadcast_to(sv_cap, (n_t, n_z)).copy()
    u_tot = np.broadcast_to(shared_cap, (n_t, n_z)).copy()

    ev_scen, fdl_scen, bdl_scen, idl_scen, sampled_hist = _sample_causal_residual_scenarios(
        dataset, day_idx, 30, rng, cold_start_cv=cfg.cold_start_cv
    )
    eff_svc_scen = fdl_scen + 0.85 * bdl_scen + 0.80 * idl_scen

    q_high = float(np.clip(cfg.cvar_alpha, 0.55, 0.98)) if cfg.use_cvar else 0.55
    q_low = float(np.clip(1.0 - cfg.cvar_alpha, 0.05, 0.45)) if cfg.use_cvar else 0.45

    ev_mean, ev_qhi, ev_qlo = ev_scen.mean(axis=0), np.quantile(ev_scen, q_high, axis=0), np.quantile(ev_scen, q_low, axis=0)
    sv_mean, sv_qhi, sv_qlo = eff_svc_scen.mean(axis=0), np.quantile(eff_svc_scen, q_high, axis=0), np.quantile(eff_svc_scen, q_low, axis=0)

    buy_price = dataset.buy_price_cny_kwh[day_idx][:, None]
    price_z = (buy_price - buy_price.mean()) / max(float(buy_price.std()), 0.05)
    shift_factor = np.clip(1.0 - 0.16 * price_z, 0.72, 1.25) if cfg.use_coupled_envelope else np.ones_like(price_z)
    if cfg.use_health_twin:
        summer_relief = np.clip(1.0 - 0.015 * np.maximum(dataset.ambient_temp_c[day_idx][:, None] - 31.0, 0.0), 0.82, 1.0)
        shift_factor = shift_factor * summer_relief

    p_ref_ch = np.clip(ev_mean * shift_factor, 0.05 * u_ch_hi, 0.90 * u_ch_hi)
    s_ref = np.clip(sv_mean, 0.08 * u_sv_hi, 0.90 * u_sv_hi)

    p_ref_ch, s_ref, feas_rate = _trim_references_for_feeder_feasibility(
        p_ref_ch, s_ref, u_ch_lo, dataset.feeder_load_forecast[day_idx], dataset.pv_forecast_kw[day_idx],
        zeas, feeder, cfg.v_min_pu, cfg.max_loading,
    )

    if cfg.use_coupled_envelope:
        cvar_expand = 1.0 + (0.45 * cfg.risk_weight * (q_high - 0.5) / 0.4) if cfg.use_cvar else 0.65
        r_up_ch = np.clip((ev_qhi - p_ref_ch) * cvar_expand + 0.08 * u_ch_hi, 0.05 * u_ch_hi, u_ch_hi - p_ref_ch)
        r_down_ch = np.clip((p_ref_ch - ev_qlo) * cvar_expand + 0.14 * u_ch_hi, 0.06 * u_ch_hi, p_ref_ch - u_ch_lo)
        r_up_sv = np.clip((sv_qhi - s_ref) * cvar_expand + 0.06 * u_sv_hi, 0.04 * u_sv_hi, u_sv_hi - s_ref)
        r_down_sv = np.clip((s_ref - sv_qlo) * cvar_expand + 0.10 * u_sv_hi, 0.04 * u_sv_hi, s_ref)
        b_mig_bar = np.clip(0.55 * idl_scen.mean(axis=0) * cvar_expand, 0.15 * mig_cap, mig_cap)
    else:
        r_up_ch = 0.05 * (u_ch_hi - p_ref_ch)
        r_down_ch = 0.05 * np.maximum(p_ref_ch, 0.0)
        r_up_sv = 0.05 * (u_sv_hi - s_ref)
        r_down_sv = 0.05 * s_ref
        b_mig_bar = np.broadcast_to(0.10 * mig_cap, (n_t, n_z)).copy()

    for t in range(n_t):
        sv_kw_ref = compute_service_power_kw(s_ref[t], zeas)
        rho_sv = compute_marginal_service_power_kw_per_unit(s_ref[t], zeas)
        total_up_need = p_ref_ch[t] + sv_kw_ref + dataset.zonal_bg_load_kw[day_idx, t] + r_up_ch[t] + rho_sv * r_up_sv[t]
        excess = total_up_need - u_tot[t]
        over = excess > 1e-6
        if np.any(over):
            up_budget = np.maximum(r_up_ch[t] + rho_sv * r_up_sv[t], 1e-6)
            shrink = np.clip(1.0 - excess / up_budget, 0.05, 1.0)
            r_up_ch[t] = np.where(over, r_up_ch[t] * shrink, r_up_ch[t])
            r_up_sv[t] = np.where(over, r_up_sv[t] * shrink, r_up_sv[t])

    x_bar_da = np.zeros((n_t, n_z, 4), dtype=np.float64)
    ev_res_acc = np.zeros(n_z, dtype=np.float64)
    bdl_q_acc = np.zeros(n_z, dtype=np.float64)
    for t in range(n_t):
        ev_res_acc = np.maximum(ev_res_acc + dataset.ev_forecast_kwh[day_idx, t] - 0.94 * p_ref_ch[t], 0.0)
        rem_sv = np.maximum(s_ref[t] - dataset.fdl_forecast_unit[day_idx, t] - 0.7 * dataset.idl_forecast_unit[day_idx, t], 0.0)
        bdl_q_acc = np.maximum(bdl_q_acc + dataset.bdl_forecast_unit[day_idx, t] - rem_sv, 0.0)
        inj_ref = p_ref_ch[t] + compute_service_power_kw(s_ref[t], zeas) + dataset.zonal_bg_load_kw[day_idx, t]
        headroom = np.clip((u_tot[t] - inj_ref) / np.maximum(u_tot[t], 1e-6), 0.0, 1.0)
        x_bar_da[t, :, 0] = np.clip(ev_res_acc / np.maximum(ev_cap[0], 1e-6), 0.0, 2.0)
        x_bar_da[t, :, 1] = np.clip(bdl_q_acc / np.maximum(sv_cap[0], 1e-6), 0.0, 2.0)
        x_bar_da[t, :, 2] = np.clip(dataset.idl_forecast_unit[day_idx, t] / np.maximum(sv_cap[0], 1e-6), 0.0, 1.5)
        x_bar_da[t, :, 3] = headroom

    return DayAheadEnvelope(
        p_ref_ch=p_ref_ch, s_ref=s_ref, u_ch_lo=u_ch_lo, u_ch_hi=u_ch_hi,
        u_sv_hi=u_sv_hi, u_tot=u_tot, r_down_ch=r_down_ch, r_up_ch=r_up_ch,
        r_down_sv=r_down_sv, r_up_sv=r_up_sv, b_mig_bar=b_mig_bar, x_bar_da=x_bar_da,
        feeder_feasible_rate=feas_rate, offline_time_s=time.perf_counter() - t_start,
        sampled_history_days=sampled_hist,
    )


def solve_day_ahead_cvar_pso(
    dataset: AnnualDataset,
    day_idx: int,
    feeder: GridFeederSpec,
    observed_soh: np.ndarray,
    config: DayAheadEnvelopeConfig,
) -> DayAheadEnvelope:
    """标量卡尔曼滤波 mini-batch 协同粒子群（CVaR-PSO）日前包络离线寻优器。"""
    t_start = time.perf_counter()
    rng = np.random.default_rng(config.seed + 7919 * day_idx)
    nominal_cfg = DayAheadEnvelopeConfig(**{**config.__dict__, "use_pso_search": False})
    nominal_env = synthesize_day_ahead_envelope(dataset, day_idx, feeder, observed_soh, nominal_cfg)

    zeas = dataset.zeas
    n_z = dataset.n_zones
    ev_pool, fdl_pool, bdl_pool, idl_pool, sampled_hist = _sample_causal_residual_scenarios(
        dataset, day_idx, max(30, config.scenario_batch_size * 2), rng, cold_start_cv=config.cold_start_cv
    )
    buy_price = dataset.buy_price_cny_kwh[day_idx][:, None]
    n_particles = config.pso_swarm_size
    dim = n_z * 5
    bound_lo = np.tile(np.array([0.80, 0.85, 0.65, 0.65, 0.40]), n_z)
    bound_hi = np.tile(np.array([1.20, 1.15, 1.45, 1.45, 1.30]), n_z)

    swarm_pos = np.clip(1.0 + rng.uniform(-0.18, 0.18, size=(n_particles, dim)), bound_lo, bound_hi)
    swarm_pos[0] = 1.0
    swarm_vel = np.zeros_like(swarm_pos)
    kf_fit_est = np.full(n_particles, np.inf, dtype=np.float64)
    kf_fit_var = np.full(n_particles, 1e4, dtype=np.float64)
    pbest_pos, pbest_fit = swarm_pos.copy(), np.full(n_particles, np.inf, dtype=np.float64)
    gbest_pos, gbest_fit = swarm_pos[0].copy(), float("inf")
    mig_cap = np.array([z.max_idl_migration_unit for z in zeas])[None, :]

    def _eval_minibatch(theta: np.ndarray, batch_idx: np.ndarray) -> Tuple[float, float]:
        blk = theta.reshape(n_z, 5)
        p_ref = np.clip(nominal_env.p_ref_ch * blk[:, 0][None, :], nominal_env.u_ch_lo, nominal_env.u_ch_hi)
        s_ref = np.clip(nominal_env.s_ref * blk[:, 1][None, :], 0.0, nominal_env.u_sv_hi)
        r_up_c = np.clip(nominal_env.r_up_ch * blk[:, 2][None, :], 0.0, nominal_env.u_ch_hi - p_ref)
        r_dn_c = np.clip(nominal_env.r_down_ch * blk[:, 3][None, :], 0.0, p_ref - nominal_env.u_ch_lo)
        r_up_s = np.clip(nominal_env.r_up_sv * blk[:, 2][None, :], 0.0, nominal_env.u_sv_hi - s_ref)
        b_mig = np.clip(nominal_env.b_mig_bar * blk[:, 4][None, :], 0.0, mig_cap)

        ev_b = ev_pool[batch_idx]
        svc_b = fdl_pool[batch_idx] + 0.85 * bdl_pool[batch_idx] + 0.80 * idl_pool[batch_idx]
        p_impl = np.clip(ev_b, p_ref[None] - r_dn_c[None], p_ref[None] + r_up_c[None])
        s_impl = np.clip(svc_b - 0.4 * b_mig[None], 0.0, s_ref[None] + r_up_s[None])

        c_da = float(np.sum(buy_price * np.maximum(p_ref, 0.0)) + 0.06 * np.sum(r_up_c + r_dn_c) + 0.008 * np.sum(r_up_s))
        q_rt = (
            np.sum(buy_price[None] * np.maximum(p_impl - p_ref[None], 0.0), axis=(1, 2))
            + 2.4 * np.sum(np.maximum(ev_b - p_impl, 0.0), axis=(1, 2))
            + 0.25 * np.sum(np.maximum(svc_b - s_impl - 0.4 * b_mig[None], 0.0), axis=(1, 2))
            + 0.35 * np.sum(np.abs(p_impl - p_ref[None]), axis=(1, 2))
            + 0.28 * np.sum(np.abs(p_impl), axis=(1, 2))
        )
        c_tot = c_da + q_rt
        k_tail = max(1, int(np.ceil((1.0 - config.cvar_alpha) * len(q_rt))))
        cvar_rt = float(np.mean(np.sort(q_rt)[-k_tail:])) if config.use_cvar else 0.0
        return float(np.mean(c_tot) + config.risk_weight * cvar_rt), float(np.var(c_tot) / max(len(c_tot), 1) + 25.0)

    for _ in range(config.pso_iterations):
        batch_idx = rng.choice(len(ev_pool), size=min(config.scenario_batch_size, len(ev_pool)), replace=False)
        for i in range(n_particles):
            raw_fit, obs_var = _eval_minibatch(swarm_pos[i], batch_idx)
            if not np.isfinite(kf_fit_est[i]):
                kf_fit_est[i], kf_fit_var[i] = raw_fit, obs_var
            else:
                q_proc = 15.0 + 400.0 * float(np.mean(swarm_vel[i] ** 2))
                p_pred = kf_fit_var[i] + q_proc
                gain = p_pred / (p_pred + obs_var)
                kf_fit_est[i] += gain * (raw_fit - kf_fit_est[i])
                kf_fit_var[i] = (1.0 - gain) * p_pred
            if kf_fit_est[i] < pbest_fit[i]:
                pbest_fit[i], pbest_pos[i] = kf_fit_est[i], swarm_pos[i].copy()
            if kf_fit_est[i] < gbest_fit:
                gbest_fit, gbest_pos = kf_fit_est[i], swarm_pos[i].copy()
        r1, r2 = rng.uniform(0.0, 1.0, size=(n_particles, dim)), rng.uniform(0.0, 1.0, size=(n_particles, dim))
        swarm_vel = 0.70 * swarm_vel + 1.50 * r1 * (pbest_pos - swarm_pos) + 1.50 * r2 * (gbest_pos[None] - swarm_pos)
        swarm_pos = np.clip(swarm_pos + swarm_vel, bound_lo, bound_hi)

    best_blk = gbest_pos.reshape(n_z, 5)
    p_ref = np.clip(nominal_env.p_ref_ch * best_blk[:, 0][None, :], nominal_env.u_ch_lo, nominal_env.u_ch_hi)
    s_ref = np.clip(nominal_env.s_ref * best_blk[:, 1][None, :], 0.0, nominal_env.u_sv_hi)
    p_ref, s_ref, feas_rate = _trim_references_for_feeder_feasibility(
        p_ref, s_ref, nominal_env.u_ch_lo, dataset.feeder_load_forecast[day_idx], dataset.pv_forecast_kw[day_idx],
        zeas, feeder, config.v_min_pu, config.max_loading,
    )
    return DayAheadEnvelope(
        p_ref_ch=p_ref, s_ref=s_ref, u_ch_lo=nominal_env.u_ch_lo, u_ch_hi=nominal_env.u_ch_hi,
        u_sv_hi=nominal_env.u_sv_hi, u_tot=nominal_env.u_tot,
        r_down_ch=np.clip(nominal_env.r_down_ch * best_blk[:, 3][None, :], 0.05 * nominal_env.u_ch_hi, p_ref - nominal_env.u_ch_lo),
        r_up_ch=np.clip(nominal_env.r_up_ch * best_blk[:, 2][None, :], 0.05 * nominal_env.u_ch_hi, nominal_env.u_ch_hi - p_ref),
        r_down_sv=np.clip(nominal_env.r_down_sv * best_blk[:, 3][None, :], 0.04 * nominal_env.u_sv_hi, s_ref),
        r_up_sv=np.clip(nominal_env.r_up_sv * best_blk[:, 2][None, :], 0.04 * nominal_env.u_sv_hi, nominal_env.u_sv_hi - s_ref),
        b_mig_bar=np.clip(nominal_env.b_mig_bar * best_blk[:, 4][None, :], 0.10 * mig_cap, mig_cap),
        x_bar_da=nominal_env.x_bar_da, feeder_feasible_rate=feas_rate,
        offline_time_s=time.perf_counter() - t_start, sampled_history_days=sampled_hist,
    )
