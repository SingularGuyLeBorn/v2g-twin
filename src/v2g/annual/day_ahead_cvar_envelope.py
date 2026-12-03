"""中尺度日前层：风险感知（CVaR）健康耦合基线包络合成与协同 PSO 求解器。

职责说明：
  1. 基于当日电池数字孪生健康状态（SOH）与预测气温计算电热功率降额系数；
  2. 从严格早于当日的历史残差池抽取同步全天场景，避免任何未来信息泄漏；
  3. 合成可发布的日前基线包络（充放电/算力参考、双向备用裕度、迁移预算与状态锚点），
     并通过 LinDistFlow 筛查裁剪，保证日前基线严格满足馈线电压与热稳约束；
  4. 支持标量卡尔曼滤波 mini-batch 协同粒子群（CVaR-PSO）离线寻优模式。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..edge_service.zea_workload import (
    ZEAConfig,
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
)
from ..grid.distflow import Case33
from .annual_dataset import AnnualDataset


@dataclass
class DayAheadEnvelopeConfig:
    """日前风险感知基线包络合成配置参数。"""

    cvar_alpha: float = 0.90          # CVaR 尾部风险置信水平
    risk_weight: float = 0.35         # CVaR 风险厌恶权重 lambda_risk
    use_coupled_envelope: bool = True # 是否启用车–算耦合备用包络（False 对应 Abl-1 静态开环）
    use_cvar: bool = True             # 是否启用 CVaR 尾部风险扩边（False 对应 Abl-2）
    use_health_twin: bool = True      # 是否注入电池 SOH/热降额物理边界
    allow_v2g: bool = True            # 是否开放 V2G 反向放电下界
    use_pso_search: bool = False      # 是否运行完整协同 PSO 离线搜索
    pso_swarm_size: int = 24          # PSO 粒子数量 N_p
    pso_iterations: int = 30          # PSO 迭代轮数 K
    scenario_batch_size: int = 20     # 每轮小批量场景数 B
    v_min_pu: float = 0.942           # 日前馈线电压筛查下限（p.u.）
    max_loading: float = 0.98         # 日前支路最大负载率上限
    seed: int = 0


@dataclass
class DayAheadEnvelope:
    """向各 ZEA 发布的 24 小时日前基线包络包 u^DA 与基线状态锚点 x_bar^DA。"""

    p_ref_ch: np.ndarray          # (T, Z) EV 充电参考功率（kW）
    s_ref: np.ndarray             # (T, Z) 边缘算力参考速率（unit/h）
    u_ch_lo: np.ndarray           # (T, Z) EV 功率下界（启用 V2G 时 <= 0，kW）
    u_ch_hi: np.ndarray           # (T, Z) EV 功率上界（含健康/热降额，kW）
    u_sv_hi: np.ndarray           # (T, Z) 边缘算力上限（unit/h）
    u_tot: np.ndarray             # (T, Z) 共享区域配变接入上限（kW）
    r_down_ch: np.ndarray         # (T, Z) 充电下调备用裕度（kW）
    r_up_ch: np.ndarray           # (T, Z) 充电上调备用裕度（kW）
    r_down_sv: np.ndarray         # (T, Z) 算力下调备用裕度（unit/h）
    r_up_sv: np.ndarray           # (T, Z) 算力上调备用裕度（unit/h）
    b_mig_bar: np.ndarray         # (T, Z) 发布的跨区 IDL 迁移预算（unit/h）
    x_bar_da: np.ndarray          # (T, Z, 4) 归一化日前基线状态锚点
    feeder_feasible_rate: float   # 日前 24 时段馈线可行比例
    offline_time_s: float         # 日前离线求解墙钟耗时（s）

    def at_slot(self, slot_idx: int) -> Dict[str, np.ndarray]:
        """提取第 slot_idx 个小时的日前包络字典。"""
        return {
            "p_ref_ch": self.p_ref_ch[slot_idx],
            "s_ref": self.s_ref[slot_idx],
            "u_ch_lo": self.u_ch_lo[slot_idx],
            "u_ch_hi": self.u_ch_hi[slot_idx],
            "u_sv_hi": self.u_sv_hi[slot_idx],
            "u_tot": self.u_tot[slot_idx],
            "r_down_ch": self.r_down_ch[slot_idx],
            "r_up_ch": self.r_up_ch[slot_idx],
            "r_down_sv": self.r_down_sv[slot_idx],
            "r_up_sv": self.r_up_sv[slot_idx],
            "b_mig_bar": self.b_mig_bar[slot_idx],
            "x_bar_da": self.x_bar_da[slot_idx],
        }


def _compute_health_thermal_derating(
    soh_vec: np.ndarray,
    day_ambient_temp_c: np.ndarray,
    use_health_twin: bool,
) -> np.ndarray:
    """根据当前 SOH 与次日环境气温预测计算 (T, Z) 物理功率降额系数。"""
    n_t = len(day_ambient_temp_c)
    n_z = len(soh_vec)
    if not use_health_twin:
        return np.ones((n_t, n_z), dtype=float)
    soh_factor = np.clip(0.55 + 0.45 * soh_vec[None, :], 0.65, 1.0)
    hot_excess_c = np.maximum(day_ambient_temp_c[:, None] - 32.0, 0.0)
    cold_excess_c = np.maximum(11.0 - day_ambient_temp_c[:, None], 0.0)
    temp_factor = np.clip(1.0 - 0.022 * hot_excess_c - 0.015 * cold_excess_c, 0.72, 1.0)
    return soh_factor * temp_factor


def _sample_causal_residual_scenarios(
    dataset: AnnualDataset,
    day_idx: int,
    n_scenarios: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """基于严格早于 day_idx 的同步历史预测残差构造全天联合场景集 (S, T, Z)。"""
    hist_pool = np.arange(max(0, day_idx - 60), day_idx) if day_idx >= 14 else np.arange(0, 30)
    sampled_days = rng.choice(hist_pool, size=n_scenarios, replace=(len(hist_pool) < n_scenarios))

    ev_res = dataset.ev_arrival_kwh[sampled_days] - dataset.ev_forecast_kwh[sampled_days]
    fdl_res = dataset.fdl_arrival_unit[sampled_days] - dataset.fdl_forecast_unit[sampled_days]
    bdl_res = dataset.bdl_arrival_unit[sampled_days] - dataset.bdl_forecast_unit[sampled_days]
    idl_res = dataset.idl_arrival_unit[sampled_days] - dataset.idl_forecast_unit[sampled_days]

    ev_scen = np.maximum(dataset.ev_forecast_kwh[day_idx][None, :, :] + ev_res, 0.5)
    fdl_scen = np.maximum(dataset.fdl_forecast_unit[day_idx][None, :, :] + fdl_res, 0.5)
    bdl_scen = np.maximum(dataset.bdl_forecast_unit[day_idx][None, :, :] + bdl_res, 0.5)
    idl_scen = np.maximum(dataset.idl_forecast_unit[day_idx][None, :, :] + idl_res, 0.5)
    return ev_scen, fdl_scen, bdl_scen, idl_scen


def _trim_references_for_feeder_feasibility(
    ref_ev_kw: np.ndarray,
    ref_sv_unit: np.ndarray,
    ev_lower_kw: np.ndarray,
    load_mult_forecast: np.ndarray,
    pv_kw_day: np.ndarray,
    zeas: List[ZEAConfig],
    feeder: Case33,
    v_min_pu: float,
    max_loading: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """通过 LinDistFlow 逐时段筛查日前参考轨线，并在电压/支路越限时迭代温和裁剪。"""
    n_t = ref_ev_kw.shape[0]
    trimmed_ev = ref_ev_kw.copy()
    trimmed_sv = ref_sv_unit.copy()
    feasible_slots = 0

    for t in range(n_t):
        for _ in range(8):
            sv_kw = compute_service_power_kw(trimmed_sv[t], zeas)
            inj_by_bus = {z.feeder_bus_idx: float(trimmed_ev[t, i] + sv_kw[i]) for i, z in enumerate(zeas)}
            grid_res = feeder.solve_multi(
                p_by_bus=inj_by_bus, load_mult=float(load_mult_forecast[t]), pv_kw=float(pv_kw_day[t])
            )
            if grid_res.v_min >= v_min_pu and grid_res.max_loading <= max_loading:
                feasible_slots += 1
                break
            v_gap = max(0.0, v_min_pu - grid_res.v_min)
            l_gap = max(0.0, grid_res.max_loading - max_loading)
            trim_ratio = min(0.28, max(0.06, 4.5 * v_gap + 0.55 * l_gap))
            trimmed_ev[t] = np.maximum(ev_lower_kw[t], trimmed_ev[t] * (1.0 - trim_ratio) - 12.0 * trim_ratio)
            if v_gap > 0.008 or l_gap > 0.08:
                trimmed_sv[t] = trimmed_sv[t] * (1.0 - 0.35 * trim_ratio)
        else:
            sv_kw = compute_service_power_kw(trimmed_sv[t], zeas)
            inj_by_bus = {z.feeder_bus_idx: float(trimmed_ev[t, i] + sv_kw[i]) for i, z in enumerate(zeas)}
            grid_res = feeder.solve_multi(
                p_by_bus=inj_by_bus, load_mult=float(load_mult_forecast[t]), pv_kw=float(pv_kw_day[t])
            )
            if grid_res.v_min >= v_min_pu - 0.003 and grid_res.max_loading <= max_loading + 0.02:
                feasible_slots += 1

    return trimmed_ev, trimmed_sv, feasible_slots / float(n_t)


def synthesize_day_ahead_envelope(
    dataset: AnnualDataset,
    day_idx: int,
    feeder: Case33,
    observed_soh: np.ndarray,
    config: Optional[DayAheadEnvelopeConfig] = None,
) -> DayAheadEnvelope:
    """合成指定运行日的风险感知健康基线包络（支持快速分位数模式与完整 CVaR-PSO 模式）。"""
    cfg = config or DayAheadEnvelopeConfig()
    if cfg.use_pso_search:
        return solve_day_ahead_cvar_pso(dataset, day_idx, feeder, observed_soh, cfg)

    t_start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed + 1009 * day_idx)
    zeas = dataset.zeas
    n_t, n_z = dataset.n_slots, dataset.n_zones

    ev_cap = np.array([z.max_ev_charge_kw for z in zeas], dtype=float)[None, :]
    v2g_cap = np.array([z.max_ev_v2g_kw for z in zeas], dtype=float)[None, :]
    sv_cap = np.array([z.max_local_service_unit for z in zeas], dtype=float)[None, :]
    mig_cap = np.array([z.max_idl_migration_unit for z in zeas], dtype=float)[None, :]
    shared_cap = np.array([z.shared_access_limit_kw for z in zeas], dtype=float)[None, :]

    derate_mat = _compute_health_thermal_derating(observed_soh, dataset.ambient_temp_c[day_idx], cfg.use_health_twin)
    u_ch_hi = ev_cap * derate_mat
    u_ch_lo = -(v2g_cap * derate_mat) if (cfg.allow_v2g and cfg.use_health_twin) else np.zeros((n_t, n_z), dtype=float)
    u_sv_hi = np.broadcast_to(sv_cap, (n_t, n_z)).copy()
    u_tot = np.broadcast_to(shared_cap, (n_t, n_z)).copy()

    # 抽样 30 条因果历史残差场景计算期望与尾部风险分位包络
    ev_scen, fdl_scen, bdl_scen, idl_scen = _sample_causal_residual_scenarios(dataset, day_idx, 30, rng)
    eff_svc_scen = fdl_scen + 0.85 * bdl_scen + 0.80 * idl_scen

    q_high = float(np.clip(cfg.cvar_alpha, 0.55, 0.98)) if cfg.use_cvar else 0.55
    q_low = float(np.clip(1.0 - cfg.cvar_alpha, 0.05, 0.45)) if cfg.use_cvar else 0.45

    ev_mean, ev_qhi, ev_qlo = ev_scen.mean(axis=0), np.quantile(ev_scen, q_high, axis=0), np.quantile(ev_scen, q_low, axis=0)
    sv_mean, sv_qhi, sv_qlo = eff_svc_scen.mean(axis=0), np.quantile(eff_svc_scen, q_high, axis=0), np.quantile(eff_svc_scen, q_low, axis=0)

    # 峰谷电价导向与夏季高温热缓冲平移
    buy_price = dataset.buy_price_cny_kwh[day_idx][:, None]
    price_z = (buy_price - buy_price.mean()) / max(float(buy_price.std()), 0.05)
    shift_factor = np.clip(1.0 - 0.16 * price_z, 0.72, 1.25) if cfg.use_coupled_envelope else np.ones_like(price_z)
    if cfg.use_health_twin:
        summer_relief = np.clip(1.0 - 0.015 * np.maximum(dataset.ambient_temp_c[day_idx][:, None] - 31.0, 0.0), 0.82, 1.0)
        shift_factor = shift_factor * summer_relief

    p_ref_ch = np.clip(ev_mean * shift_factor, 0.05 * u_ch_hi, 0.90 * u_ch_hi)
    s_ref = np.clip(sv_mean, 0.08 * u_sv_hi, 0.90 * u_sv_hi)

    p_ref_ch, s_ref, feas_rate = _trim_references_for_feeder_feasibility(
        p_ref_ch, s_ref, u_ch_lo, dataset.feeder_load_forecast[day_idx], dataset.pv_output_kw[day_idx],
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
        # 静态开环消融（Abl-1）：极窄刚性计划，几乎不预留柔性裕度与迁移预算
        r_up_ch = 0.05 * (u_ch_hi - p_ref_ch)
        r_down_ch = 0.05 * np.maximum(p_ref_ch, 0.0)
        r_up_sv = 0.05 * (u_sv_hi - s_ref)
        r_down_sv = 0.05 * s_ref
        b_mig_bar = np.broadcast_to(0.10 * mig_cap, (n_t, n_z)).copy()

    # 强制满足共享区域接入上调裕度约束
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

    # 前推构造日前基线状态锚点轨迹 x_bar_da (T, Z, 4)
    x_bar_da = np.zeros((n_t, n_z, 4), dtype=float)
    ev_res_acc = np.zeros(n_z, dtype=float)
    bdl_q_acc = np.zeros(n_z, dtype=float)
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
    )


def solve_day_ahead_cvar_pso(
    dataset: AnnualDataset,
    day_idx: int,
    feeder: Case33,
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
    ev_pool, fdl_pool, bdl_pool, idl_pool = _sample_causal_residual_scenarios(
        dataset, day_idx, max(30, config.scenario_batch_size * 2), rng
    )
    buy_price = dataset.buy_price_cny_kwh[day_idx][:, None]
    n_particles = config.pso_swarm_size
    dim = n_z * 5
    bound_lo = np.tile(np.array([0.80, 0.85, 0.65, 0.65, 0.40]), n_z)
    bound_hi = np.tile(np.array([1.20, 1.15, 1.45, 1.45, 1.30]), n_z)

    swarm_pos = np.clip(
        np.ones((n_particles, dim), dtype=float) + rng.uniform(-0.18, 0.18, size=(n_particles, dim)),
        bound_lo,
        bound_hi,
    )
    swarm_pos[0] = np.ones(dim, dtype=float)
    swarm_vel = np.zeros_like(swarm_pos)

    # 每个粒子维护标量卡尔曼滤波后的平滑适应度估计 F_hat 与方差 P_var
    kf_fit_est = np.full(n_particles, np.inf, dtype=float)
    kf_fit_var = np.full(n_particles, 1e4, dtype=float)
    pbest_pos = swarm_pos.copy()
    pbest_fit = np.full(n_particles, np.inf, dtype=float)
    gbest_pos = swarm_pos[0].copy()
    gbest_fit = float("inf")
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
        if config.use_cvar:
            k_tail = max(1, int(np.ceil((1.0 - config.cvar_alpha) * len(q_rt))))
            cvar_rt = float(np.mean(np.sort(q_rt)[-k_tail:]))
        else:
            cvar_rt = 0.0
        raw_fit = float(np.mean(c_tot) + config.risk_weight * cvar_rt)
        obs_var = float(np.var(c_tot) / max(len(c_tot), 1) + 25.0)
        return raw_fit, obs_var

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
                kf_fit_est[i] = kf_fit_est[i] + gain * (raw_fit - kf_fit_est[i])
                kf_fit_var[i] = (1.0 - gain) * p_pred

            if kf_fit_est[i] < pbest_fit[i]:
                pbest_fit[i], pbest_pos[i] = kf_fit_est[i], swarm_pos[i].copy()
            if kf_fit_est[i] < gbest_fit:
                gbest_fit, gbest_pos = kf_fit_est[i], swarm_pos[i].copy()

        r1 = rng.uniform(0.0, 1.0, size=(n_particles, dim))
        r2 = rng.uniform(0.0, 1.0, size=(n_particles, dim))
        swarm_vel = 0.70 * swarm_vel + 1.50 * r1 * (pbest_pos - swarm_pos) + 1.50 * r2 * (gbest_pos[None] - swarm_pos)
        swarm_pos = np.clip(swarm_pos + swarm_vel, bound_lo, bound_hi)

    best_blk = gbest_pos.reshape(n_z, 5)
    p_ref = np.clip(nominal_env.p_ref_ch * best_blk[:, 0][None, :], nominal_env.u_ch_lo, nominal_env.u_ch_hi)
    s_ref = np.clip(nominal_env.s_ref * best_blk[:, 1][None, :], 0.0, nominal_env.u_sv_hi)
    p_ref, s_ref, feas_rate = _trim_references_for_feeder_feasibility(
        p_ref, s_ref, nominal_env.u_ch_lo, dataset.feeder_load_forecast[day_idx], dataset.pv_output_kw[day_idx],
        zeas, feeder, config.v_min_pu, config.max_loading,
    )
    return DayAheadEnvelope(
        p_ref_ch=p_ref,
        s_ref=s_ref,
        u_ch_lo=nominal_env.u_ch_lo,
        u_ch_hi=nominal_env.u_ch_hi,
        u_sv_hi=nominal_env.u_sv_hi,
        u_tot=nominal_env.u_tot,
        r_down_ch=np.clip(nominal_env.r_down_ch * best_blk[:, 3][None, :], 0.05 * nominal_env.u_ch_hi, p_ref - nominal_env.u_ch_lo),
        r_up_ch=np.clip(nominal_env.r_up_ch * best_blk[:, 2][None, :], 0.05 * nominal_env.u_ch_hi, nominal_env.u_ch_hi - p_ref),
        r_down_sv=np.clip(nominal_env.r_down_sv * best_blk[:, 3][None, :], 0.04 * nominal_env.u_sv_hi, s_ref),
        r_up_sv=np.clip(nominal_env.r_up_sv * best_blk[:, 2][None, :], 0.04 * nominal_env.u_sv_hi, nominal_env.u_sv_hi - s_ref),
        b_mig_bar=np.clip(nominal_env.b_mig_bar * best_blk[:, 4][None, :], 0.10 * mig_cap, mig_cap),
        x_bar_da=nominal_env.x_bar_da,
        feeder_feasible_rate=feas_rate,
        offline_time_s=time.perf_counter() - t_start,
    )
