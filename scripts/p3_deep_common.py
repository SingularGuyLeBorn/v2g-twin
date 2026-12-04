"""P3 四维深度实验共享环境构造、检查点复用与指标摘要工具。"""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from v2g.core.paths import RESULTS_DIR
from v2g.problem.dispatch import (
    AnnualCoupledDispatchEnv,
    build_reinforced_ieee33_spec,
    build_scaled_zea_configs,
    load_annual_dataset,
    make_annual_case_spec,
)
from v2g.solvers.dispatch import (
    AnnualCVaRSACAgent,
    AnnualGNNMAPPOAgent,
    train_annual_cvar_sac,
    train_annual_gnn_mappo,
)
from v2g.solvers.estimation import (
    AggregateFleetBatteryObserver,
    KalmanBeliefFilterParams,
    ZEAKalmanBeliefFilter,
)
from v2g.solvers.flexibility import (
    AggregateFleetFlexSolver,
    DayAheadEnvelopeConfig,
    TwoStageZEASafetyShield,
    synthesize_day_ahead_envelope,
)
from v2g.solvers.network import LinDistFlowSolver, solve_ac_multi


OUT_DIR: Path = RESULTS_DIR / "p3_dispatch"
CKPT_DIR: Path = OUT_DIR / "ckpt"
SAC_SEED0_CKPT: Path = CKPT_DIR / "cvar_sac_seed0_full.pt"
GNN_SEED0_CKPT: Path = CKPT_DIR / "gnn_mappo_seed0.pt"
SAC_RN_CKPT: Path = CKPT_DIR / "cvar_sac_risk_neutral.pt"

TRAIN_DAYS = list(range(0, 250))
VAL_DAYS = list(range(250, 259))
TEST_DAYS = list(range(259, 365))


def build_custom_env(
    *,
    case: str = "B",
    n_zones: int = 10,
    seed: int = 0,
    obs_noise_scale: Optional[float] = None,
    packet_drop_rate: Optional[float] = None,
    v_loss_cny_per_pt: Optional[float] = None,
    deg_cost_allocation_factor: Optional[float] = None,
    intervention_price_lambda: Optional[float] = None,
    use_health_twin: Optional[bool] = None,
    use_safety_shield: Optional[bool] = None,
    allow_v2g: Optional[bool] = None,
    audit_ac_power_flow: bool = False,
    ac_voltage_margin_pu: float = 0.0,
    da_cfg: Optional[DayAheadEnvelopeConfig] = None,
    use_belief_kf: bool = True,
    kf_obs_noise_var: float = 0.025,
    observer_init_unc: float = 0.015,
    observer_soc_gain: float = 0.15,
    cell_spread_v: float = 0.0,
    p_min_charge_kw: float = 0.0,
    wake_fail_prob: float = 0.0,
    calendar_aware_cdeg_weight: float = 0.0,
) -> AnnualCoupledDispatchEnv:
    """构建支持参数覆盖与组件消融的可控年度耦合调度环境。"""
    ds = load_annual_dataset(n_zones=n_zones)
    zeas = build_scaled_zea_configs(n_zones)
    feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas])
    solver = LinDistFlowSolver(feeder)

    base_spec = make_annual_case_spec(
        case=case,
        n_zones=n_zones,
        seed=seed,
        audit_ac_power_flow=audit_ac_power_flow,
    )
    led = base_spec.ledger
    if v_loss_cny_per_pt is not None:
        led = replace(led, v_loss_cny_per_pt=float(v_loss_cny_per_pt))
    if deg_cost_allocation_factor is not None:
        led = replace(led, deg_cost_allocation_factor=float(deg_cost_allocation_factor))

    con = base_spec.constraints
    if use_health_twin is not None:
        con = replace(con, use_health_twin=bool(use_health_twin))
    if use_safety_shield is not None:
        con = replace(con, use_safety_shield=bool(use_safety_shield))
    if allow_v2g is not None:
        con = replace(con, allow_v2g=bool(allow_v2g))

    proj = base_spec.projection
    if intervention_price_lambda is not None:
        proj = replace(proj, intervention_price_lambda=float(intervention_price_lambda))

    spec = replace(
        base_spec,
        ledger=led,
        constraints=con,
        projection=proj,
        obs_noise_scale=float(obs_noise_scale) if obs_noise_scale is not None else base_spec.obs_noise_scale,
        packet_drop_rate=float(packet_drop_rate) if packet_drop_rate is not None else base_spec.packet_drop_rate,
    )

    env_fn = functools.partial(synthesize_day_ahead_envelope, config=da_cfg) if da_cfg is not None else synthesize_day_ahead_envelope
    belief_kf = (
        ZEAKalmanBeliefFilter(
            n_zones=n_zones,
            params=KalmanBeliefFilterParams(obs_noise_var=float(kf_obs_noise_var)),
        )
        if use_belief_kf
        else None
    )

    return AnnualCoupledDispatchEnv(
        dataset=ds,
        spec=spec,
        feeder=feeder,
        feeder_solver=solver,
        battery_observer=AggregateFleetBatteryObserver(
            n_zones=n_zones,
            init_unc=float(observer_init_unc),
            soc_gain=float(observer_soc_gain),
        ),
        flex_solver=AggregateFleetFlexSolver(
            zeas=zeas,
            cell_spread_v=float(cell_spread_v),
            p_min_charge_kw=float(p_min_charge_kw),
            wake_fail_prob=float(wake_fail_prob),
            calendar_aware_cdeg_weight=float(calendar_aware_cdeg_weight),
        ),
        envelope_fn=env_fn,
        belief_filter=belief_kf,
        shield=TwoStageZEASafetyShield(
            zeas=zeas,
            feeder=feeder,
            ac_voltage_margin_pu=float(ac_voltage_margin_pu),
        ),
        ac_auditor=solve_ac_multi if audit_ac_power_flow else None,
        zeas=zeas,
    )


def compact_summary(res: Dict[str, Any]) -> Dict[str, float]:
    """提取统一的 106 天闭环核心指标字典。"""
    s = res["summary"]
    daily = res.get("daily", [])
    mean_dev = float(np.mean([r["cost_dev"] for r in daily])) if daily else 0.0
    mean_edge = float(np.mean([r["cost_edge"] for r in daily])) if daily else 0.0
    return {
        "mean_daily_cost": float(s["mean_daily_cost"]),
        "std_daily_cost": float(s["std_daily_cost"]),
        "cvar90_daily_cost": float(s["cvar90_daily_cost"]),
        "mean_elec_cost": float(s["mean_elec_cost"]),
        "mean_deg_cost": float(s["mean_deg_cost"]),
        "mean_dev_cost": mean_dev,
        "mean_edge_cost": mean_edge,
        "mean_ev_unserved_kwh": float(s["mean_ev_unserved_kwh"]),
        "mean_bdl_backlog": float(s["mean_bdl_backlog"]),
        "feeder_viol_pct": float(s["feeder_viol_pct"]),
        "v_min_overall": float(s["v_min_overall"]),
        "ac_viol_pct": float(s["ac_viol_pct"]),
        "ac_max_voltage_diff": float(s["ac_max_voltage_diff"]),
        "shield_trig_pct": float(s["shield_trig_pct"]),
        "mean_intervention_norm": float(s["mean_intervention_norm"]),
        "cum_soh_fade_pt": float(s["cum_soh_fade_pt"]),
        "policy_ms_mean": float(s["policy_ms_mean"]),
    }


def load_or_train_sac_seed0() -> AnnualCVaRSACAgent:
    """加载或自动训练并缓存带双分位 Critic 权重的 CVaR-SAC (seed=0)。"""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if SAC_SEED0_CKPT.exists():
        ag = AnnualCVaRSACAgent.load(str(SAC_SEED0_CKPT), prefer_cuda=True)
        if ag.critics is not None:
            return ag
    env_b = build_custom_env(case="B", seed=0)
    ag = train_annual_cvar_sac(
        env_b, TRAIN_DAYS, n_episodes=48, batch_size=128, use_warm_start=True,
        val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    ag.save(str(SAC_SEED0_CKPT))
    return ag


def load_or_train_gnn_seed0() -> AnnualGNNMAPPOAgent:
    """加载或自动训练并缓存 GNN-MAPPO (seed=0)。"""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if GNN_SEED0_CKPT.exists():
        return AnnualGNNMAPPOAgent.load(str(GNN_SEED0_CKPT), prefer_cuda=True)
    fallback = CKPT_DIR / "gnn_mappo_case_b.pt"
    if fallback.exists():
        return AnnualGNNMAPPOAgent.load(str(fallback), prefer_cuda=True)
    env_b = build_custom_env(case="B", seed=0)
    ag = train_annual_gnn_mappo(env_b, TRAIN_DAYS, n_updates=14, episodes_per_update=4, seed=0, prefer_cuda=True)
    ag.save(str(GNN_SEED0_CKPT))
    return ag


def load_or_train_risk_neutral_sac() -> AnnualCVaRSACAgent:
    """加载或自动训练并缓存风险中性 SAC (risk_weight=0.0, seed=0)。"""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if SAC_RN_CKPT.exists():
        return AnnualCVaRSACAgent.load(str(SAC_RN_CKPT), prefer_cuda=True, name="SAC-RiskNeutral")
    env_b = build_custom_env(case="B", seed=0)
    ag = train_annual_cvar_sac(
        env_b, TRAIN_DAYS, n_episodes=48, batch_size=128, risk_weight=0.0,
        use_warm_start=True, val_days=VAL_DAYS, seed=0, prefer_cuda=True,
    )
    ag.save(str(SAC_RN_CKPT))
    return ag
