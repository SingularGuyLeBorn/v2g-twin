"""P3 调度求解器总入口：导出全家族策略、训练器并向 GLOBAL_POLICY_REGISTRY 注册。"""

from __future__ import annotations

from ..base import GLOBAL_POLICY_REGISTRY, PolicyRegistry, PolicySpecMeta, WallClockTimedPolicy
from .common_rl import (
    AdaptiveHPO,
    ConvergenceDecision,
    PlateauEscapeConfig,
    PlateauEscapeMonitor,
    RunningObsNormalizer,
    UnifiedReplayBuffer,
    compute_quantile_huber_loss,
    select_compute_device,
    tanh_squashed_gaussian_sample_and_logp,
    tanh_squashed_log_prob_at,
)
from .distributed import AsyncGossipADMMPolicy, DistributedADMMPolicy
from .evolutionary import (
    LinearControlPolicy,
    NetworkEAPolicy,
    train_network_ea,
    train_station_ea,
    train_station_nsga,
)
from .milp_solvers import (
    AnnualOracleMILPPolicy,
    AnnualRollingMILPPolicy,
    CausalAGCPredictor,
    CausalAGCReserveMaxMILPPolicy,
    ExactDistFlowMILPPolicy,
    ExactPerEVOracleMILP,
    ExactTrajectoryCeilingSolver,
    OracleMILPPolicy,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
    ScenarioTreeStochMILPPolicy,
    StandardMILPPolicy,
)
from .mpc_solvers import (
    GridAwareMPCPolicy,
    NetworkCoupledMPCPolicy,
    Scenario,
    SingleStationMPCPolicy,
    SingleStationStochasticPlanner,
    make_scenarios,
)
from .opd_distill import (
    AnnualOPDStudentPolicy,
    StationOPDStudentPolicy,
    train_annual_opd_student,
    train_station_opd_student,
)
from .param_policy import DEFAULT_CAUSAL_THETA, ParametricCausalPolicy
from .rl_annual import (
    AnnualCVaRSACAgent,
    AnnualCentralizedPPOAgent,
    AnnualCentralizedTD3Agent,
    AnnualGNNMAPPOAgent,
    train_annual_cvar_sac,
    train_annual_gnn_mappo,
    train_annual_ppo,
    train_annual_td3,
)
from .rl_station import (
    StationActorPolicyWrapper,
    StationMAPGPolicy,
    train_station_cvar_sac,
    train_station_discrete_quantile_rl,
    train_station_ppo_variant,
    train_station_td3_or_ddpg,
)
from .rule_based import (
    AdaptiveRobustPolicy,
    KFRollingGainParams,
    KFRollingPolicy,
    OpenLoopStaticPolicy,
    SingleStationCEMPolicy,
    SingleStationRulePolicy,
    StochasticDispatchPolicy,
)


def _register_all_policies() -> None:
    """将全部迁移完成的可复现策略按路线与栈注册进全局策略注册表。"""
    regs = [
        (PolicySpecMeta("OpenLoop", "rule", "projected", "annual"), OpenLoopStaticPolicy),
        (PolicySpecMeta("KF-Rolling", "rule", "projected", "annual"), KFRollingPolicy),
        (PolicySpecMeta("SSD", "stochastic", "projected", "annual"), StochasticDispatchPolicy),
        (PolicySpecMeta("ARO", "robust", "projected", "annual"), AdaptiveRobustPolicy),
        (PolicySpecMeta("ParametricCausal", "rule", "projected", "annual"), ParametricCausalPolicy),
        (PolicySpecMeta("G-MPC", "mpc", "embedded", "annual"), GridAwareMPCPolicy),
        (PolicySpecMeta("Net-MPC", "mpc", "embedded", "annual"), NetworkCoupledMPCPolicy),
        (PolicySpecMeta("Rolling-MILP", "milp", "embedded", "annual"), AnnualRollingMILPPolicy),
        (PolicySpecMeta("Oracle-MILP", "milp", "embedded", "annual", uses_privileged_info=True), AnnualOracleMILPPolicy),
        (PolicySpecMeta("Network-EA", "ea", "projected", "annual"), NetworkEAPolicy),
        (PolicySpecMeta("Distributed-ADMM", "distributed", "projected", "both"), DistributedADMMPolicy),
        (PolicySpecMeta("Async-Gossip-ADMM", "distributed", "projected", "both"), AsyncGossipADMMPolicy),
        (PolicySpecMeta("rule", "rule", "projected", "single_station"), SingleStationRulePolicy),
        (PolicySpecMeta("mpc", "mpc", "embedded", "single_station"), SingleStationMPCPolicy),
        (PolicySpecMeta("stochastic", "stochastic", "embedded", "single_station"), SingleStationStochasticPlanner),
        (PolicySpecMeta("std_milp", "milp", "embedded", "single_station"), StandardMILPPolicy),
        (PolicySpecMeta("rolling_milp", "milp", "embedded", "single_station"), RollingMILPPolicy),
        (PolicySpecMeta("reserve_max_milp", "milp", "embedded", "single_station"), ReserveMaxMILPPolicy),
        (PolicySpecMeta("causal_agc_reserve_milp", "milp", "embedded", "single_station"), CausalAGCReserveMaxMILPPolicy),
        (PolicySpecMeta("scenario_tree_stoch_milp", "milp", "embedded", "single_station"), ScenarioTreeStochMILPPolicy),
        (PolicySpecMeta("exact_distflow_milp", "milp", "embedded", "single_station"), ExactDistFlowMILPPolicy),
        (PolicySpecMeta("oracle_milp", "milp", "embedded", "single_station", uses_privileged_info=True), OracleMILPPolicy),
        (PolicySpecMeta("archived_mapg", "rl_archived", "projected", "single_station"), StationMAPGPolicy),
    ]
    for meta, cls in regs:
        GLOBAL_POLICY_REGISTRY.register(meta, cls)


_register_all_policies()

__all__ = [
    "PolicyRegistry",
    "PolicySpecMeta",
    "GLOBAL_POLICY_REGISTRY",
    "WallClockTimedPolicy",
    "RunningObsNormalizer",
    "UnifiedReplayBuffer",
    "tanh_squashed_gaussian_sample_and_logp",
    "tanh_squashed_log_prob_at",
    "compute_quantile_huber_loss",
    "PlateauEscapeConfig",
    "ConvergenceDecision",
    "PlateauEscapeMonitor",
    "AdaptiveHPO",
    "select_compute_device",
    "DEFAULT_CAUSAL_THETA",
    "ParametricCausalPolicy",
    "KFRollingGainParams",
    "OpenLoopStaticPolicy",
    "KFRollingPolicy",
    "StochasticDispatchPolicy",
    "AdaptiveRobustPolicy",
    "SingleStationRulePolicy",
    "SingleStationCEMPolicy",
    "GridAwareMPCPolicy",
    "NetworkCoupledMPCPolicy",
    "SingleStationMPCPolicy",
    "Scenario",
    "make_scenarios",
    "SingleStationStochasticPlanner",
    "StandardMILPPolicy",
    "RollingMILPPolicy",
    "ReserveMaxMILPPolicy",
    "CausalAGCPredictor",
    "CausalAGCReserveMaxMILPPolicy",
    "OracleMILPPolicy",
    "ExactPerEVOracleMILP",
    "ScenarioTreeStochMILPPolicy",
    "ExactDistFlowMILPPolicy",
    "ExactTrajectoryCeilingSolver",
    "AnnualRollingMILPPolicy",
    "AnnualOracleMILPPolicy",
    "DistributedADMMPolicy",
    "AsyncGossipADMMPolicy",
    "NetworkEAPolicy",
    "train_network_ea",
    "LinearControlPolicy",
    "train_station_ea",
    "train_station_nsga",
    "AnnualCVaRSACAgent",
    "AnnualGNNMAPPOAgent",
    "AnnualCentralizedTD3Agent",
    "AnnualCentralizedPPOAgent",
    "train_annual_cvar_sac",
    "train_annual_gnn_mappo",
    "train_annual_td3",
    "train_annual_ppo",
    "StationActorPolicyWrapper",
    "StationMAPGPolicy",
    "train_station_cvar_sac",
    "train_station_td3_or_ddpg",
    "train_station_ppo_variant",
    "train_station_discrete_quantile_rl",
    "AnnualOPDStudentPolicy",
    "StationOPDStudentPolicy",
    "train_annual_opd_student",
    "train_station_opd_student",
]
