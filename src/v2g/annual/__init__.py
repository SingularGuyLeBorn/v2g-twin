"""全年（365 天）健康感知车–算–网三尺度耦合仿真与求解子包。

目录职责清晰划分：
  - 问题与物理层：annual_dataset.py（全年数据）、annual_coupled_env.py（三尺度耦合闭环环境）
  - 日前包络层：day_ahead_cvar_envelope.py（风险感知日前健康包络与 CVaR-PSO 优化器）
  - 实时求解层：rolling_rl_agents.py（集中式 CVaR-SAC 与分布式 GNN-MAPPO）、
                rolling_benchmarks.py（主流外部基准与全年评测统计引擎）
"""

from .annual_dataset import AnnualDataset, SEASON_NAMES, load_annual_dataset
from .day_ahead_cvar_envelope import (
    DayAheadEnvelopeConfig,
    DayAheadEnvelope,
    synthesize_day_ahead_envelope,
    solve_day_ahead_cvar_pso,
)
from .annual_coupled_env import (
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    build_reinforced_ieee33_feeder,
)
from .rolling_rl_agents import (
    CentralizedCVaRSACAgent,
    DistributedGNNMAPPOAgent,
    CVaRSACTrainConfig,
    GNNMAPPOTrainConfig,
    compute_causal_belief_anchor_action,
    train_centralized_cvar_sac,
    train_distributed_gnn_mappo,
)
from .rolling_benchmarks import (
    OpenLoopStaticPolicy,
    KFRollingPolicy,
    StochasticDispatchPolicy,
    AdaptiveRobustPolicy,
    GridAwareMPCPolicy,
    compute_upper_cvar,
    compute_paired_wilcoxon_ci,
    evaluate_multi_day_closed_loop,
)
from .network_family_solvers import (
    NetworkCoupledMPCPolicy,
    NetworkEAPolicy,
    NetworkEATrainConfig,
    train_network_ea_policy,
    NetworkTD3TrainConfig,
    CentralizedTD3Agent,
    train_network_td3,
    NetworkPPOTrainConfig,
    CentralizedPPOAgent,
    train_network_ppo,
)
from .training_progress import TrainingProgressMonitor, format_duration_mmss

__all__ = [
    "AnnualDataset",
    "SEASON_NAMES",
    "load_annual_dataset",
    "DayAheadEnvelopeConfig",
    "DayAheadEnvelope",
    "synthesize_day_ahead_envelope",
    "solve_day_ahead_cvar_pso",
    "AnnualCoupledEnvConfig",
    "AnnualCoupledZEAEnv",
    "build_reinforced_ieee33_feeder",
    "CentralizedCVaRSACAgent",
    "DistributedGNNMAPPOAgent",
    "CVaRSACTrainConfig",
    "GNNMAPPOTrainConfig",
    "compute_causal_belief_anchor_action",
    "train_centralized_cvar_sac",
    "train_distributed_gnn_mappo",
    "OpenLoopStaticPolicy",
    "KFRollingPolicy",
    "StochasticDispatchPolicy",
    "AdaptiveRobustPolicy",
    "GridAwareMPCPolicy",
    "compute_upper_cvar",
    "compute_paired_wilcoxon_ci",
    "evaluate_multi_day_closed_loop",
    "NetworkCoupledMPCPolicy",
    "NetworkEAPolicy",
    "NetworkEATrainConfig",
    "train_network_ea_policy",
    "NetworkTD3TrainConfig",
    "CentralizedTD3Agent",
    "train_network_td3",
    "NetworkPPOTrainConfig",
    "CentralizedPPOAgent",
    "train_network_ppo",
    "TrainingProgressMonitor",
    "format_duration_mmss",
]
