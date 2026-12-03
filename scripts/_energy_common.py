"""Energy 论文 Case A–D 共享数据划分、检查点缓存与多随机种子训练工具模块。"""

from __future__ import annotations

from typing import Dict, List, Sequence

from v2g.annual import (
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    AnnualDataset,
    CVaRSACTrainConfig,
    CentralizedCVaRSACAgent,
    DayAheadEnvelopeConfig,
    DistributedGNNMAPPOAgent,
    GNNMAPPOTrainConfig,
    train_centralized_cvar_sac,
    train_distributed_gnn_mappo,
)
from v2g.core.paths import DATA_DIR

RESULTS_DIR = DATA_DIR.parent / "results" / "energy_paper"
CKPT_DIR = RESULTS_DIR / "checkpoints"

# 严格无时间泄露的双轨数据集划分：
# 轨道 1 —— 实测 181 天 UrbanEV（第 0..180 天）：前 144 天训练 / 后 37 天测试
NATIVE_TRAIN_DAYS: List[int] = list(range(0, 144))
NATIVE_TEST_DAYS: List[int] = list(range(144, 181))

# 轨道 2 —— 全年四季分层划分（与实测 37 天测试集第 144..180 天零重叠）
ANNUAL_TRAIN_DAYS: List[int] = (
    list(range(0, 68))       # 秋季训练集（68 天）
    + list(range(91, 144))   # 冬季训练集（53 天）
    + list(range(181, 250))  # 春季训练集（69 天）
    + list(range(273, 342))  # 夏季训练集（69 天）
)  # 合计 259 天训练日

ANNUAL_UNSEEN_TEST_DAYS: List[int] = (
    list(range(68, 91))      # 秋季未见测试日（23 天）
    + list(range(144, 181))  # 冬季未见测试日（含实测 37 天轨道）
    + list(range(250, 273))  # 春季未见测试日（23 天）
    + list(range(342, 365))  # 夏季未见测试日（23 天）
)  # 合计 106 天严格未见四季测试日

ANNUAL_FULL_365_DAYS: List[int] = list(range(365))

# 四个代表性季节典型日（均位于严格未见测试集 ANNUAL_UNSEEN_TEST_DAYS 内）
SEASONAL_REP_DAYS: Dict[str, int] = {
    "Spring": 260,
    "Summer": 352,  # 深圳 8 月极端高温热浪日
    "Autumn": 78,
    "Winter": 162,  # 深圳 2 月实测低温典型日
}


def ensure_output_dirs():
    """确保实验结果目录与模型检查点目录存在。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)


def get_or_train_cvar_sac_agents(
    dataset: AnnualDataset,
    seeds: Sequence[int] = (0, 1, 2),
    n_episodes: int = 240,
    use_safety_shield: bool = True,
    use_warm_start: bool = True,
    tag: str = "safe_rl",
    force_retrain: bool = False,
) -> List[CentralizedCVaRSACAgent]:
    """加载已缓存的多随机种子集中式 CVaR-SAC（或 Vanilla-SAC）模型，若不存在则现场训练并落盘。"""
    ensure_output_dirs()
    agents: List[CentralizedCVaRSACAgent] = []
    for seed in seeds:
        ckpt_path = CKPT_DIR / f"{tag}_z{dataset.n_zones}_seed{seed}.pt"
        if ckpt_path.exists() and not force_retrain:
            agents.append(CentralizedCVaRSACAgent.load(str(ckpt_path), name=tag))
            continue

        train_env = AnnualCoupledZEAEnv(
            dataset,
            env_cfg=AnnualCoupledEnvConfig(
                use_health_twin=True,
                use_safety_shield=use_safety_shield,
                use_kalman_belief=True,
                allow_v2g=True,
                seed=100 + seed,
            ),
            da_cfg=DayAheadEnvelopeConfig(
                cvar_alpha=0.90,
                use_coupled_envelope=use_safety_shield,
                use_cvar=use_safety_shield,
                use_health_twin=True,
                allow_v2g=True,
                seed=seed,
            ),
        )
        train_cfg = CVaRSACTrainConfig(
            n_episodes=n_episodes,
            seed=seed,
            use_warm_start=use_warm_start,
            bc_warm_steps=180 if use_warm_start else 0,
            bc_decay_episodes=75 if use_warm_start else 0,
        )
        agent = train_centralized_cvar_sac(train_env, ANNUAL_TRAIN_DAYS, cfg=train_cfg, name=tag)
        agent.save(str(ckpt_path))
        agents.append(agent)
    return agents


def get_or_train_gnn_mappo_agents(
    dataset: AnnualDataset,
    seeds: Sequence[int] = (0, 1, 2),
    n_updates: int = 60,
    tag: str = "gnn_mappo",
    force_retrain: bool = False,
) -> List[DistributedGNNMAPPOAgent]:
    """加载已缓存的多随机种子分布式拓扑感知 GNN-MAPPO 模型，若不存在则现场训练并落盘。"""
    ensure_output_dirs()
    agents: List[DistributedGNNMAPPOAgent] = []
    for seed in seeds:
        ckpt_path = CKPT_DIR / f"{tag}_z{dataset.n_zones}_seed{seed}.pt"
        if ckpt_path.exists() and not force_retrain:
            agents.append(DistributedGNNMAPPOAgent.load(str(ckpt_path), name=tag))
            continue

        train_env = AnnualCoupledZEAEnv(
            dataset,
            env_cfg=AnnualCoupledEnvConfig(
                use_health_twin=True,
                use_safety_shield=True,
                use_kalman_belief=True,
                allow_v2g=True,
                seed=200 + seed,
            ),
            da_cfg=DayAheadEnvelopeConfig(
                cvar_alpha=0.90,
                use_coupled_envelope=True,
                use_cvar=True,
                use_health_twin=True,
                allow_v2g=True,
                seed=seed,
            ),
        )
        train_cfg = GNNMAPPOTrainConfig(n_updates=n_updates, episodes_per_update=6, seed=seed)
        agent = train_distributed_gnn_mappo(train_env, ANNUAL_TRAIN_DAYS, cfg=train_cfg, name=tag)
        agent.save(str(ckpt_path))
        agents.append(agent)
    return agents
