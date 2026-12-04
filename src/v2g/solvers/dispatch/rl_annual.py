"""全年 10-ZEA 栈深度安全强化学习族：CVaR-SAC、GNN-MAPPO（CTDE）、Centralized-TD3、Centralized-PPO。

契约规范：
- 在线推理消费 Observation，动作经 env.step_rl_action 与两级安全护盾执行；
- 离策略缓冲区同时记录原始动作与执行动作 (a_raw, a_exec)；
- PPO/GNN-MAPPO 使用精确雅可比 tanh_squashed_log_prob_at；
- 验证日期/种子与训练集相互独立，评估阶段冻结 RunningObsNormalizer 统计量。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...problem.dispatch.edge_workload import ZEAConfig
from ...problem.dispatch.information_contracts import Observation
from ...problem.dispatch.instance import AnnualCoupledDispatchEnv
from .common_rl import (
    RunningObsNormalizer,
    UnifiedReplayBuffer,
    compute_quantile_huber_loss,
    select_compute_device,
    tanh_squashed_gaussian_sample_and_logp,
    tanh_squashed_log_prob_at,
)
from .param_policy import ParametricCausalPolicy


class GaussianActorNet(nn.Module):
    """集中式 tanh-Squashed 高斯策略网络。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.head_mu = nn.Linear(hidden_dim, act_dim)
        self.head_logstd = nn.Linear(hidden_dim, act_dim)
        nn.init.constant_(self.head_logstd.bias, -1.6)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        return self.head_mu(h), torch.clamp(self.head_logstd(h), -4.5, 1.5)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self(obs)
        a, _u, logp = tanh_squashed_gaussian_sample_and_logp(mu, log_std, deterministic=deterministic)
        return a, logp


class QuantileCriticNet(nn.Module):
    """K=16 分位数分布式 Critic 网络，用于评估尾部 CVaR 风险。"""

    def __init__(self, obs_dim: int, act_dim: int, n_quantiles: int = 16, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_quantiles),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


class ShieldSurrogateNet(nn.Module):
    """可微安全护盾代理网络：g(s, a_raw) ≈ a_exec，为 Actor 提供穿透 Stage-2 LP 护盾的近似梯度。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor, act_raw: torch.Tensor) -> torch.Tensor:
        a_clamped = act_raw.clamp(-0.998, 0.998)
        pre = 0.5 * torch.log((1.0 + a_clamped) / (1.0 - a_clamped))
        delta = self.net(torch.cat([obs, act_raw], dim=-1))
        return torch.tanh(pre + delta)


class GNNQuantileActorNet(nn.Module):
    """两跳拓扑消息传递 tanh-Squashed 高斯图策略网络（原生支持跨区域规模扩展与分布偏移）。"""

    def __init__(self, node_dim: int = 18, act_dim: int = 4, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.msg1 = nn.Linear(hidden_dim, hidden_dim)
        self.self1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.msg2 = nn.Linear(hidden_dim, hidden_dim)
        self.self2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head_mu = nn.Linear(hidden_dim, act_dim)
        self.head_logstd = nn.Linear(hidden_dim, act_dim)
        nn.init.constant_(self.head_logstd.bias, -1.6)

    def forward(self, zone_obs: torch.Tensor, adj_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(zone_obs)
        h = F.silu(self.ln1(self.self1(h) + self.msg1(torch.matmul(adj_matrix, h))))
        h = F.silu(self.ln2(self.self2(h) + self.msg2(torch.matmul(adj_matrix, h))))
        return self.head_mu(h), torch.clamp(self.head_logstd(h), -4.5, 1.5)

    def sample(
        self, zone_obs: torch.Tensor, adj_matrix: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self(zone_obs, adj_matrix)
        b_sz = mu.shape[0]
        a_flat, _u, lp = tanh_squashed_gaussian_sample_and_logp(
            mu.reshape(b_sz, -1), log_std.reshape(b_sz, -1), deterministic=deterministic
        )
        return a_flat.reshape_as(mu), lp


class GNNQuantileCriticNet(nn.Module):
    """两跳图消息传递 + 置换不变池化的 K=16 分位数 Critic 网络。"""

    def __init__(
        self, node_dim: int = 18, act_dim: int = 4, n_quantiles: int = 16, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(node_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.msg1 = nn.Linear(hidden_dim, hidden_dim)
        self.self1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_quantiles),
        )

    def forward(self, zone_obs: torch.Tensor, zone_act: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        h = self.enc(torch.cat([zone_obs, zone_act], dim=-1))
        h = F.silu(self.ln1(self.self1(h) + self.msg1(torch.matmul(adj_matrix, h))))
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(pooled)


class GNNShieldSurrogateNet(nn.Module):
    """图拓扑感知的可微安全护盾代理网络。"""

    def __init__(self, node_dim: int = 18, act_dim: int = 4, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(node_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.msg1 = nn.Linear(hidden_dim, hidden_dim)
        self.self1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, act_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, zone_obs: torch.Tensor, zone_act_raw: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        a_clamped = zone_act_raw.clamp(-0.998, 0.998)
        pre = 0.5 * torch.log((1.0 + a_clamped) / (1.0 - a_clamped))
        h = self.enc(torch.cat([zone_obs, zone_act_raw], dim=-1))
        h = F.silu(self.ln1(self.self1(h) + self.msg1(torch.matmul(adj_matrix, h))))
        return torch.tanh(pre + self.out(h))


class GNNDecentralizedActor(nn.Module):
    """两跳拓扑消息传递去中心化图策略网络（原生支持零样本跨 Z ∈ {4..20} 扩展）。"""

    def __init__(self, node_dim: int = 18, act_dim: int = 4, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.msg1 = nn.Linear(hidden_dim, hidden_dim)
        self.self1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.msg2 = nn.Linear(hidden_dim, hidden_dim)
        self.self2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head_mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.6))

    def forward(self, zone_obs: torch.Tensor, adj_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(zone_obs)
        h = F.silu(self.ln1(self.self1(h) + self.msg1(torch.matmul(adj_matrix, h))))
        h = F.silu(self.ln2(self.self2(h) + self.msg2(torch.matmul(adj_matrix, h))))
        return self.head_mu(h), self.log_std.expand(zone_obs.shape[0], zone_obs.shape[1], -1)


class CTDEGraphCritic(nn.Module):
    """集中训练置换不变图池化 Critic，执行期丢弃。"""

    def __init__(self, node_dim: int = 18, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.val = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, zone_obs: torch.Tensor) -> torch.Tensor:
        e = self.enc(zone_obs)
        pooled = torch.cat([e.mean(dim=1), e.max(dim=1).values], dim=-1)
        return self.val(pooled)


class DetActorNet(nn.Module):
    """确定性连续控制 Actor（TD3）。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, act_dim), nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScalarQNet(nn.Module):
    """双 Critic 用标量 Q 网络（TD3）。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, a], dim=-1))


class AnnualCVaRSACAgent:
    """全年栈主方法：集中式 K=16 分位数 CVaR-SAC 控制器。"""

    name = "CVaR-SAC"
    style = "projected"

    def __init__(self, obs_dim: int, n_zones: int, device: torch.device, name: str = "CVaR-SAC") -> None:
        self.obs_dim = int(obs_dim)
        self.n_zones = int(n_zones)
        self.act_dim = 4 * self.n_zones
        self.device = device
        self.name = name
        self.actor = GaussianActorNet(self.obs_dim, self.act_dim).to(device)
        self.norm = RunningObsNormalizer(self.obs_dim)
        self.critics: Optional[Tuple[nn.Module, nn.Module]] = None
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    @torch.no_grad()
    def predict_quantiles(self, obs: Observation) -> Optional[np.ndarray]:
        """返回当前状态确定性动作下双 Critic 最小分位价值向量 (K,)。"""
        if self.critics is None:
            return None
        self.actor.eval()
        c1, c2 = self.critics
        c1.eval()
        c2.eval()
        o_t = torch.as_tensor(self.norm.normalize(obs.global_vec), device=self.device).unsqueeze(0)
        act_t, _ = self.actor.sample(o_t, deterministic=True)
        q_min = torch.minimum(c1(o_t, act_t), c2(o_t, act_t))
        return q_min.squeeze(0).cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def act(self, obs: Observation) -> np.ndarray:
        """只读 Observation.global_vec 输出 (Z, 4) [-1, 1] 归一化动作。"""
        self.actor.eval()
        o_t = torch.as_tensor(self.norm.normalize(obs.global_vec), device=self.device).unsqueeze(0)
        act_t, _ = self.actor.sample(o_t, deterministic=True)
        return act_t.squeeze(0).cpu().numpy().reshape(self.n_zones, 4).astype(np.float64)

    def save(self, path: str) -> None:
        payload: Dict[str, Any] = {
            "obs_dim": self.obs_dim, "n_zones": self.n_zones, "actor": self.actor.state_dict(),
            "norm": self.norm.state_dict(), "train_history": self.train_history, "train_time_s": self.train_time_s,
        }
        if self.critics is not None:
            payload["critics"] = [self.critics[0].state_dict(), self.critics[1].state_dict()]
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, prefer_cuda: bool = True, name: str = "CVaR-SAC") -> "AnnualCVaRSACAgent":
        dev = select_compute_device(prefer_cuda)
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        agent = cls(ckpt["obs_dim"], ckpt["n_zones"], dev, name=name)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.norm.load_state_dict(ckpt["norm"])
        if "critics" in ckpt and len(ckpt["critics"]) == 2:
            c1 = QuantileCriticNet(agent.obs_dim, agent.act_dim, ckpt["critics"][0]["net.6.bias"].shape[0]).to(dev)
            c2 = QuantileCriticNet(agent.obs_dim, agent.act_dim, ckpt["critics"][1]["net.6.bias"].shape[0]).to(dev)
            c1.load_state_dict(ckpt["critics"][0])
            c2.load_state_dict(ckpt["critics"][1])
            agent.critics = (c1.eval(), c2.eval())
        agent.train_history = ckpt.get("train_history", [])
        agent.train_time_s = float(ckpt.get("train_time_s", 0.0))
        return agent


class AnnualGNNMAPPOAgent:
    """全年栈分布式扩展：两跳拓扑消息传递 GNN-MAPPO（CTDE）。"""

    name = "GNN-MAPPO"
    style = "projected"

    def __init__(self, node_dim: int, adj_matrix: np.ndarray, device: torch.device, name: str = "GNN-MAPPO") -> None:
        self.node_dim = int(node_dim)
        self.device = device
        self.name = name
        self.actor = GNNDecentralizedActor(node_dim=self.node_dim, act_dim=4).to(device)
        self.norm = RunningObsNormalizer(self.node_dim)
        self.adj_t = torch.as_tensor(np.asarray(adj_matrix, dtype=np.float32), device=device)
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    def update_graph_adj(self, adj_matrix: np.ndarray) -> None:
        """零样本迁移至新区域规模 Z 时更新馈线邻接矩阵。"""
        self.adj_t = torch.as_tensor(np.asarray(adj_matrix, dtype=np.float32), device=self.device)

    @torch.no_grad()
    def act(self, obs: Observation) -> np.ndarray:
        """只读各区局部观测矩阵 (Z, 18) 输出去中心化归一化动作 (Z, 4)。"""
        self.actor.eval()
        o_t = torch.as_tensor(self.norm.normalize(obs.per_zone_mat), device=self.device).unsqueeze(0)
        mu, _ = self.actor(o_t, self.adj_t)
        return torch.tanh(mu).squeeze(0).cpu().numpy().astype(np.float64)

    def save(self, path: str) -> None:
        torch.save({
            "node_dim": self.node_dim, "adj": self.adj_t.detach().cpu().numpy(),
            "actor": self.actor.state_dict(), "norm": self.norm.state_dict(),
            "train_history": self.train_history, "train_time_s": self.train_time_s,
        }, path)

    @classmethod
    def load(cls, path: str, prefer_cuda: bool = True, name: str = "GNN-MAPPO") -> "AnnualGNNMAPPOAgent":
        dev = select_compute_device(prefer_cuda)
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        agent = cls(ckpt["node_dim"], ckpt["adj"], dev, name=name)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.norm.load_state_dict(ckpt["norm"])
        agent.train_history = ckpt.get("train_history", [])
        agent.train_time_s = float(ckpt.get("train_time_s", 0.0))
        return agent


class AnnualGNNCVaRSACAgent:
    """图强化学习与分布式风险控制融合控制器：GNN-CVaR-SAC（支持 DSAC-T / Cal-QL / 分布鲁棒与零样本扩区）。"""

    name = "GNN-CVaR-SAC"
    style = "projected"

    def __init__(
        self, node_dim: int, adj_matrix: np.ndarray, device: torch.device, name: str = "GNN-CVaR-SAC"
    ) -> None:
        self.node_dim = int(node_dim)
        self.device = device
        self.name = name
        self.actor = GNNQuantileActorNet(node_dim=self.node_dim, act_dim=4).to(device)
        self.norm = RunningObsNormalizer(self.node_dim)
        self.adj_t = torch.as_tensor(np.asarray(adj_matrix, dtype=np.float32), device=device)
        self.critics: Optional[Tuple[nn.Module, nn.Module]] = None
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    def update_graph_adj(self, adj_matrix: np.ndarray) -> None:
        """零样本迁移至新区域规模 Z 时更新馈线邻接矩阵。"""
        self.adj_t = torch.as_tensor(np.asarray(adj_matrix, dtype=np.float32), device=self.device)

    @torch.no_grad()
    def predict_quantiles(self, obs: Observation) -> Optional[np.ndarray]:
        """返回当前状态确定性图策略下双 Critic 分位价值向量 (K,)。"""
        if self.critics is None:
            return None
        self.actor.eval()
        c1, c2 = self.critics
        c1.eval()
        c2.eval()
        o_t = torch.as_tensor(self.norm.normalize(obs.per_zone_mat), device=self.device).unsqueeze(0)
        act_t, _ = self.actor.sample(o_t, self.adj_t, deterministic=True)
        q1 = c1(o_t, act_t, self.adj_t)
        q2 = c2(o_t, act_t, self.adj_t)
        q_sel = torch.where(q1.mean(dim=-1, keepdim=True) <= q2.mean(dim=-1, keepdim=True), q1, q2)
        return q_sel.squeeze(0).cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def act(self, obs: Observation) -> np.ndarray:
        """只读各区局部观测矩阵 (Z, 18) 输出归一化动作 (Z, 4)。"""
        self.actor.eval()
        o_t = torch.as_tensor(self.norm.normalize(obs.per_zone_mat), device=self.device).unsqueeze(0)
        act_t, _ = self.actor.sample(o_t, self.adj_t, deterministic=True)
        return act_t.squeeze(0).cpu().numpy().astype(np.float64)

    def save(self, path: str) -> None:
        payload: Dict[str, Any] = {
            "node_dim": self.node_dim,
            "adj": self.adj_t.detach().cpu().numpy(),
            "actor": self.actor.state_dict(),
            "norm": self.norm.state_dict(),
            "train_history": self.train_history,
            "train_time_s": self.train_time_s,
        }
        if self.critics is not None:
            payload["critics"] = [self.critics[0].state_dict(), self.critics[1].state_dict()]
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, prefer_cuda: bool = True, name: str = "GNN-CVaR-SAC") -> "AnnualGNNCVaRSACAgent":
        dev = select_compute_device(prefer_cuda)
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        agent = cls(ckpt["node_dim"], ckpt["adj"], dev, name=name)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.norm.load_state_dict(ckpt["norm"])
        if "critics" in ckpt and len(ckpt["critics"]) == 2:
            n_q = ckpt["critics"][0]["head.3.bias"].shape[0]
            c1 = GNNQuantileCriticNet(agent.node_dim, 4, n_q).to(dev)
            c2 = GNNQuantileCriticNet(agent.node_dim, 4, n_q).to(dev)
            c1.load_state_dict(ckpt["critics"][0])
            c2.load_state_dict(ckpt["critics"][1])
            agent.critics = (c1.eval(), c2.eval())
        agent.train_history = ckpt.get("train_history", [])
        agent.train_time_s = float(ckpt.get("train_time_s", 0.0))
        return agent


class AnnualCentralizedTD3Agent:
    """全年栈集中式 TD3 对照控制器。"""

    name = "Centralized-TD3"
    style = "projected"

    def __init__(self, obs_dim: int, n_zones: int, device: torch.device) -> None:
        self.obs_dim = int(obs_dim)
        self.n_zones = int(n_zones)
        self.act_dim = 4 * self.n_zones
        self.device = device
        self.actor = DetActorNet(self.obs_dim, self.act_dim).to(device)
        self.norm = RunningObsNormalizer(self.obs_dim)

    @torch.no_grad()
    def act(self, obs: Observation) -> np.ndarray:
        self.actor.eval()
        o_t = torch.as_tensor(self.norm.normalize(obs.global_vec), device=self.device).unsqueeze(0)
        return self.actor(o_t).squeeze(0).cpu().numpy().reshape(self.n_zones, 4).astype(np.float64)


class AnnualCentralizedPPOAgent:
    """全年栈集中式 PPO 对照控制器（采用无偏 tanh-Squashed 对数概率）。"""

    name = "Centralized-PPO"
    style = "projected"

    def __init__(self, obs_dim: int, n_zones: int, device: torch.device) -> None:
        self.obs_dim = int(obs_dim)
        self.n_zones = int(n_zones)
        self.act_dim = 4 * self.n_zones
        self.device = device
        self.actor = GaussianActorNet(self.obs_dim, self.act_dim).to(device)
        self.norm = RunningObsNormalizer(self.obs_dim)

    @torch.no_grad()
    def act(self, obs: Observation) -> np.ndarray:
        self.actor.eval()
        o_t = torch.as_tensor(self.norm.normalize(obs.global_vec), device=self.device).unsqueeze(0)
        act_t, _ = self.actor.sample(o_t, deterministic=True)
        return act_t.squeeze(0).cpu().numpy().reshape(self.n_zones, 4).astype(np.float64)


def _norm_a_from_exec(a_exec: np.ndarray, obs: Observation, zeas: List[ZEAConfig]) -> np.ndarray:
    """将护盾执行后的物理设定点逆映射回 [-1, 1]^(Z, 4)，写入经验回放池。"""
    da = obs.day_ahead_slot
    vfc_cap = np.array([z.max_vfc_support_unit for z in zeas], dtype=np.float64)
    ev_kw, sv_u, mig_u, vfc_u = a_exec[:, 0], a_exec[:, 1], a_exec[:, 2], a_exec[:, 3]
    d_ev = ev_kw - da["p_ref_ch"]
    a0 = np.where(d_ev >= 0.0, d_ev / np.maximum(da["r_up_ch"], 1e-3), d_ev / np.maximum(da["r_down_ch"], 1e-3))
    d_sv = sv_u - da["s_ref"]
    a1 = np.where(d_sv >= 0.0, d_sv / np.maximum(da["r_up_sv"], 1e-3), d_sv / np.maximum(da["r_down_sv"], 1e-3))
    a2 = 2.0 * (mig_u / np.maximum(da["b_mig_bar"], 1e-3)) - 1.0
    a3 = 2.0 * (vfc_u / np.maximum(vfc_cap, 1e-3)) - 1.0
    return np.clip(np.column_stack([a0, a1, a2, a3]), -1.0, 1.0).astype(np.float32)


def _eval_annual_val_cost(env: AnnualCoupledDispatchEnv, agent: Any, val_days: Sequence[int], seed: int) -> float:
    """在独立验证日连续评估当前确定性策略（保留跨日队列积压以匹配长程运行）。"""
    tot = 0.0
    last_bdl = 0.0
    env.reset_annual(start_day_idx=int(val_days[0]), init_soh=0.97, seed=int(seed) + int(val_days[0]))
    for vd in val_days:
        o = env.reset_day(int(vd))
        done = False
        while not done:
            o, _, done, _, info = env.step_rl_action(agent.act(o))
            tot += float(info["total_cost"])
            last_bdl = float(info["bdl_backlog"])
    n_d = float(max(1, len(val_days)))
    return (tot + last_bdl * env.spec.ledger.c_bdl_backlog_cny * 24.0) / n_d


def _compute_mc_returns(rewards: Sequence[float], gamma: float) -> List[float]:
    """反向计算一条轨迹的蒙特卡洛折扣回报，供 Cal-QL 下界校准使用。"""
    rets: List[float] = []
    g = 0.0
    for r in reversed(rewards):
        g = float(r) + float(gamma) * g
        rets.append(g)
    rets.reverse()
    return rets


def _select_drmdp_env(
    base_env: AnnualCoupledDispatchEnv,
    dr_envs: Optional[Sequence[AnnualCoupledDispatchEnv]],
    dr_costs: np.ndarray,
    ep: int,
    rng: np.random.Generator,
    eta: float,
) -> Tuple[int, AnnualCoupledDispatchEnv]:
    """DRMDP 最坏情况倾斜采样：首轮遍历全部环境后，按指数倾斜权重偏向高成本难例环境。"""
    if not dr_envs:
        return -1, base_env
    m_cnt = len(dr_envs)
    if ep < m_cnt:
        return ep, dr_envs[ep]
    centered = np.clip((dr_costs - dr_costs.mean()) / 10000.0, -2.0, 2.0)
    logits = float(eta) * centered
    logits = logits - np.max(logits)
    probs = np.exp(logits)
    probs = probs / np.sum(probs)
    idx = int(rng.choice(m_cnt, p=probs))
    return idx, dr_envs[idx]


def _dsac_calql_target_and_loss(
    q1_pred: torch.Tensor,
    q2_pred: torch.Tensor,
    tq1_next: torch.Tensor,
    tq2_next: torch.Tensor,
    br: torch.Tensor,
    bd: torch.Tensor,
    nlp: torch.Tensor,
    taus: torch.Tensor,
    gamma: float,
    mc_ret: torch.Tensor,
    has_mc: torch.Tensor,
    ret_std_ema: float,
    use_dsac_t: bool,
    use_cal_ql: bool,
    cal_ql_weight: float,
) -> Tuple[torch.Tensor, float]:
    """统一实现 DSAC-T（期望选择 + 方差梯度自适应）与 Cal-QL（离线转在线 Q 值下界校准）。"""
    if use_dsac_t:
        q1_mean_n = tq1_next.mean(dim=-1, keepdim=True)
        q2_mean_n = tq2_next.mean(dim=-1, keepdim=True)
        tq_next = torch.where(q1_mean_n <= q2_mean_n, tq1_next, tq2_next)
    else:
        tq_next = torch.minimum(tq1_next, tq2_next)

    tq = br + float(gamma) * (1.0 - bd) * (tq_next - 0.01 * nlp)
    if use_cal_ql:
        tq = torch.where(has_mc > 0.5, torch.maximum(tq, mc_ret), tq)

    lc = compute_quantile_huber_loss(q1_pred, tq, taus) + compute_quantile_huber_loss(q2_pred, tq, taus)

    if use_dsac_t:
        with torch.no_grad():
            q_std = 0.5 * (
                torch.std(q1_pred, dim=-1, unbiased=False).mean()
                + torch.std(q2_pred, dim=-1, unbiased=False).mean()
            )
            ret_std_ema = 0.99 * float(ret_std_ema) + 0.01 * float(q_std.item())
        lc = lc / float(np.clip(ret_std_ema, 0.25, 4.0))

    if use_cal_ql and cal_ql_weight > 0.0:
        q1_m = q1_pred.mean(dim=-1, keepdim=True)
        q2_m = q2_pred.mean(dim=-1, keepdim=True)
        cal_pen = has_mc * (F.relu(mc_ret - q1_m).pow(2) + F.relu(mc_ret - q2_m).pow(2))
        lc = lc + float(cal_ql_weight) * cal_pen.mean()

    return lc, ret_std_ema


def train_annual_cvar_sac(
    env: AnnualCoupledDispatchEnv,
    train_days: Sequence[int],
    n_episodes: int = 80,
    batch_size: int = 128,
    n_quantiles: int = 16,
    risk_weight: float = 0.30,
    k_tail_frac: float = 0.25,
    gamma: float = 0.96,
    lr: float = 1.5e-4,
    use_warm_start: bool = True,
    use_anchor_loss: bool = True,
    use_exec_action_replay: bool = True,
    val_days: Optional[Sequence[int]] = None,
    seed: int = 0,
    prefer_cuda: bool = True,
    use_dsac_t: bool = False,
    use_cal_ql: bool = False,
    cal_ql_weight: float = 0.5,
    use_shield_surrogate: bool = False,
    shield_penalty_weight: float = 0.25,
    dr_envs: Optional[Sequence[AnnualCoupledDispatchEnv]] = None,
    drmdp_eta: float = 1.0,
    obs_smooth_std: float = 0.0,
) -> AnnualCVaRSACAgent:
    """在训练集 train_days 上训练集中式 CVaR-SAC（支持 DSAC-T、Cal-QL、可微护盾代理与 DRMDP 分布鲁棒）。"""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(prefer_cuda)

    obs0 = env.reset_annual(start_day_idx=int(train_days[0]), init_soh=0.97, seed=int(seed))
    obs_dim, act_dim = obs0.global_vec.shape[0], 4 * env.n_zones
    agent = AnnualCVaRSACAgent(obs_dim, env.n_zones, dev)
    c1 = QuantileCriticNet(obs_dim, act_dim, n_quantiles).to(dev)
    c2 = QuantileCriticNet(obs_dim, act_dim, n_quantiles).to(dev)
    tc1 = QuantileCriticNet(obs_dim, act_dim, n_quantiles).to(dev)
    tc2 = QuantileCriticNet(obs_dim, act_dim, n_quantiles).to(dev)
    tc1.load_state_dict(c1.state_dict())
    tc2.load_state_dict(c2.state_dict())

    shield_net = ShieldSurrogateNet(obs_dim, act_dim).to(dev) if use_shield_surrogate else None
    opt_shield = torch.optim.Adam(shield_net.parameters(), lr=3e-4) if shield_net is not None else None

    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr * 2.0)
    taus = ((torch.arange(n_quantiles, device=dev, dtype=torch.float32) + 0.5) / float(n_quantiles))
    k_tail = max(1, int(round(float(k_tail_frac) * n_quantiles)))
    act_replay_key = "act_exec" if use_exec_action_replay else "act_raw"
    buf = UnifiedReplayBuffer(obs_dim, act_dim, capacity=80_000)
    anchor_pol = ParametricCausalPolicy(env.zeas, output_mode="rl_norm")
    rew_scale = 1e-4
    ret_std_ema = 1.0
    dr_costs = np.zeros(len(dr_envs), dtype=np.float64) if dr_envs else np.zeros(0, dtype=np.float64)

    tr_arr = np.asarray(list(train_days), dtype=int)
    # 阶段 1：因果信念锚定轨迹采集 + 充分 Actor BC 预热 + Quantile Critic 预训练（含 Cal-QL 蒙特卡洛回报）
    if use_warm_start:
        for d in rng.choice(tr_arr, size=min(16, len(tr_arr)), replace=False):
            obs = env.reset_annual(start_day_idx=int(d), init_soh=float(rng.uniform(0.92, 0.985)), seed=int(seed) + int(d))
            traj_obs: List[np.ndarray] = []
            traj_anc: List[np.ndarray] = []
            traj_exec: List[np.ndarray] = []
            traj_rew: List[float] = []
            traj_nx: List[np.ndarray] = []
            traj_done: List[bool] = []
            done = False
            while not done:
                agent.norm.update(obs.global_vec)
                a_anc = anchor_pol.compute_norm_action(obs)
                nx, rew, done, _, info = env.step_rl_action(a_anc)
                agent.norm.update(nx.global_vec)
                a_exec_norm = _norm_a_from_exec(info["a_exec"], obs, env.zeas).reshape(-1)
                traj_obs.append(obs.global_vec.copy())
                traj_anc.append(a_anc.reshape(-1).copy())
                traj_exec.append(a_exec_norm.copy())
                traj_rew.append(float(rew) * rew_scale)
                traj_nx.append(nx.global_vec.copy())
                traj_done.append(bool(done))
                obs = nx
            mc_rets = _compute_mc_returns(traj_rew, gamma)
            for t_i in range(len(traj_rew)):
                buf.push(
                    traj_obs[t_i], traj_anc[t_i], traj_exec[t_i], traj_rew[t_i],
                    traj_nx[t_i], traj_done[t_i], traj_anc[t_i], mc_ret=mc_rets[t_i],
                )
        opt_warm = torch.optim.Adam(agent.actor.parameters(), lr=6e-4)
        for _ in range(400):
            if buf.size < 32:
                break
            b = buf.sample(min(batch_size, buf.size), rng)
            bs = torch.as_tensor(agent.norm.normalize(b["obs"]), device=dev)
            ba_t = torch.as_tensor(b["anchor"], device=dev)
            mu, _ = agent.actor(bs)
            loss_bc = F.mse_loss(torch.tanh(mu), ba_t)
            opt_warm.zero_grad(); loss_bc.backward(); opt_warm.step()

            ba_raw = torch.as_tensor(b["act_raw"], device=dev)
            ba_ex = torch.as_tensor(b[act_replay_key], device=dev)
            br = torch.as_tensor(b["rew"], device=dev)
            bns = torch.as_tensor(agent.norm.normalize(b["next_obs"]), device=dev)
            bd = torch.as_tensor(b["done"], device=dev)
            bmc = torch.as_tensor(b["mc_ret"], device=dev)
            bhas = torch.as_tensor(b["has_mc"], device=dev)
            with torch.no_grad():
                na, nlp = agent.actor.sample(bns, deterministic=True)
                tq1_n, tq2_n = tc1(bns, na), tc2(bns, na)
            lc, ret_std_ema = _dsac_calql_target_and_loss(
                c1(bs, ba_ex), c2(bs, ba_ex), tq1_n, tq2_n, br, bd, nlp, taus,
                gamma, bmc, bhas, ret_std_ema, use_dsac_t, use_cal_ql, cal_ql_weight,
            )
            opt_c.zero_grad(); lc.backward(); opt_c.step()
            if shield_net is not None and opt_shield is not None:
                l_sh = F.mse_loss(shield_net(bs, ba_raw), ba_ex)
                opt_shield.zero_grad(); l_sh.backward(); opt_shield.step()
            with torch.no_grad():
                for p, tp in zip(c1.parameters(), tc1.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)
                for p, tp in zip(c2.parameters(), tc2.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)

    best_val_cost = _eval_annual_val_cost(env, agent, val_days, seed) if val_days else float("inf")
    best_actor_sd = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
    best_norm_sd = agent.norm.state_dict()

    # 阶段 2：离策略 CVaR-SAC 强化学习（支持 DSAC-T、Cal-QL、可微护盾代理、DRMDP 采样与观测平滑）
    for ep in range(int(n_episodes)):
        env_idx, ep_env = _select_drmdp_env(env, dr_envs, dr_costs, ep, rng, drmdp_eta)
        d_ep = int(tr_arr[int(rng.integers(0, len(tr_arr)))])
        obs = ep_env.reset_annual(start_day_idx=d_ep, init_soh=float(rng.uniform(0.91, 0.985)), seed=int(seed) * 100 + ep)
        ep_cost, done = 0.0, False
        while not done:
            agent.norm.update(obs.global_vec)
            a_anc = anchor_pol.compute_norm_action(obs).reshape(-1)
            with torch.no_grad():
                agent.actor.eval()
                ot = torch.as_tensor(agent.norm.normalize(obs.global_vec), device=dev).unsqueeze(0)
                a_t, _ = agent.actor.sample(ot, deterministic=False)
                a_raw = a_t.squeeze(0).cpu().numpy()
            nx, rew, done, _, info = ep_env.step_rl_action(a_raw.reshape(ep_env.n_zones, 4))
            ep_cost += float(info["total_cost"])
            a_exec_norm = _norm_a_from_exec(info["a_exec"], obs, ep_env.zeas).reshape(-1)
            buf.push(obs.global_vec, a_raw, a_exec_norm, rew * rew_scale, nx.global_vec, done, a_anc)
            obs = nx

            if buf.size >= batch_size:
                agent.actor.train()
                b = buf.sample(batch_size, rng)
                bs = torch.as_tensor(agent.norm.normalize(b["obs"]), device=dev)
                bns = torch.as_tensor(agent.norm.normalize(b["next_obs"]), device=dev)
                if obs_smooth_std > 0.0:
                    bs = bs + torch.randn_like(bs) * float(obs_smooth_std)
                    bns = bns + torch.randn_like(bns) * float(obs_smooth_std)
                ba_raw = torch.as_tensor(b["act_raw"], device=dev)
                ba_exec = torch.as_tensor(b[act_replay_key], device=dev)
                br = torch.as_tensor(b["rew"], device=dev)
                bd = torch.as_tensor(b["done"], device=dev)
                bmc = torch.as_tensor(b["mc_ret"], device=dev)
                bhas = torch.as_tensor(b["has_mc"], device=dev)
                with torch.no_grad():
                    na, nlp = agent.actor.sample(bns, deterministic=False)
                    tq1_n, tq2_n = tc1(bns, na), tc2(bns, na)
                lc, ret_std_ema = _dsac_calql_target_and_loss(
                    c1(bs, ba_exec), c2(bs, ba_exec), tq1_n, tq2_n, br, bd, nlp, taus,
                    gamma, bmc, bhas, ret_std_ema, use_dsac_t, use_cal_ql, cal_ql_weight,
                )
                opt_c.zero_grad(); lc.backward(); nn.utils.clip_grad_norm_(list(c1.parameters()) + list(c2.parameters()), 5.0); opt_c.step()

                if shield_net is not None and opt_shield is not None:
                    l_sh = F.mse_loss(shield_net(bs, ba_raw), ba_exec)
                    opt_shield.zero_grad(); l_sh.backward(); nn.utils.clip_grad_norm_(shield_net.parameters(), 2.0); opt_shield.step()

                pa, plp = agent.actor.sample(bs, deterministic=False)
                if shield_net is not None:
                    for p in shield_net.parameters():
                        p.requires_grad_(False)
                    pa_eval = shield_net(bs, pa)
                    for p in shield_net.parameters():
                        p.requires_grad_(True)
                else:
                    pa_eval = pa

                q1_p, q2_p = c1(bs, pa_eval), c2(bs, pa_eval)
                if use_dsac_t:
                    pq = torch.where(q1_p.mean(dim=-1, keepdim=True) <= q2_p.mean(dim=-1, keepdim=True), q1_p, q2_p)
                else:
                    pq = torch.minimum(q1_p, q2_p)
                q_risk = (1.0 - risk_weight) * pq.mean(dim=-1, keepdim=True) + risk_weight * torch.sort(pq, dim=-1).values[:, :k_tail].mean(dim=-1, keepdim=True)
                w_bc = max(0.08, 0.30 * (1.0 - float(ep) / max(1.0, float(n_episodes))))
                la = (0.01 * plp - q_risk).mean()
                if use_warm_start and use_anchor_loss:
                    la = la + w_bc * F.mse_loss(pa, torch.as_tensor(b["anchor"], device=dev))
                if shield_net is not None and shield_penalty_weight > 0.0:
                    la = la + float(shield_penalty_weight) * F.mse_loss(pa, pa_eval)
                opt_a.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.5); opt_a.step()

                with torch.no_grad():
                    for p, tp in zip(c1.parameters(), tc1.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)
                    for p, tp in zip(c2.parameters(), tc2.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)

        if env_idx >= 0:
            dr_costs[env_idx] = ep_cost if dr_costs[env_idx] <= 0.0 else 0.7 * dr_costs[env_idx] + 0.3 * ep_cost
        agent.train_history.append({"episode": ep + 1, "daily_cost": ep_cost})
        if val_days and ((ep + 1) % 4 == 0 or ep == n_episodes - 1):
            vc = _eval_annual_val_cost(env, agent, val_days, seed)
            if vc < best_val_cost:
                best_val_cost = vc
                best_actor_sd = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                best_norm_sd = agent.norm.state_dict()

    if val_days:
        agent.actor.load_state_dict({k: v.to(dev) for k, v in best_actor_sd.items()})
        agent.norm.load_state_dict(best_norm_sd)
    agent.critics = (c1.eval(), c2.eval())
    agent.actor.eval()
    agent.train_time_s = time.perf_counter() - t0
    return agent


def train_annual_gnn_mappo(
    env: AnnualCoupledDispatchEnv,
    train_days: Sequence[int],
    n_updates: int = 24,
    episodes_per_update: int = 4,
    ppo_epochs: int = 4,
    clip_eps: float = 0.15,
    gamma: float = 0.96,
    gae_lambda: float = 0.95,
    lr_actor: float = 2e-4,
    lr_critic: float = 5e-4,
    seed: int = 0,
    prefer_cuda: bool = True,
) -> AnnualGNNMAPPOAgent:
    """在 CTDE 框架下训练拓扑感知分布式 GNN-MAPPO（采用无偏 tanh-Squashed log_prob）。"""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(prefer_cuda)

    obs0 = env.reset_annual(start_day_idx=int(train_days[0]), init_soh=0.97, seed=int(seed))
    node_dim = obs0.per_zone_mat.shape[1]
    agent = AnnualGNNMAPPOAgent(node_dim, env.zea_graph_adj, dev)
    critic = CTDEGraphCritic(node_dim).to(dev)
    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=lr_actor)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    anchor_pol = ParametricCausalPolicy(env.zeas, output_mode="rl_norm")
    tr_arr = np.asarray(list(train_days), dtype=int)

    # 因果信念热启动
    d_obs, d_act, d_ret = [], [], []
    for d in rng.choice(tr_arr, size=min(12, len(tr_arr)), replace=False):
        obs = env.reset_annual(start_day_idx=int(d), init_soh=float(rng.uniform(0.92, 0.985)), seed=int(seed) + int(d))
        z_l, a_l, r_l = [], [], []
        done = False
        while not done:
            agent.norm.update(obs.per_zone_mat)
            anc = anchor_pol.compute_norm_action(obs)
            z_l.append(obs.per_zone_mat.copy())
            a_l.append(anc.copy())
            obs, r, done, _, _ = env.step_rl_action(anc)
            agent.norm.update(obs.per_zone_mat)
            r_l.append(float(r) * 1e-3)
        ret = 0.0
        rets = []
        for rv in reversed(r_l):
            ret = rv + gamma * ret
            rets.append(ret)
        d_obs.extend(z_l); d_act.extend(a_l); d_ret.extend(reversed(rets))

    d_obs_t = torch.as_tensor(agent.norm.normalize(np.array(d_obs)), device=dev)
    d_act_t = torch.as_tensor(np.array(d_act, dtype=np.float32), device=dev)
    d_ret_t = torch.as_tensor(np.array(d_ret, dtype=np.float32), device=dev).unsqueeze(-1)
    for _ in range(100):
        idx = rng.integers(0, len(d_obs), size=min(64, len(d_obs)))
        mu, _ = agent.actor(d_obs_t[idx], agent.adj_t)
        loss_bc = F.mse_loss(torch.tanh(mu), d_act_t[idx])
        opt_a.zero_grad(); loss_bc.backward(); opt_a.step()
        loss_v = F.mse_loss(critic(d_obs_t[idx]), d_ret_t[idx])
        opt_c.zero_grad(); loss_v.backward(); opt_c.step()

    # 在策略 PPO 迭代
    for upd in range(int(n_updates)):
        b_z, b_a, b_old_lp, b_adv, b_ret, upd_costs = [], [], [], [], [], []
        for ep_i in range(int(episodes_per_update)):
            d = int(tr_arr[int(rng.integers(0, len(tr_arr)))])
            obs = env.reset_annual(start_day_idx=d, init_soh=float(rng.uniform(0.91, 0.985)), seed=int(seed) * 200 + upd * 10 + ep_i)
            ez, ea, elp, er, ev, ed = [], [], [], [], [], []
            done, ep_c = False, 0.0
            while not done:
                agent.norm.update(obs.per_zone_mat)
                with torch.no_grad():
                    ot = torch.as_tensor(agent.norm.normalize(obs.per_zone_mat), device=dev).unsqueeze(0)
                    mu, log_s = agent.actor(ot, agent.adj_t)
                    a_t, _u, lp_t = tanh_squashed_gaussian_sample_and_logp(mu, log_s, deterministic=False)
                    lp_sum = float(lp_t.sum().item())
                    val = float(critic(ot).item())
                    a_np = a_t.squeeze(0).cpu().numpy()
                nx, rew, done, _, info = env.step_rl_action(a_np)
                ep_c += float(info["total_cost"])
                ez.append(obs.per_zone_mat.copy()); ea.append(a_np.copy()); elp.append(lp_sum)
                er.append(float(rew) * 1e-3); ev.append(val); ed.append(float(done))
                obs = nx
            upd_costs.append(ep_c)
            advs = np.zeros(len(er), dtype=np.float32)
            gae, next_v = 0.0, 0.0
            for t in reversed(range(len(er))):
                delta = er[t] + gamma * next_v * (1.0 - ed[t]) - ev[t]
                gae = delta + gamma * gae_lambda * (1.0 - ed[t]) * gae
                advs[t] = gae
                next_v = ev[t]
            rets = advs + np.array(ev, dtype=np.float32)
            b_z.extend(ez); b_a.extend(ea); b_old_lp.extend(elp); b_adv.extend(advs); b_ret.extend(rets)

        tz = torch.as_tensor(agent.norm.normalize(np.array(b_z)), device=dev)
        ta = torch.as_tensor(np.array(b_a, dtype=np.float32), device=dev)
        tlp_old = torch.as_tensor(np.array(b_old_lp, dtype=np.float32), device=dev).unsqueeze(-1)
        tadv = torch.as_tensor(np.array(b_adv, dtype=np.float32), device=dev).unsqueeze(-1)
        tadv = (tadv - tadv.mean()) / (tadv.std() + 1e-6)
        tret = torch.as_tensor(np.array(b_ret, dtype=np.float32), device=dev).unsqueeze(-1)

        for _ in range(int(ppo_epochs)):
            mu, log_s = agent.actor(tz, agent.adj_t)
            lp_new = tanh_squashed_log_prob_at(mu.reshape(len(b_z), -1), log_s.reshape(len(b_z), -1), ta.reshape(len(b_z), -1))
            ratio = torch.exp(torch.clamp(lp_new - tlp_old, -10.0, 10.0))
            surr1 = ratio * tadv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * tadv
            loss_a = -torch.min(surr1, surr2).mean()
            opt_a.zero_grad(); loss_a.backward(); nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.5); opt_a.step()

            loss_c = F.mse_loss(critic(tz), tret)
            opt_c.zero_grad(); loss_c.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 2.0); opt_c.step()

        agent.train_history.append({"update": upd + 1, "mean_daily_cost": float(np.mean(upd_costs))})

    agent.actor.eval()
    agent.train_time_s = time.perf_counter() - t0
    return agent


def train_annual_td3(
    env: AnnualCoupledDispatchEnv,
    train_days: Sequence[int],
    n_episodes: int = 50,
    batch_size: int = 128,
    gamma: float = 0.96,
    val_days: Optional[Sequence[int]] = None,
    seed: int = 0,
    prefer_cuda: bool = True,
) -> AnnualCentralizedTD3Agent:
    """训练全年栈集中式 TD3（记录 act_exec + 锚定预热 + 验证门控）。"""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(prefer_cuda)
    obs0 = env.reset_annual(start_day_idx=int(train_days[0]), seed=int(seed))
    obs_dim, act_dim = obs0.global_vec.shape[0], 4 * env.n_zones
    agent = AnnualCentralizedTD3Agent(obs_dim, env.n_zones, dev)
    t_actor = DetActorNet(obs_dim, act_dim).to(dev)
    q1, q2 = ScalarQNet(obs_dim, act_dim).to(dev), ScalarQNet(obs_dim, act_dim).to(dev)
    tq1, tq2 = ScalarQNet(obs_dim, act_dim).to(dev), ScalarQNet(obs_dim, act_dim).to(dev)
    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=1.5e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    buf = UnifiedReplayBuffer(obs_dim, act_dim, capacity=60_000)
    anchor_pol = ParametricCausalPolicy(env.zeas, output_mode="rl_norm")
    tr_arr = np.asarray(list(train_days), dtype=int)
    rew_scale = 1e-3

    # 因果锚定预热（同步预热 Actor 与双 Critic）
    for d in rng.choice(tr_arr, size=min(16, len(tr_arr)), replace=False):
        obs = env.reset_annual(start_day_idx=int(d), seed=int(seed) + int(d))
        done = False
        while not done:
            agent.norm.update(obs.global_vec)
            anc = anchor_pol.compute_norm_action(obs).reshape(-1)
            nx, rew, done, _, info = env.step_rl_action(anc.reshape(env.n_zones, 4))
            agent.norm.update(nx.global_vec)
            buf.push(obs.global_vec, anc, _norm_a_from_exec(info["a_exec"], obs, env.zeas).reshape(-1), rew * rew_scale, nx.global_vec, done, anc)
            obs = nx
    opt_warm_td3 = torch.optim.Adam(agent.actor.parameters(), lr=6e-4)
    for _ in range(450):
        b = buf.sample(min(batch_size, buf.size), rng)
        bs = torch.as_tensor(agent.norm.normalize(b["obs"]), device=dev)
        loss_bc = F.mse_loss(agent.actor(bs), torch.as_tensor(b["anchor"], device=dev))
        opt_warm_td3.zero_grad(); loss_bc.backward(); opt_warm_td3.step()

        ba_ex = torch.as_tensor(b["act_exec"], device=dev)
        br = torch.as_tensor(b["rew"], device=dev)
        bns = torch.as_tensor(agent.norm.normalize(b["next_obs"]), device=dev)
        bd = torch.as_tensor(b["done"], device=dev)
        with torch.no_grad():
            y = br + gamma * (1.0 - bd) * torch.minimum(tq1(bns, agent.actor(bns)), tq2(bns, agent.actor(bns)))
        lq = F.mse_loss(q1(bs, ba_ex), y) + F.mse_loss(q2(bs, ba_ex), y)
        opt_q.zero_grad(); lq.backward(); nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0); opt_q.step()
        with torch.no_grad():
            for p, tp in zip(q1.parameters(), tq1.parameters()):
                tp.data.mul_(0.98).add_(0.02 * p.data)
            for p, tp in zip(q2.parameters(), tq2.parameters()):
                tp.data.mul_(0.98).add_(0.02 * p.data)
    t_actor.load_state_dict(agent.actor.state_dict())

    best_vc = _eval_annual_val_cost(env, agent, val_days, seed) if val_days else float("inf")
    best_a, best_n = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}, agent.norm.state_dict()
    step_cnt = 0

    for ep in range(int(n_episodes)):
        d_ep = int(tr_arr[int(rng.integers(0, len(tr_arr)))])
        obs = env.reset_annual(start_day_idx=d_ep, init_soh=float(rng.uniform(0.91, 0.985)), seed=int(seed) * 10 + ep)
        noise_std = max(0.02, 0.06 * (1.0 - float(ep) / max(1.0, float(n_episodes))))
        done = False
        while not done:
            agent.norm.update(obs.global_vec)
            anc = anchor_pol.compute_norm_action(obs).reshape(-1)
            with torch.no_grad():
                ot = torch.as_tensor(agent.norm.normalize(obs.global_vec), device=dev).unsqueeze(0)
                a_raw = np.clip(agent.actor(ot).squeeze(0).cpu().numpy() + rng.normal(0.0, noise_std, size=act_dim), -1.0, 1.0)
            nx, rew, done, _, info = env.step_rl_action(a_raw.reshape(env.n_zones, 4))
            a_exec = _norm_a_from_exec(info["a_exec"], obs, env.zeas).reshape(-1)
            buf.push(obs.global_vec, a_raw, a_exec, rew * rew_scale, nx.global_vec, done, anc)
            obs = nx
            step_cnt += 1
            if buf.size >= batch_size:
                b = buf.sample(batch_size, rng)
                bs = torch.as_tensor(agent.norm.normalize(b["obs"]), device=dev)
                ba = torch.as_tensor(b["act_exec"], device=dev)
                br = torch.as_tensor(b["rew"], device=dev)
                bns = torch.as_tensor(agent.norm.normalize(b["next_obs"]), device=dev)
                bd = torch.as_tensor(b["done"], device=dev)
                with torch.no_grad():
                    na = torch.clamp(t_actor(bns) + torch.clamp(0.04 * torch.randn_like(ba), -0.10, 0.10), -1.0, 1.0)
                    y = br + gamma * (1.0 - bd) * torch.minimum(tq1(bns, na), tq2(bns, na))
                lq = F.mse_loss(q1(bs, ba), y) + F.mse_loss(q2(bs, ba), y)
                opt_q.zero_grad(); lq.backward(); nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0); opt_q.step()
                if step_cnt % 2 == 0:
                    pa = agent.actor(bs)
                    la = -0.02 * q1(bs, pa).mean() + 0.50 * F.mse_loss(pa, torch.as_tensor(b["anchor"], device=dev))
                    opt_a.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0); opt_a.step()
                    with torch.no_grad():
                        for p, tp in zip(agent.actor.parameters(), t_actor.parameters()):
                            tp.data.mul_(0.995).add_(0.005 * p.data)
                        for p, tp in zip(q1.parameters(), tq1.parameters()):
                            tp.data.mul_(0.995).add_(0.005 * p.data)
                        for p, tp in zip(q2.parameters(), tq2.parameters()):
                            tp.data.mul_(0.995).add_(0.005 * p.data)
        if val_days and ((ep + 1) % 4 == 0 or ep == n_episodes - 1):
            vc = _eval_annual_val_cost(env, agent, val_days, seed)
            if vc < best_vc:
                best_vc = vc
                best_a = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                best_n = agent.norm.state_dict()
    if val_days:
        agent.actor.load_state_dict({k: v.to(dev) for k, v in best_a.items()})
        agent.norm.load_state_dict(best_n)
    agent.actor.eval()
    return agent


def train_annual_ppo(
    env: AnnualCoupledDispatchEnv,
    train_days: Sequence[int],
    n_updates: int = 20,
    episodes_per_update: int = 4,
    gamma: float = 0.96,
    val_days: Optional[Sequence[int]] = None,
    seed: int = 0,
    prefer_cuda: bool = True,
) -> AnnualCentralizedPPOAgent:
    """训练全年栈集中式 PPO（精确 tanh_squashed_log_prob_at + 锚定预热 + 验证门控）。"""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(prefer_cuda)
    obs0 = env.reset_annual(start_day_idx=int(train_days[0]), seed=int(seed))
    obs_dim, act_dim = obs0.global_vec.shape[0], 4 * env.n_zones
    agent = AnnualCentralizedPPOAgent(obs_dim, env.n_zones, dev)
    val_net = nn.Sequential(nn.Linear(obs_dim, 256), nn.SiLU(), nn.Linear(256, 1)).to(dev)
    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=1.5e-4)
    opt_v = torch.optim.Adam(val_net.parameters(), lr=4e-4)
    anchor_pol = ParametricCausalPolicy(env.zeas, output_mode="rl_norm")
    tr_arr = np.asarray(list(train_days), dtype=int)

    # 因果锚定预热
    wo, wa = [], []
    for d in rng.choice(tr_arr, size=min(8, len(tr_arr)), replace=False):
        obs = env.reset_annual(start_day_idx=int(d), seed=int(seed) + int(d))
        done = False
        while not done:
            agent.norm.update(obs.global_vec)
            anc = anchor_pol.compute_norm_action(obs).reshape(-1)
            wo.append(obs.global_vec.copy()); wa.append(anc.copy())
            obs, _, done, _, _ = env.step_rl_action(anc.reshape(env.n_zones, 4))
    w_o_t = torch.as_tensor(agent.norm.normalize(np.array(wo)), device=dev)
    w_a_t = torch.as_tensor(np.array(wa, dtype=np.float32), device=dev)
    for _ in range(80):
        mu, _ = agent.actor(w_o_t)
        loss_bc = F.mse_loss(torch.tanh(mu), w_a_t)
        opt_a.zero_grad(); loss_bc.backward(); opt_a.step()

    best_vc = _eval_annual_val_cost(env, agent, val_days, seed) if val_days else float("inf")
    best_a, best_n = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}, agent.norm.state_dict()

    for upd in range(int(n_updates)):
        bo, ba, blp, bret = [], [], [], []
        for ep in range(int(episodes_per_update)):
            obs = env.reset_annual(start_day_idx=int(tr_arr[(upd * episodes_per_update + ep) % len(tr_arr)]), seed=int(seed) + upd * 10 + ep)
            eo, ea, elp, er = [], [], [], []
            done = False
            while not done:
                agent.norm.update(obs.global_vec)
                with torch.no_grad():
                    ot = torch.as_tensor(agent.norm.normalize(obs.global_vec), device=dev).unsqueeze(0)
                    a_t, lp_t = agent.actor.sample(ot, deterministic=False)
                    a_np = a_t.squeeze(0).cpu().numpy()
                nx, r, done, _, _ = env.step_rl_action(a_np.reshape(env.n_zones, 4))
                eo.append(obs.global_vec.copy()); ea.append(a_np.copy()); elp.append(float(lp_t.item())); er.append(float(r) * 1e-4)
                obs = nx
            ret, g_rets = 0.0, []
            for r_v in reversed(er):
                ret = r_v + gamma * ret
                g_rets.append(ret)
            bo.extend(eo); ba.extend(ea); blp.extend(elp); bret.extend(reversed(g_rets))

        to = torch.as_tensor(agent.norm.normalize(np.array(bo)), device=dev)
        ta = torch.as_tensor(np.array(ba, dtype=np.float32), device=dev)
        tlp_old = torch.as_tensor(np.array(blp, dtype=np.float32), device=dev).unsqueeze(-1)
        tret = torch.as_tensor(np.array(bret, dtype=np.float32), device=dev).unsqueeze(-1)
        with torch.no_grad():
            adv = tret - val_net(to)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(4):
            mu, ls = agent.actor(to)
            lp_new = tanh_squashed_log_prob_at(mu, ls, ta)
            ratio = torch.exp(torch.clamp(lp_new - tlp_old, -10.0, 10.0))
            la = -torch.min(ratio * adv, torch.clamp(ratio, 0.85, 1.15) * adv).mean()
            opt_a.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.5); opt_a.step()
            lv = F.mse_loss(val_net(to), tret)
            opt_v.zero_grad(); lv.backward(); opt_v.step()

        if val_days and ((upd + 1) % 3 == 0 or upd == n_updates - 1):
            vc = _eval_annual_val_cost(env, agent, val_days, seed)
            if vc < best_vc:
                best_vc = vc
                best_a = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                best_n = agent.norm.state_dict()

    if val_days:
        agent.actor.load_state_dict({k: v.to(dev) for k, v in best_a.items()})
        agent.norm.load_state_dict(best_n)
    agent.actor.eval()
    return agent


def train_annual_gnn_cvar_sac(
    env: AnnualCoupledDispatchEnv,
    train_days: Sequence[int],
    n_episodes: int = 80,
    batch_size: int = 128,
    n_quantiles: int = 16,
    risk_weight: float = 0.30,
    k_tail_frac: float = 0.25,
    gamma: float = 0.96,
    lr: float = 1e-4,
    use_warm_start: bool = True,
    use_anchor_loss: bool = True,
    use_exec_action_replay: bool = True,
    val_days: Optional[Sequence[int]] = None,
    seed: int = 0,
    prefer_cuda: bool = True,
    use_dsac_t: bool = True,
    use_cal_ql: bool = True,
    cal_ql_weight: float = 0.5,
    use_shield_surrogate: bool = True,
    shield_penalty_weight: float = 0.25,
    dr_envs: Optional[Sequence[AnnualCoupledDispatchEnv]] = None,
    drmdp_eta: float = 1.0,
    obs_smooth_std: float = 0.02,
) -> AnnualGNNCVaRSACAgent:
    """训练融合图神经网络拓扑泛化与 DSAC-T / Cal-QL / DRMDP / 可微护盾代理的 GNN-CVaR-SAC 控制器。"""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(prefer_cuda)

    obs0 = env.reset_annual(start_day_idx=int(train_days[0]), init_soh=0.97, seed=int(seed))
    n_zones, node_dim = obs0.per_zone_mat.shape
    obs_dim_flat, act_dim = n_zones * node_dim, 4 * n_zones
    adj = env.zea_graph_adj

    agent = AnnualGNNCVaRSACAgent(node_dim, adj, dev)
    c1 = GNNQuantileCriticNet(node_dim, 4, n_quantiles).to(dev)
    c2 = GNNQuantileCriticNet(node_dim, 4, n_quantiles).to(dev)
    tc1 = GNNQuantileCriticNet(node_dim, 4, n_quantiles).to(dev)
    tc2 = GNNQuantileCriticNet(node_dim, 4, n_quantiles).to(dev)
    tc1.load_state_dict(c1.state_dict())
    tc2.load_state_dict(c2.state_dict())

    shield_net = GNNShieldSurrogateNet(node_dim, 4).to(dev) if use_shield_surrogate else None
    opt_shield = torch.optim.Adam(shield_net.parameters(), lr=3e-4) if shield_net is not None else None

    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr * 2.0)
    taus = ((torch.arange(n_quantiles, device=dev, dtype=torch.float32) + 0.5) / float(n_quantiles))
    k_tail = max(1, int(round(float(k_tail_frac) * n_quantiles)))
    act_replay_key = "act_exec" if use_exec_action_replay else "act_raw"
    buf = UnifiedReplayBuffer(obs_dim_flat, act_dim, capacity=80_000)
    anchor_pol = ParametricCausalPolicy(env.zeas, output_mode="rl_norm")
    rew_scale = 1e-4
    ret_std_ema = 1.0
    dr_costs = np.zeros(len(dr_envs), dtype=np.float64) if dr_envs else np.zeros(0, dtype=np.float64)
    tr_arr = np.asarray(list(train_days), dtype=int)

    def _norm_z(flat_obs: np.ndarray) -> torch.Tensor:
        arr = flat_obs.reshape(-1, n_zones, node_dim)
        return torch.as_tensor(agent.norm.normalize(arr), device=dev)

    if use_warm_start:
        for d in rng.choice(tr_arr, size=min(16, len(tr_arr)), replace=False):
            obs = env.reset_annual(start_day_idx=int(d), init_soh=float(rng.uniform(0.92, 0.985)), seed=int(seed) + int(d))
            traj_obs: List[np.ndarray] = []
            traj_anc: List[np.ndarray] = []
            traj_exec: List[np.ndarray] = []
            traj_rew: List[float] = []
            traj_nx: List[np.ndarray] = []
            traj_done: List[bool] = []
            done = False
            while not done:
                agent.norm.update(obs.per_zone_mat)
                a_anc = anchor_pol.compute_norm_action(obs)
                nx, rew, done, _, info = env.step_rl_action(a_anc)
                agent.norm.update(nx.per_zone_mat)
                a_exec_norm = _norm_a_from_exec(info["a_exec"], obs, env.zeas).reshape(-1)
                traj_obs.append(obs.per_zone_mat.reshape(-1).copy())
                traj_anc.append(a_anc.reshape(-1).copy())
                traj_exec.append(a_exec_norm.copy())
                traj_rew.append(float(rew) * rew_scale)
                traj_nx.append(nx.per_zone_mat.reshape(-1).copy())
                traj_done.append(bool(done))
                obs = nx
            mc_rets = _compute_mc_returns(traj_rew, gamma)
            for t_i in range(len(traj_rew)):
                buf.push(
                    traj_obs[t_i], traj_anc[t_i], traj_exec[t_i], traj_rew[t_i],
                    traj_nx[t_i], traj_done[t_i], traj_anc[t_i], mc_ret=mc_rets[t_i],
                )
        opt_warm = torch.optim.Adam(agent.actor.parameters(), lr=6e-4)
        for _ in range(400):
            if buf.size < 32:
                break
            b = buf.sample(min(batch_size, buf.size), rng)
            bs = _norm_z(b["obs"])
            ba_t = torch.as_tensor(b["anchor"], device=dev).reshape(-1, n_zones, 4)
            mu, _ = agent.actor(bs, agent.adj_t)
            loss_bc = F.mse_loss(torch.tanh(mu), ba_t)
            opt_warm.zero_grad(); loss_bc.backward(); opt_warm.step()

            ba_raw = torch.as_tensor(b["act_raw"], device=dev).reshape(-1, n_zones, 4)
            ba_ex = torch.as_tensor(b[act_replay_key], device=dev).reshape(-1, n_zones, 4)
            br = torch.as_tensor(b["rew"], device=dev)
            bns = _norm_z(b["next_obs"])
            bd = torch.as_tensor(b["done"], device=dev)
            bmc = torch.as_tensor(b["mc_ret"], device=dev)
            bhas = torch.as_tensor(b["has_mc"], device=dev)
            with torch.no_grad():
                na, nlp = agent.actor.sample(bns, agent.adj_t, deterministic=True)
                tq1_n, tq2_n = tc1(bns, na, agent.adj_t), tc2(bns, na, agent.adj_t)
            lc, ret_std_ema = _dsac_calql_target_and_loss(
                c1(bs, ba_ex, agent.adj_t), c2(bs, ba_ex, agent.adj_t),
                tq1_n, tq2_n, br, bd, nlp, taus, gamma, bmc, bhas,
                ret_std_ema, use_dsac_t, use_cal_ql, cal_ql_weight,
            )
            opt_c.zero_grad(); lc.backward(); opt_c.step()
            if shield_net is not None and opt_shield is not None:
                l_sh = F.mse_loss(shield_net(bs, ba_raw, agent.adj_t), ba_ex)
                opt_shield.zero_grad(); l_sh.backward(); opt_shield.step()
            with torch.no_grad():
                for p, tp in zip(c1.parameters(), tc1.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)
                for p, tp in zip(c2.parameters(), tc2.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)

    best_val_cost = _eval_annual_val_cost(env, agent, val_days, seed) if val_days else float("inf")
    best_actor_sd = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
    best_norm_sd = agent.norm.state_dict()

    for ep in range(int(n_episodes)):
        env_idx, ep_env = _select_drmdp_env(env, dr_envs, dr_costs, ep, rng, drmdp_eta)
        d_ep = int(tr_arr[int(rng.integers(0, len(tr_arr)))])
        obs = ep_env.reset_annual(start_day_idx=d_ep, init_soh=float(rng.uniform(0.91, 0.985)), seed=int(seed) * 100 + ep)
        ep_cost, done = 0.0, False
        while not done:
            if env_idx <= 0:
                agent.norm.update(obs.per_zone_mat)
            a_anc = anchor_pol.compute_norm_action(obs).reshape(-1)
            with torch.no_grad():
                agent.actor.eval()
                ot = torch.as_tensor(agent.norm.normalize(obs.per_zone_mat), device=dev).unsqueeze(0)
                a_t, _ = agent.actor.sample(ot, agent.adj_t, deterministic=False)
                a_raw = a_t.squeeze(0).cpu().numpy()
            nx, rew, done, _, info = ep_env.step_rl_action(a_raw)
            ep_cost += float(info["total_cost"])
            a_exec_norm = _norm_a_from_exec(info["a_exec"], obs, ep_env.zeas).reshape(-1)
            buf.push(obs.per_zone_mat.reshape(-1), a_raw.reshape(-1), a_exec_norm, rew * rew_scale, nx.per_zone_mat.reshape(-1), done, a_anc)
            obs = nx

            if buf.size >= batch_size:
                agent.actor.train()
                b = buf.sample(batch_size, rng)
                bs = _norm_z(b["obs"])
                bns = _norm_z(b["next_obs"])
                if obs_smooth_std > 0.0:
                    bs = bs + torch.randn_like(bs) * float(obs_smooth_std)
                    bns = bns + torch.randn_like(bns) * float(obs_smooth_std)
                ba_raw = torch.as_tensor(b["act_raw"], device=dev).reshape(-1, n_zones, 4)
                ba_exec = torch.as_tensor(b[act_replay_key], device=dev).reshape(-1, n_zones, 4)
                br = torch.as_tensor(b["rew"], device=dev)
                bd = torch.as_tensor(b["done"], device=dev)
                bmc = torch.as_tensor(b["mc_ret"], device=dev)
                bhas = torch.as_tensor(b["has_mc"], device=dev)
                with torch.no_grad():
                    na, nlp = agent.actor.sample(bns, agent.adj_t, deterministic=False)
                    tq1_n, tq2_n = tc1(bns, na, agent.adj_t), tc2(bns, na, agent.adj_t)
                lc, ret_std_ema = _dsac_calql_target_and_loss(
                    c1(bs, ba_exec, agent.adj_t), c2(bs, ba_exec, agent.adj_t),
                    tq1_n, tq2_n, br, bd, nlp, taus, gamma, bmc, bhas,
                    ret_std_ema, use_dsac_t, use_cal_ql, cal_ql_weight,
                )
                opt_c.zero_grad(); lc.backward(); nn.utils.clip_grad_norm_(list(c1.parameters()) + list(c2.parameters()), 5.0); opt_c.step()

                if shield_net is not None and opt_shield is not None:
                    l_sh = F.mse_loss(shield_net(bs, ba_raw, agent.adj_t), ba_exec)
                    opt_shield.zero_grad(); l_sh.backward(); nn.utils.clip_grad_norm_(shield_net.parameters(), 2.0); opt_shield.step()

                pa, plp = agent.actor.sample(bs, agent.adj_t, deterministic=False)
                if shield_net is not None:
                    for p in shield_net.parameters():
                        p.requires_grad_(False)
                    pa_eval = shield_net(bs, pa, agent.adj_t)
                    for p in shield_net.parameters():
                        p.requires_grad_(True)
                else:
                    pa_eval = pa

                q1_p, q2_p = c1(bs, pa_eval, agent.adj_t), c2(bs, pa_eval, agent.adj_t)
                if use_dsac_t:
                    pq = torch.where(q1_p.mean(dim=-1, keepdim=True) <= q2_p.mean(dim=-1, keepdim=True), q1_p, q2_p)
                else:
                    pq = torch.minimum(q1_p, q2_p)
                q_risk = (1.0 - risk_weight) * pq.mean(dim=-1, keepdim=True) + risk_weight * torch.sort(pq, dim=-1).values[:, :k_tail].mean(dim=-1, keepdim=True)
                w_bc = max(0.12, 0.35 * (1.0 - float(ep) / max(1.0, float(n_episodes))))
                alpha_ent = 0.01 / max(1.0, float(n_zones) / 2.0)
                la = (alpha_ent * plp - q_risk).mean()
                if use_warm_start and use_anchor_loss:
                    la = la + w_bc * F.mse_loss(pa, torch.as_tensor(b["anchor"], device=dev).reshape(-1, n_zones, 4))
                if shield_net is not None and shield_penalty_weight > 0.0:
                    la = la + float(shield_penalty_weight) * F.mse_loss(pa, pa_eval)
                opt_a.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.5); opt_a.step()

                with torch.no_grad():
                    for p, tp in zip(c1.parameters(), tc1.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)
                    for p, tp in zip(c2.parameters(), tc2.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)

        if env_idx >= 0:
            dr_costs[env_idx] = ep_cost if dr_costs[env_idx] <= 0.0 else 0.7 * dr_costs[env_idx] + 0.3 * ep_cost
        agent.train_history.append({"episode": ep + 1, "daily_cost": ep_cost})
        if val_days and ((ep + 1) % 4 == 0 or ep == n_episodes - 1):
            vc = _eval_annual_val_cost(env, agent, val_days, seed)
            if vc < best_val_cost:
                best_val_cost = vc
                best_actor_sd = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                best_norm_sd = agent.norm.state_dict()

    if val_days:
        agent.actor.load_state_dict({k: v.to(dev) for k, v in best_actor_sd.items()})
        agent.norm.load_state_dict(best_norm_sd)
    agent.critics = (c1.eval(), c2.eval())
    agent.actor.eval()
    agent.train_time_s = time.perf_counter() - t0
    return agent
