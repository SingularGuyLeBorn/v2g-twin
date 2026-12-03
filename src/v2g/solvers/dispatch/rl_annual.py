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
) -> AnnualCVaRSACAgent:
    """在训练集 train_days 上训练集中式 CVaR-SAC（存储 a_exec、Critic 预热、验证门控早停）。"""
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

    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr * 2.0)
    taus = ((torch.arange(n_quantiles, device=dev, dtype=torch.float32) + 0.5) / float(n_quantiles))
    k_tail = max(1, int(round(float(k_tail_frac) * n_quantiles)))
    act_replay_key = "act_exec" if use_exec_action_replay else "act_raw"
    buf = UnifiedReplayBuffer(obs_dim, act_dim, capacity=80_000)
    anchor_pol = ParametricCausalPolicy(env.zeas, output_mode="rl_norm")
    rew_scale = 1e-4

    tr_arr = np.asarray(list(train_days), dtype=int)
    # 阶段 1：因果信念锚定轨迹采集 + 充分 Actor BC 预热 + Quantile Critic 预训练
    if use_warm_start:
        for d in rng.choice(tr_arr, size=min(16, len(tr_arr)), replace=False):
            obs = env.reset_annual(start_day_idx=int(d), init_soh=float(rng.uniform(0.92, 0.985)), seed=int(seed) + int(d))
            done = False
            while not done:
                agent.norm.update(obs.global_vec)
                a_anc = anchor_pol.compute_norm_action(obs)
                nx, rew, done, _, info = env.step_rl_action(a_anc)
                agent.norm.update(nx.global_vec)
                a_exec_norm = _norm_a_from_exec(info["a_exec"], obs, env.zeas).reshape(-1)
                buf.push(obs.global_vec, a_anc.reshape(-1), a_exec_norm, rew * rew_scale, nx.global_vec, done, a_anc.reshape(-1))
                obs = nx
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

            ba_ex = torch.as_tensor(b[act_replay_key], device=dev)
            br = torch.as_tensor(b["rew"], device=dev)
            bns = torch.as_tensor(agent.norm.normalize(b["next_obs"]), device=dev)
            bd = torch.as_tensor(b["done"], device=dev)
            with torch.no_grad():
                na, nlp = agent.actor.sample(bns, deterministic=True)
                tq = br + gamma * (1.0 - bd) * (torch.minimum(tc1(bns, na), tc2(bns, na)) - 0.01 * nlp)
            lc = compute_quantile_huber_loss(c1(bs, ba_ex), tq, taus) + compute_quantile_huber_loss(c2(bs, ba_ex), tq, taus)
            opt_c.zero_grad(); lc.backward(); opt_c.step()
            with torch.no_grad():
                for p, tp in zip(c1.parameters(), tc1.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)
                for p, tp in zip(c2.parameters(), tc2.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)

    best_val_cost = _eval_annual_val_cost(env, agent, val_days, seed) if val_days else float("inf")
    best_actor_sd = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
    best_norm_sd = agent.norm.state_dict()

    # 阶段 2：离策略 CVaR-SAC 强化学习（Critic 训练使用实际执行动作 act_exec + 软锚定防发散）
    for ep in range(int(n_episodes)):
        d_ep = int(tr_arr[int(rng.integers(0, len(tr_arr)))])
        obs = env.reset_annual(start_day_idx=d_ep, init_soh=float(rng.uniform(0.91, 0.985)), seed=int(seed) * 100 + ep)
        ep_cost, done = 0.0, False
        while not done:
            agent.norm.update(obs.global_vec)
            a_anc = anchor_pol.compute_norm_action(obs).reshape(-1)
            with torch.no_grad():
                agent.actor.eval()
                ot = torch.as_tensor(agent.norm.normalize(obs.global_vec), device=dev).unsqueeze(0)
                a_t, _ = agent.actor.sample(ot, deterministic=False)
                a_raw = a_t.squeeze(0).cpu().numpy()
            nx, rew, done, _, info = env.step_rl_action(a_raw.reshape(env.n_zones, 4))
            ep_cost += float(info["total_cost"])
            a_exec_norm = _norm_a_from_exec(info["a_exec"], obs, env.zeas).reshape(-1)
            buf.push(obs.global_vec, a_raw, a_exec_norm, rew * rew_scale, nx.global_vec, done, a_anc)
            obs = nx

            if buf.size >= batch_size:
                agent.actor.train()
                b = buf.sample(batch_size, rng)
                bs = torch.as_tensor(agent.norm.normalize(b["obs"]), device=dev)
                ba_exec = torch.as_tensor(b[act_replay_key], device=dev)
                br = torch.as_tensor(b["rew"], device=dev)
                bns = torch.as_tensor(agent.norm.normalize(b["next_obs"]), device=dev)
                bd = torch.as_tensor(b["done"], device=dev)
                with torch.no_grad():
                    na, nlp = agent.actor.sample(bns, deterministic=False)
                    tq = br + gamma * (1.0 - bd) * (torch.minimum(tc1(bns, na), tc2(bns, na)) - 0.01 * nlp)
                lc = compute_quantile_huber_loss(c1(bs, ba_exec), tq, taus) + compute_quantile_huber_loss(c2(bs, ba_exec), tq, taus)
                opt_c.zero_grad(); lc.backward(); nn.utils.clip_grad_norm_(list(c1.parameters()) + list(c2.parameters()), 5.0); opt_c.step()

                pa, plp = agent.actor.sample(bs, deterministic=False)
                pq = torch.minimum(c1(bs, pa), c2(bs, pa))
                q_risk = (1.0 - risk_weight) * pq.mean(dim=-1, keepdim=True) + risk_weight * torch.sort(pq, dim=-1).values[:, :k_tail].mean(dim=-1, keepdim=True)
                w_bc = max(0.08, 0.30 * (1.0 - float(ep) / max(1.0, float(n_episodes))))
                la = (0.01 * plp - q_risk).mean()
                if use_warm_start and use_anchor_loss:
                    la = la + w_bc * F.mse_loss(pa, torch.as_tensor(b["anchor"], device=dev))
                opt_a.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.5); opt_a.step()

                with torch.no_grad():
                    for p, tp in zip(c1.parameters(), tc1.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)
                    for p, tp in zip(c2.parameters(), tc2.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)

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
