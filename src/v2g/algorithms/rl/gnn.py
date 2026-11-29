"""GNN-MAPPO：拓扑感知图编码多智能体策略。"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...problem.env import OBS_DIM, ObsIndex, V2GEnv
from ...core.model import Action
from ..mpc import MPCPolicy
from ..policy import action_bounds
from ..sac import ReplayBuffer, SACAgent

from .common import ActorPolicyWrapper, RunningObsNorm, _to_action_continuous

class StationGNNEncoder(nn.Module):
    """IEEE 33 节点配电网双层图消息传递编码器，支持拓扑开关重构感知。"""

    def __init__(self, node_feat_dim: int = 4, hidden: int = 32):
        """两层图卷积：邻接矩阵聚合各节点观测嵌入。"""
        super().__init__()
        self.lin_in = nn.Linear(node_feat_dim, hidden)
        self.lin_mp1 = nn.Linear(hidden, hidden)
        self.lin_mp2 = nn.Linear(hidden, hidden)

    def forward(self, node_feats: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # node_feats: (B, N_bus, F), adj_norm: (B, N_bus, N_bus) or (N_bus, N_bus)
        """返回每个节点的拓扑感知嵌入。"""
        h = F.silu(self.lin_in(node_feats))
        if adj_norm.dim() == 2:
            a_h1 = torch.matmul(adj_norm.unsqueeze(0), h)
            h = h + F.silu(self.lin_mp1(a_h1))
            a_h2 = torch.matmul(adj_norm.unsqueeze(0), h)
            h = h + F.silu(self.lin_mp2(a_h2))
        else:
            h = h + F.silu(self.lin_mp1(torch.bmm(adj_norm, h)))
            h = h + F.silu(self.lin_mp2(torch.bmm(adj_norm, h)))
        return h


def train_gnn_mappo(
    env: V2GEnv,
    zone_buses=(6, 18, 30),
    episodes: int = 120,
    seed: int = 0,
    lr: float = 3e-4,
    device: str = "cuda",
):
    """图神经网络拓扑感知多站点协同强化学习（GNN-MAPPO）。

    以 33 节点邻接矩阵与节点基础负荷特征实时编码馈线拓扑（含正常放射网与联络开关重构网），
    为多个分布式充电站提取拓扑嵌入并协同联合集中 Critic 更新策略。
    """
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    n_agents = len(zone_buses)
    zone_idx = [int(b) - 1 for b in zone_buses]

    grid_norm = env.grid
    grid_reconf = env.grid.reconfigure_tie(open_edge=(11, 12), close_edge=(22, 12))
    adj_list = [
        torch.as_tensor(grid_norm.adjacency_matrix(), dtype=torch.float32, device=dev),
        torch.as_tensor(grid_reconf.adjacency_matrix(), dtype=torch.float32, device=dev),
    ]
    n_bus = grid_norm.n_bus
    base_node = np.zeros((n_bus, 4), dtype=np.float32)
    base_node[:, 0] = grid_norm.bus_p_kw / 250.0
    base_node[:, 1] = grid_norm.bus_q_kvar / 250.0
    for zi in zone_idx:
        base_node[zi, 2] = 1.0

    gnn = StationGNNEncoder(node_feat_dim=4, hidden=32).to(dev)
    actors = nn.ModuleList([
        nn.Sequential(nn.Linear(OBS_DIM + 32 + n_agents, 64), nn.Tanh(), nn.Linear(64, 2))
        for _ in range(n_agents)
    ]).to(dev)
    critic = nn.Sequential(nn.Linear(OBS_DIM + 32, 128), nn.Tanh(), nn.Linear(128, 1)).to(dev)
    opt = torch.optim.Adam(list(gnn.parameters()) + list(actors.parameters()) + list(critic.parameters()), lr=lr)
    norm = RunningObsNorm(OBS_DIM)
    rewards_hist = []

    def _node_tensor(raw_obs, adj_t):
        """把观测与车队统计组织成图节点特征张量。"""
        nf = base_node.copy()
        nf[:, 0] *= max(0.3, float(raw_obs[ObsIndex.AGG_HI]))
        nf[zone_idx, 3] = float(raw_obs[ObsIndex.GAP_TOTAL])
        nft = torch.as_tensor(nf, dtype=torch.float32, device=dev).unsqueeze(0)
        return gnn(nft, adj_t)  # (1, N_bus, 32)

    for ep in range(episodes):
        adj_cur = adj_list[ep % 2]
        raw_obs = env.reset(seed=seed + (ep % 6))
        done = False
        ep_lps, ep_r, ep_v = [], [], []
        ep_true = 0.0
        while not done:
            norm.update(raw_obs)
            no = norm.normalize(raw_obs)
            ot = torch.as_tensor(no, dtype=torch.float32, device=dev).unsqueeze(0)
            g_emb = _node_tensor(raw_obs, adj_cur)
            g_pool = g_emb[:, zone_idx, :].mean(dim=1)  # (1, 32)
            us, lps = [], []
            for ai, bi in enumerate(zone_idx):
                one_hot = np.zeros(n_agents, dtype=np.float32); one_hot[ai] = 1.0
                oh_t = torch.as_tensor(one_hot[None, :], dtype=torch.float32, device=dev)
                inp = torch.cat([ot, g_emb[:, bi, :], oh_t], dim=-1)
                mu = torch.tanh(actors[ai](inp))
                dist = torch.distributions.Normal(mu, 0.22)
                act_z = torch.clamp(dist.sample(), -1.0, 1.0)
                us.append(act_z.squeeze(0).detach().cpu().numpy())
                lps.append(dist.log_prob(act_z).sum(-1))
            mean_u = np.mean(us, axis=0)
            u3 = np.array([mean_u[0], mean_u[1], mean_u[1]], dtype=np.float32)
            nxt, r, done, info = env.step(_to_action_continuous(u3, raw_obs))
            ep_lps.append(torch.stack(lps).sum())
            ep_r.append(float(r) * 0.02)
            ep_v.append(critic(torch.cat([ot, g_pool], dim=-1)).squeeze())
            ep_true += info.get("true_reward", r)
            raw_obs = nxt
        rewards_hist.append(ep_true)
        rets = []
        g_ret = 0.0
        for rr in reversed(ep_r):
            g_ret = rr + 0.99 * g_ret
            rets.insert(0, g_ret)
        rets_t = torch.as_tensor(rets, dtype=torch.float32, device=dev)
        vals_t = torch.stack(ep_v)
        adv_t = (rets_t - vals_t.detach())
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
        loss = -(torch.stack(ep_lps) * adv_t).mean() + 0.5 * F.mse_loss(vals_t, rets_t)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(list(gnn.parameters()) + list(actors.parameters()) + list(critic.parameters()), 1.0)
        opt.step()

    def _act_gnn(raw_obs, use_reconf: bool = False) -> Action:
        """GNN 嵌入 + 各智能体 actor 的联合确定性动作。"""
        adj_t = adj_list[1 if use_reconf else 0]
        no = norm.normalize(raw_obs)
        ot = torch.as_tensor(no, dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            g_emb = _node_tensor(raw_obs, adj_t)
            us = []
            for ai, bi in enumerate(zone_idx):
                one_hot = np.zeros(n_agents, dtype=np.float32); one_hot[ai] = 1.0
                oh_t = torch.as_tensor(one_hot[None, :], dtype=torch.float32, device=dev)
                inp = torch.cat([ot, g_emb[:, bi, :], oh_t], dim=-1)
                us.append(torch.tanh(actors[ai](inp)).squeeze(0).cpu().numpy())
        mean_u = np.mean(us, axis=0)
        return _to_action_continuous(np.array([mean_u[0], mean_u[1], mean_u[1]], dtype=np.float32), raw_obs)

    wrap = ActorPolicyWrapper("gnn_mappo", _act_gnn)
    wrap.act_with_topology = _act_gnn
    return wrap, rewards_hist


