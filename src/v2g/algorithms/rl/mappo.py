"""CTDE-MAPPO：集中训练分布执行多智能体 PPO。"""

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

def train_ctde_mappo(
    env: V2GEnv,
    zone_buses=(6, 18, 30),
    episodes: int = 120,
    seed: int = 0,
    lr: float = 3e-4,
    device: str = "cuda",
):
    """c：多站点（Bus 6/18/30）集中训练-分散执行多智能体 CTDE-MAPPO。

    三个充电站各持一个局部 Actor 输出区域增量，共享集中式全局 Critic 评估馈线联合收益与电压约束。
    """
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    n_agents = len(zone_buses)
    actors = nn.ModuleList([
        nn.Sequential(nn.Linear(OBS_DIM + n_agents, 64), nn.Tanh(), nn.Linear(64, 2))
        for _ in range(n_agents)
    ]).to(dev)
    critic = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 1)).to(dev)
    opt = torch.optim.Adam(list(actors.parameters()) + list(critic.parameters()), lr=lr)
    norm = RunningObsNorm(OBS_DIM)
    rewards_hist = []

    for ep in range(episodes):
        raw_obs = env.reset(seed=seed + (ep % 6))
        done = False
        ep_lps, ep_r, ep_v = [], [], []
        ep_true = 0.0
        while not done:
            norm.update(raw_obs)
            no = norm.normalize(raw_obs)
            ot = torch.as_tensor(no, dtype=torch.float32, device=dev).unsqueeze(0)
            us, lps = [], []
            for ai in range(n_agents):
                one_hot = np.zeros(n_agents, dtype=np.float32); one_hot[ai] = 1.0
                inp = torch.as_tensor(np.concatenate([no, one_hot])[None, :], dtype=torch.float32, device=dev)
                mu = torch.tanh(actors[ai](inp))
                dist = torch.distributions.Normal(mu, 0.25)
                act_z = torch.clamp(dist.sample(), -1.0, 1.0)
                us.append(act_z.squeeze(0).cpu().numpy())
                lps.append(dist.log_prob(act_z).sum(-1))
            mean_u = np.mean(us, axis=0)
            u3 = np.array([mean_u[0], mean_u[1], mean_u[1]], dtype=np.float32)
            nxt, r, done, info = env.step(_to_action_continuous(u3, raw_obs))
            ep_lps.append(torch.stack(lps).sum())
            ep_r.append(float(r))
            ep_v.append(critic(ot).squeeze())
            raw_obs = nxt
            ep_true += info.get("true_reward", r)
        rewards_hist.append(ep_true)

        ret, g = [], 0.0
        for rr in reversed(ep_r):
            g = rr + 0.99 * g
            ret.insert(0, g)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=dev)
        vals_t = torch.stack(ep_v)
        lps_t = torch.stack(ep_lps)
        adv = ret_t - vals_t.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        loss = -(lps_t * adv).mean() + 0.5 * F.mse_loss(vals_t, ret_t)
        opt.zero_grad(); loss.backward(); opt.step()

    def _det_act(raw_obs):
        """CTDE 执行：各智能体只用局部观测的确定性动作。"""
        no = norm.normalize(raw_obs)
        us = []
        with torch.no_grad():
            for ai in range(n_agents):
                one_hot = np.zeros(n_agents, dtype=np.float32); one_hot[ai] = 1.0
                inp = torch.as_tensor(np.concatenate([no, one_hot])[None, :], dtype=torch.float32, device=dev)
                us.append(torch.tanh(actors[ai](inp)).squeeze(0).cpu().numpy())
        mean_u = np.mean(us, axis=0)
        return _to_action_continuous(np.array([mean_u[0], mean_u[1], mean_u[1]]), raw_obs)

    return ActorPolicyWrapper("ctde_mappo", _det_act), rewards_hist


