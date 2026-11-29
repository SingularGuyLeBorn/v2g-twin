"""PPO：近端策略优化（Clipped Surrogate + GAE + 观测归一化）。"""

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

class PPOActorCritic(nn.Module):
    """PPO 共享主干 + 独立 actor/critic 头。"""
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3, hidden: int = 128):
        """建共享 MLP 与两个输出头。"""
        super().__init__()
        self.pi_net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        self.v_net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def get_dist(self, obs):
        """返回当前观测下的动作高斯分布（采样/算 log-prob 用）。"""
        h = self.pi_net(obs)
        mean = torch.tanh(self.mu(h))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5))
        return torch.distributions.Normal(mean, std)

    def value(self, obs):
        """状态价值 V(s)。"""
        return self.v_net(obs).squeeze(-1)


def train_ppo(env: V2GEnv, episodes: int = 500, seed: int = 0,
              device: str = "cuda", lr: float = 3e-4, gamma: float = 0.99,
              lam_gae: float = 0.95, clip_eps: float = 0.2,
              reward_scale: float = 0.02) -> Tuple[ActorPolicyWrapper, List[float]]:
    """PPO 训练主循环：采样 → GAE → clipped surrogate 多轮更新。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    net = PPOActorCritic().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    norm = RunningObsNorm(OBS_DIM)
    rewards_hist = []
    batch_eps = 4

    buf_s, buf_a, buf_lp, buf_ret, buf_adv = [], [], [], [], []
    for ep in range(episodes):
        raw_obs = env.reset(seed=seed + (ep % 10))
        done = False
        ep_s, ep_a, ep_lp, ep_r, ep_v = [], [], [], [], []
        ep_true_rew = 0.0
        while not done:
            norm.update(raw_obs)
            n_obs = norm.normalize(raw_obs)
            ot = torch.as_tensor(n_obs, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                dist = net.get_dist(ot)
                a = dist.sample()
                lp = dist.log_prob(a).sum(dim=-1)
                v = net.value(ot)
            u = np.clip(a.cpu().numpy().ravel(), -1.0, 1.0)
            nxt, r, done, info = env.step(_to_action_continuous(u, raw_obs))
            ep_s.append(n_obs)
            ep_a.append(a.cpu().numpy().ravel())
            ep_lp.append(float(lp.item()))
            ep_r.append(r * reward_scale)
            ep_v.append(float(v.item()))
            ep_true_rew += info.get("true_reward", r)
            raw_obs = nxt
        rewards_hist.append(ep_true_rew)

        adv = np.zeros(len(ep_r), dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(ep_r))):
            v_next = 0.0 if t == len(ep_r) - 1 else ep_v[t + 1]
            delta = ep_r[t] + gamma * v_next - ep_v[t]
            last_gae = delta + gamma * lam_gae * last_gae
            adv[t] = last_gae
        ret = adv + np.asarray(ep_v, dtype=np.float32)

        buf_s.extend(ep_s); buf_a.extend(ep_a); buf_lp.extend(ep_lp)
        buf_ret.extend(ret.tolist()); buf_adv.extend(adv.tolist())

        if (ep + 1) % batch_eps == 0 or ep == episodes - 1:
            s_t = torch.tensor(np.asarray(buf_s), dtype=torch.float32, device=dev)
            a_t = torch.tensor(np.asarray(buf_a), dtype=torch.float32, device=dev)
            old_lp_t = torch.tensor(np.asarray(buf_lp), dtype=torch.float32, device=dev)
            ret_t = torch.tensor(np.asarray(buf_ret), dtype=torch.float32, device=dev)
            adv_t = torch.tensor(np.asarray(buf_adv), dtype=torch.float32, device=dev)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            for _ in range(4):
                dist = net.get_dist(s_t)
                lp = dist.log_prob(a_t).sum(dim=-1)
                ratio = torch.exp(lp - old_lp_t)
                s1 = ratio * adv_t
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(net.value(s_t), ret_t)
                loss = pi_loss + 0.5 * v_loss - 0.005 * dist.entropy().mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            buf_s.clear(); buf_a.clear(); buf_lp.clear(); buf_ret.clear(); buf_adv.clear()

    def _act(raw_obs):
        """采样动作并记录 log-prob（rollout 用）。"""
        ot = torch.as_tensor(norm.normalize(raw_obs), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            u = torch.tanh(net.mu(net.pi_net(ot))).cpu().numpy().ravel()
        return _to_action_continuous(u, raw_obs)

    return ActorPolicyWrapper("ppo", _act), rewards_hist


