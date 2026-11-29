"""TD3 / DDPG：双延迟与深度确定性策略梯度。"""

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

class DetActor(nn.Module):
    """确定性 actor：tanh 输出 [-1,1]³。"""
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3, hidden: int = 128):
        """三层 MLP。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh(),
        )

    def forward(self, obs):
        """前向得确定性动作。"""
        return self.net(obs)


class DetCritic(nn.Module):
    """Q(s,a) 网络（TD3 用双份取最小抑制过估计）。"""
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3, hidden: int = 128):
        """拼接 (s,a) 的 MLP。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs, act):
        """返回标量 Q 值。"""
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


def _train_det_ac(env: V2GEnv, is_td3: bool, episodes: int = 500, seed: int = 0,
                  device: str = "cuda", lr: float = 3e-4, batch: int = 256,
                  gamma: float = 0.99, tau: float = 0.005, update_every: int = 2,
                  reward_scale: float = 0.05) -> Tuple[ActorPolicyWrapper, List[float]]:
    """TD3/DDPG 共用训练循环（is_td3 切换双 critic/延迟更新/目标平滑）。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    actor = DetActor().to(dev)
    t_actor = DetActor().to(dev)
    t_actor.load_state_dict(actor.state_dict())
    c1 = DetCritic().to(dev)
    t_c1 = DetCritic().to(dev)
    t_c1.load_state_dict(c1.state_dict())
    c2 = DetCritic().to(dev) if is_td3 else None
    t_c2 = DetCritic().to(dev) if is_td3 else None
    if is_td3:
        assert c2 is not None and t_c2 is not None
        t_c2.load_state_dict(c2.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c1 = torch.optim.Adam(c1.parameters(), lr=lr)
    opt_c2 = torch.optim.Adam(c2.parameters(), lr=lr) if c2 is not None else None
    buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
    norm = RunningObsNorm(OBS_DIM)
    rng = np.random.RandomState(seed)
    rewards_hist = []
    step_count = 0

    for ep in range(episodes):
        raw_obs = env.reset(seed=seed + (ep % 10))
        done = False
        ep_true_rew = 0.0
        while not done:
            norm.update(raw_obs)
            n_obs = norm.normalize(raw_obs)
            if len(buf) < 400:
                u = rng.uniform(-1.0, 1.0, size=3)
            else:
                with torch.no_grad():
                    ot = torch.as_tensor(n_obs, dtype=torch.float32, device=dev).unsqueeze(0)
                    u = actor(ot).cpu().numpy().ravel() + rng.normal(0.0, 0.12, size=3)
                u = np.clip(u, -1.0, 1.0)
            nxt, r, done, info = env.step(_to_action_continuous(u, raw_obs))
            n_nxt = norm.normalize(nxt)
            buf.add(n_obs, u, r, n_nxt, done, info["aging_cost"])
            raw_obs = nxt
            ep_true_rew += info.get("true_reward", r)
            step_count += 1

            if len(buf) >= 400 and step_count % update_every == 0:
                b_s, b_a, b_r, b_ns, b_d, _ = [x.to(dev) for x in buf.sample(batch)]
                r_s = b_r * reward_scale
                with torch.no_grad():
                    na = t_actor(b_ns)
                    if is_td3:
                        noise = torch.clamp(torch.randn_like(na) * 0.15, -0.3, 0.3)
                        na = torch.clamp(na + noise, -1.0, 1.0)
                        assert t_c2 is not None
                        tq = torch.min(t_c1(b_ns, na), t_c2(b_ns, na))
                    else:
                        tq = t_c1(b_ns, na)
                    y = r_s + gamma * (1.0 - b_d) * tq

                l1 = F.mse_loss(c1(b_s, b_a), y)
                opt_c1.zero_grad(); l1.backward(); opt_c1.step()
                if c2 is not None and opt_c2 is not None:
                    l2 = F.mse_loss(c2(b_s, b_a), y)
                    opt_c2.zero_grad(); l2.backward(); opt_c2.step()

                if (not is_td3) or ((step_count // update_every) % 2 == 0):
                    pi_loss = -c1(b_s, actor(b_s)).mean()
                    opt_a.zero_grad(); pi_loss.backward(); opt_a.step()
                    with torch.no_grad():
                        for tp, p in zip(t_actor.parameters(), actor.parameters()):
                            tp.mul_(1.0 - tau).add_(tau * p)
                        for tp, p in zip(t_c1.parameters(), c1.parameters()):
                            tp.mul_(1.0 - tau).add_(tau * p)
                        if t_c2 is not None and c2 is not None:
                            for tp, p in zip(t_c2.parameters(), c2.parameters()):
                                tp.mul_(1.0 - tau).add_(tau * p)
        rewards_hist.append(ep_true_rew)

    name = "td3" if is_td3 else "ddpg"

    def _act(raw_obs):
        """带探索噪声的动作（训练 rollout 用）。"""
        ot = torch.as_tensor(norm.normalize(raw_obs), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            u = actor(ot).cpu().numpy().ravel()
        return _to_action_continuous(u, raw_obs)

    return ActorPolicyWrapper(name, _act), rewards_hist


def train_td3(env: V2GEnv, episodes: int = 500, seed: int = 0, device: str = "cuda"):
    """TD3 入口：双 critic + 延迟 actor 更新 + 目标策略平滑。"""
    return _train_det_ac(env, is_td3=True, episodes=episodes, seed=seed, device=device)


def train_ddpg(env: V2GEnv, episodes: int = 500, seed: int = 0, device: str = "cuda"):
    """DDPG 入口：单 critic 的确定性策略梯度。"""
    return _train_det_ac(env, is_td3=False, episodes=episodes, seed=seed, device=device)


