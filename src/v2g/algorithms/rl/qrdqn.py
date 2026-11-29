"""QR-DQN：离散功率-备用组合模板上的分位数 Q 学习。"""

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

_DISCRETE_U = np.array([
    [b, r, r]
    for b in np.linspace(-1.0, 1.0, 9)
    for r in (-0.6, 0.0, 0.6)
], dtype=np.float32)


class QRDQNNet(nn.Module):
    """分位数 Q 网络：每个离散动作输出 N 个回报分位数。"""
    def __init__(self, obs_dim: int = OBS_DIM, n_act: int = len(_DISCRETE_U),
                 n_quant: int = 16, hidden: int = 128):
        """MLP + 分位数输出头。"""
        super().__init__()
        self.n_act = n_act
        self.n_quant = n_quant
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_act * n_quant),
        )

    def forward(self, obs):
        """返回 (B, n_actions, N) 分位数张量。"""
        return self.net(obs).view(-1, self.n_act, self.n_quant)


def train_qrdqn(env: V2GEnv, episodes: int = 500, seed: int = 0,
                device: str = "cuda", lr: float = 3e-4, batch: int = 256,
                gamma: float = 0.99, update_every: int = 2,
                reward_scale: float = 0.05) -> Tuple[ActorPolicyWrapper, List[float]]:
    """QR-DQN 训练循环：离散功率-备用模板网格上的分位数回归。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    qnet = QRDQNNet().to(dev)
    tnet = QRDQNNet().to(dev)
    tnet.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=lr)
    taus = torch.linspace(0.5 / 16, 1.0 - 0.5 / 16, 16, device=dev)
    norm = RunningObsNorm(OBS_DIM)

    cap = 150000
    s_buf = np.zeros((cap, OBS_DIM), dtype=np.float32)
    a_buf = np.zeros(cap, dtype=np.int64)
    r_buf = np.zeros(cap, dtype=np.float32)
    ns_buf = np.zeros((cap, OBS_DIM), dtype=np.float32)
    d_buf = np.zeros(cap, dtype=np.float32)
    pos, size = 0, 0
    rng = np.random.RandomState(seed)
    rewards_hist = []
    step_count = 0

    for ep in range(episodes):
        raw_obs = env.reset(seed=seed + (ep % 10))
        eps = max(0.05, 0.5 * (1.0 - ep / max(1, episodes * 0.7)))
        done = False
        ep_true_rew = 0.0
        while not done:
            norm.update(raw_obs)
            n_obs = norm.normalize(raw_obs)
            if rng.rand() < eps:
                a_idx = int(rng.randint(0, len(_DISCRETE_U)))
            else:
                ot = torch.as_tensor(n_obs, dtype=torch.float32, device=dev).unsqueeze(0)
                with torch.no_grad():
                    a_idx = int(qnet(ot).mean(dim=-1).argmax(dim=-1).item())
            nxt, r, done, info = env.step(_to_action_continuous(_DISCRETE_U[a_idx], raw_obs))
            s_buf[pos] = n_obs; a_buf[pos] = a_idx; r_buf[pos] = r
            ns_buf[pos] = norm.normalize(nxt); d_buf[pos] = float(done)
            pos = (pos + 1) % cap
            size = min(size + 1, cap)
            raw_obs = nxt
            ep_true_rew += info.get("true_reward", r)
            step_count += 1

            if size >= 400 and step_count % update_every == 0:
                idx = rng.randint(0, size, size=batch)
                bs = torch.as_tensor(s_buf[idx], device=dev)
                ba = torch.as_tensor(a_buf[idx], device=dev)
                br = torch.as_tensor(r_buf[idx], device=dev) * reward_scale
                bns = torch.as_tensor(ns_buf[idx], device=dev)
                bd = torch.as_tensor(d_buf[idx], device=dev)
                with torch.no_grad():
                    next_q = tnet(bns)
                    best_a = next_q.mean(dim=-1).argmax(dim=-1)
                    nq_best = next_q[torch.arange(batch, device=dev), best_a]
                    tgt = br.unsqueeze(1) + gamma * (1.0 - bd).unsqueeze(1) * nq_best
                pred = qnet(bs)[torch.arange(batch, device=dev), ba]
                diff = tgt.unsqueeze(1) - pred.unsqueeze(2)
                abs_d = diff.abs()
                huber = torch.where(abs_d <= 1.0, 0.5 * diff.pow(2), abs_d - 0.5)
                wt = (taus.view(1, -1, 1) - (diff.detach() < 0).float()).abs()
                loss = (wt * huber).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for tp, p in zip(tnet.parameters(), qnet.parameters()):
                        tp.mul_(0.995).add_(0.005 * p)
        rewards_hist.append(ep_true_rew)

    def _act(raw_obs):
        """贪心选分位数均值最大的模板并映射为连续动作。"""
        ot = torch.as_tensor(norm.normalize(raw_obs), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            a_idx = int(qnet(ot).mean(dim=-1).argmax(dim=-1).item())
        return _to_action_continuous(_DISCRETE_U[a_idx], raw_obs)

    return ActorPolicyWrapper("qrdqn", _act), rewards_hist


