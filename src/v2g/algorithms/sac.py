"""分布分量 SAC：分位数 critic、CVaR 风险权重与老化约束拉格朗日。

只在训练端依赖 torch。执行端通过 ``SACPolicy.act`` 输出与规则/CEM
相同的 ``Action``；安全层仍在环境里统一投影。

记号：
- 策略输出 ``u in [-1, 1]^3``，依次映射为 base/up/dn 的区间比例；
- critic 输出 N 个分位数，分位数水平 ``tau_i = (i + 0.5) / N``；
- ``risk_weight`` 是 CVaR 项权重：0 为风险中性（均值），1 为纯 CVaR；
- 老化约束：``aging_cost <= budget``，对偶变量 ``lam`` 按违约量上升。
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..problem.env import OBS_DIM, ObsIndex
from ..core.model import Action
from .policy import action_bounds


class ReplayBuffer:
    """固定容量环形缓冲；奖励与老化成本分开存，便于对偶变量在线更新。"""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 200000,
                 seed: int = 0):
        """预分配环形数组；容量满后覆盖最旧样本。"""
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.cost = np.zeros(capacity, dtype=np.float32)
        self.capacity = int(capacity)
        self.pos = 0
        self.size = 0
        self.rng = np.random.RandomState(seed)

    def add(self, obs, act, reward, next_obs, done, cost):
        """存入一步转移；cost 为当步老化成本（供拉格朗日对偶更新）。"""
        i = self.pos
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = reward
        self.next_obs[i] = next_obs
        self.done[i] = float(done)
        self.cost[i] = cost
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int):
        """均匀随机采一批转移，返回 torch 张量。"""
        idx = self.rng.randint(0, self.size, size=batch)
        return (
            torch.as_tensor(self.obs[idx]),
            torch.as_tensor(self.act[idx]),
            torch.as_tensor(self.rew[idx]),
            torch.as_tensor(self.next_obs[idx]),
            torch.as_tensor(self.done[idx]),
            torch.as_tensor(self.cost[idx]),
        )

    def __len__(self):
        """当前样本数。"""
        return self.size


class QuantileCritic(nn.Module):
    """分位数 Q 网络：``(s, a) -> N 个回报分位数``，支撑 CVaR 风险决策。"""

    def __init__(self, obs_dim: int, act_dim: int, n_quantiles: int = 8,
                 hidden: int = 128):
        """两层 MLP，输出层宽度 = 分位数个数。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_quantiles),
        )

    def forward(self, obs, act):
        """拼接 (obs, act) 后前向，返回 (B, N) 分位数。"""
        return self.net(torch.cat([obs, act], dim=-1))


class GaussianPolicy(nn.Module):
    """对角高斯 + tanh 压缩，输出维度 3。"""

    def __init__(self, obs_dim: int, act_dim: int = 3, hidden: int = 128,
                 log_std_min: float = -5.0, log_std_max: float = 2.0):
        """输出均值与对数标准差的tanh压缩高斯策略。"""
        super().__init__()
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs):
        """返回 (均值, 对数标准差)。"""
        h = self.net(obs)
        mean = self.mean(h)
        log_std = torch.clamp(
            self.log_std(h), self.log_std_min, self.log_std_max
        )
        return mean, log_std

    def sample(self, obs):
        """重参数化采样并返回 tanh 修正后的 log-prob。"""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        z = mean + std * eps
        u = torch.tanh(z)
        logp = -0.5 * ((z - mean) / std).pow(2).sum(dim=-1)
        logp -= 0.5 * np.log(2.0 * np.pi) * self.act_dim
        logp -= log_std.sum(dim=-1)
        logp -= torch.log(1.0 - u.pow(2) + 1e-6).sum(dim=-1)
        return u, logp, mean

    def mean_action(self, obs):
        """确定性动作（评估用）。"""
        return torch.tanh(self.forward(obs)[0])


def _quantile_huber(pred, target, taus):
    """分位数 Huber 损失（QR-DQN/SAC 标准形式）：非对称加权 pinball 损失。"""
    """pred/target: (B, N)；返回分位数 Huber 损失。"""
    diff = target.unsqueeze(1) - pred.unsqueeze(2)
    abs_diff = diff.abs()
    huber = torch.where(
        abs_diff <= 1.0,
        0.5 * diff.pow(2),
        abs_diff - 0.5,
    )
    weight = (taus.view(1, -1, 1) - (diff.detach() < 0).float()).abs()
    return (weight * huber).mean(dim=(1, 2)).mean()


class SACAgent:
    """双分位数 critic + 高斯策略 + 自动熵系数 + 老化约束对偶变量。"""

    def __init__(self, obs_dim: int, act_dim: int = 3,
                 n_quantiles: int = 8, hidden: int = 128,
                 gamma: float = 0.99, tau: float = 0.005,
                 lr: float = 3e-4, alpha_lr: float = 3e-4,
                 risk_weight: float = 0.0, cvar_fraction: float = 0.25,
                 reward_scale: float = 0.05, seed: int = 0,
                 fixed_alpha: Optional[float] = None, device: str = "cpu"):
        """建 actor、双分位数 critic、目标网络与对偶变量。"""
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.risk_weight = float(np.clip(risk_weight, 0.0, 1.0))
        self.cvar_fraction = float(np.clip(cvar_fraction, 0.01, 1.0))
        self.reward_scale = float(reward_scale)
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.policy = GaussianPolicy(obs_dim, act_dim, hidden).to(self.device)
        self.critic1 = QuantileCritic(obs_dim, act_dim, n_quantiles, hidden).to(self.device)
        self.critic2 = QuantileCritic(obs_dim, act_dim, n_quantiles, hidden).to(self.device)
        self.target1 = QuantileCritic(obs_dim, act_dim, n_quantiles, hidden).to(self.device)
        self.target2 = QuantileCritic(obs_dim, act_dim, n_quantiles, hidden).to(self.device)
        self.target1.load_state_dict(self.critic1.state_dict())
        self.target2.load_state_dict(self.critic2.state_dict())
        for p in list(self.target1.parameters()) + list(self.target2.parameters()):
            p.requires_grad_(False)

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=lr)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        self.target_entropy = -float(act_dim)
        self.taus = torch.linspace(
            0.5 / n_quantiles, 1.0 - 0.5 / n_quantiles, n_quantiles,
            device=self.device,
        )
        self.lam = 0.0

    @property
    def alpha(self):
        """温度系数：固定值或按目标熵自动调节的对数 α 的指数。"""
        if self.fixed_alpha is not None:
            return self.fixed_alpha
        return float(self.log_alpha.exp().item())

    def act(self, obs, deterministic: bool = False) -> np.ndarray:
        """单步推理：确定性取均值，否则采样；输出 [-1,1]³。"""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                u = self.policy.mean_action(obs_t)
            else:
                u, _, _ = self.policy.sample(obs_t)
        return u.cpu().numpy().astype(np.float64).reshape(-1)

    def to_action(self, u, obs) -> Action:
        """把 [-1,1]^3 映射到当前控制区间。"""
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if hi <= lo + 1e-9:
            return Action(lo, 0.0, 0.0)
        base = lo + 0.5 * (float(u[0]) + 1.0) * (hi - lo)
        up = 0.5 * (float(u[1]) + 1.0) * (base - lo)
        dn = 0.5 * (float(u[2]) + 1.0) * (hi - base)
        return Action(base, up, dn)

    def update(self, batch, lam: float = 0.0) -> dict:
        """一次梯度更新：分位数 critic → actor → 温度 → 目标网络软更新。"""
        obs, act, rew, next_obs, done, cost = [x.to(self.device) for x in batch]
        r_aug = (rew - lam * cost) * self.reward_scale

        with torch.no_grad():
            next_u, next_logp, _ = self.policy.sample(next_obs)
            q1 = self.target1(next_obs, next_u)
            q2 = self.target2(next_obs, next_u)
            q_next = torch.min(q1, q2) - self.alpha * next_logp.unsqueeze(1)
            target = r_aug.unsqueeze(1) + self.gamma * (1.0 - done).unsqueeze(1) * q_next

        q1 = self.critic1(obs, act)
        q2 = self.critic2(obs, act)
        c1_loss = _quantile_huber(q1, target, self.taus)
        c2_loss = _quantile_huber(q2, target, self.taus)
        self.critic1_opt.zero_grad()
        c1_loss.backward()
        self.critic1_opt.step()
        self.critic2_opt.zero_grad()
        c2_loss.backward()
        self.critic2_opt.step()

        u, logp, _ = self.policy.sample(obs)
        q = torch.min(self.critic1(obs, u), self.critic2(obs, u))
        k = max(1, int(self.cvar_fraction * q.shape[1]))
        cvar = torch.topk(q, k, dim=1, largest=False).values.mean(dim=1)
        objective = (1.0 - self.risk_weight) * q.mean(dim=1) + self.risk_weight * cvar
        # 熵奖励 = -logp；损失 = -(Q + alpha * entropy)。
        policy_loss = -(objective - self.alpha * logp).mean()
        self.policy_opt.zero_grad()
        policy_loss.backward()
        self.policy_opt.step()

        if self.fixed_alpha is None:
            alpha_loss = -(
                self.log_alpha * (logp + self.target_entropy).detach()
            ).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        with torch.no_grad():
            for target_net, net in ((self.target1, self.critic1),
                                    (self.target2, self.critic2)):
                for tp, p in zip(target_net.parameters(), net.parameters()):
                    tp.mul_(1.0 - self.tau).add_(self.tau * p)
        return {
            "critic_loss": float(0.5 * (c1_loss + c2_loss).item()),
            "policy_loss": float(policy_loss.item()),
            "alpha": self.alpha,
            "mean_q": float(q.mean().item()),
        }

    def update_lambda(self, aging_cost: float, budget: float,

                      lr: float = 0.02) -> float:
        """对偶上升：老化成本超预算时提高乘子。"""
        self.lam = max(0.0, self.lam + lr * (aging_cost - budget) / 100.0)
        return self.lam

    def save(self, path):
        """保存全部网络与优化器状态到 npz/pt。"""
        torch.save({
            "policy": self.policy.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "lam": self.lam,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "risk_weight": self.risk_weight,
            "reward_scale": self.reward_scale,
        }, path)

    def load(self, path):
        """从磁盘恢复训练状态。"""
        data = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(data["policy"])
        self.critic1.load_state_dict(data["critic1"])
        self.critic2.load_state_dict(data["critic2"])
        with torch.no_grad():
            self.log_alpha.copy_(data["log_alpha"])
        self.lam = float(data.get("lam", 0.0))
        return self


class SACPolicy:
    """执行端包装：贪心动作，接口与规则/CEM 一致。"""

    name = "sac"

    def __init__(self, agent: SACAgent):
        """把训练好的 agent 包成环境可用的策略接口。"""
        self.agent = agent

    def act(self, obs) -> Action:
        """确定性推理并映射为 Action（经安全层投影前）。"""
        return self.agent.to_action(self.agent.act(obs, deterministic=True), obs)


def train_sac(env, episodes: int = 60, seed: int = 0,
              risk_weight: float = 0.0, aging_budget: Optional[float] = None,
              batch: int = 64, warmup: int = 500,
              reward_scale: float = 0.05, lambda_lr: float = 0.02,
              fixed_alpha: float = 0.2, lr: float = 3e-4,
              verbose: bool = False):
    """在环境上训练 SAC；返回 ``(agent, history)``。"""
    obs_dim = OBS_DIM
    agent = SACAgent(
        obs_dim=obs_dim,
        act_dim=3,
        risk_weight=risk_weight,
        reward_scale=reward_scale,
        seed=seed,
        fixed_alpha=fixed_alpha,
        lr=lr,
    )
    buf = ReplayBuffer(obs_dim, 3, seed=seed)
    history = []
    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        ep_cost = 0.0
        losses = []
        while not done:
            u = agent.act(obs)
            action = agent.to_action(u, obs)
            next_obs, reward, done, info = env.step(action)
            buf.add(obs, u, reward, next_obs, done, info["aging_cost"])
            if len(buf) >= warmup:
                losses.append(agent.update(buf.sample(batch), lam=agent.lam))
            obs = next_obs
            ep_reward += reward
            ep_cost += info["aging_cost"]
        if aging_budget is not None:
            agent.update_lambda(ep_cost, aging_budget, lr=lambda_lr)
        row = {
            "episode": ep,
            "reward": ep_reward,
            "aging_cost": ep_cost,
            "shortfall_kwh": env.ledger["shortfall_kwh"],
            "lam": agent.lam,
            "alpha": agent.alpha,
        }
        if losses:
            row["critic_loss"] = float(np.mean([x["critic_loss"] for x in losses]))
            row["policy_loss"] = float(np.mean([x["policy_loss"] for x in losses]))
        history.append(row)
        if verbose and (ep + 1) % 10 == 0:
            print("ep %3d reward %9.2f aging %7.2f lam %.3f alpha %.3f"
                  % (ep + 1, ep_reward, ep_cost, agent.lam, agent.alpha))
    return agent, history
