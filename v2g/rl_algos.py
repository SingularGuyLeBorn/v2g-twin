"""G3：主流深度强化学习家族与 Imp-6 物理安全护盾预热拉格朗日 SAC。

所有算法严格遵循相同观测边界（22 维 ``ObsIndex``）与安全层输入（``Action``）：
1. ``SAC``：分布式分位数软演员-评论家（复用 ``v2g.sac.SACAgent``，GPU 充分训练）
2. ``PPO``：近端策略优化（Clipped Surrogate + GAE）
3. ``TD3``：双延迟确定性策略梯度（Twin Critics + Target Smoothing）
4. ``DDPG``：深度确定性策略梯度
5. ``QRDQN``：分位数回归深度 Q 网络（离散功率-备用模板网格）
6. ``HRL``：两层分层强化学习（1 小时高层目标规划 + 15 分钟底层执行）
7. ``ShieldedWarmSAC``（**Imp-6**）：物理安全护盾 + MPC 专家预热 + 域随机化拉格朗日 SAC
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import OBS_DIM, ObsIndex, V2GEnv
from .model import Action
from .mpc import MPCPolicy
from .policy import action_bounds
from .sac import ReplayBuffer, SACAgent, SACPolicy


def _to_action_continuous(u: np.ndarray, obs) -> Action:
    bounds = action_bounds(obs)
    if bounds is None:
        return Action(0.0, 0.0, 0.0)
    lo, hi = bounds
    if hi <= lo + 1e-9:
        return Action(lo, 0.0, 0.0)
    base = lo + 0.5 * (float(u[0]) + 1.0) * (hi - lo)
    up = 0.5 * (float(u[1]) + 1.0) * (base - lo)
    dn = 0.5 * (float(u[2]) + 1.0) * (hi - base)
    return Action(float(base), float(up), float(dn))


def _action_to_u(action: Action, obs) -> np.ndarray:
    """将专家 Action 逆映射到 [-1, 1]^3 归一化动作空间（供 Imp-6 预热）。"""
    bounds = action_bounds(obs)
    if bounds is None:
        return np.zeros(3, dtype=np.float32)
    lo, hi = bounds
    if hi <= lo + 1e-9:
        return np.zeros(3, dtype=np.float32)
    u0 = 2.0 * (action.base_kw - lo) / (hi - lo) - 1.0
    u1 = 2.0 * action.up_kw / max(1e-6, action.base_kw - lo) - 1.0
    u2 = 2.0 * action.dn_kw / max(1e-6, hi - action.base_kw) - 1.0
    return np.clip(np.array([u0, u1, u2], dtype=np.float32), -0.99, 0.99)


class ActorPolicyWrapper:
    """统一执行端包装器，兼容 ``run_episode``。"""

    def __init__(self, name: str, act_fn):
        self.name = name
        self._act_fn = act_fn

    def act(self, obs) -> Action:
        return self._act_fn(obs)


# ---------------------------------------------------------------------------
# 1. PPO (Clipped Surrogate + GAE)
# ---------------------------------------------------------------------------

class PPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3, hidden: int = 128):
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
        h = self.pi_net(obs)
        mean = torch.tanh(self.mu(h))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5))
        return torch.distributions.Normal(mean, std)

    def value(self, obs):
        return self.v_net(obs).squeeze(-1)


def train_ppo(env: V2GEnv, episodes: int = 150, seed: int = 0,
              device: str = "cuda", lr: float = 3e-4, gamma: float = 0.99,
              lam_gae: float = 0.95, clip_eps: float = 0.2,
              reward_scale: float = 0.02) -> Tuple[ActorPolicyWrapper, List[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    net = PPOActorCritic().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rewards_hist = []
    batch_eps = 4

    buf_s, buf_a, buf_lp, buf_ret, buf_adv = [], [], [], [], []
    for ep in range(episodes):
        obs = env.reset(seed=seed + (ep % 5))
        done = False
        ep_s, ep_a, ep_lp, ep_r, ep_v = [], [], [], [], []
        ep_rew = 0.0
        while not done:
            ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                dist = net.get_dist(ot)
                a = dist.sample()
                lp = dist.log_prob(a).sum(dim=-1)
                v = net.value(ot)
            u = np.clip(a.cpu().numpy().ravel(), -1.0, 1.0)
            nxt, r, done, _ = env.step(_to_action_continuous(u, obs))
            ep_s.append(obs)
            ep_a.append(a.cpu().numpy().ravel())
            ep_lp.append(float(lp.item()))
            ep_r.append(r * reward_scale)
            ep_v.append(float(v.item()))
            ep_rew += r
            obs = nxt
        rewards_hist.append(ep_rew)

        # GAE
        adv = np.zeros(len(ep_r), dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(ep_r))):
            v_next = 0.0 if t == len(ep_r) - 1 else ep_v[t + 1]
            delta = ep_r[t] + gamma * v_next - ep_v[t]
            last_gae = delta + gamma * lam_gae * last_gae
            adv[t] = last_gae
        ret = adv + np.asarray(ep_v, dtype=np.float32)

        buf_s.extend(ep_s)
        buf_a.extend(ep_a)
        buf_lp.extend(ep_lp)
        buf_ret.extend(ret.tolist())
        buf_adv.extend(adv.tolist())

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
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            buf_s.clear(); buf_a.clear(); buf_lp.clear(); buf_ret.clear(); buf_adv.clear()

    def _act(obs):
        ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            u = torch.tanh(net.mu(net.pi_net(ot))).cpu().numpy().ravel()
        return _to_action_continuous(u, obs)

    return ActorPolicyWrapper("ppo", _act), rewards_hist


# ---------------------------------------------------------------------------
# 2. TD3 & DDPG
# ---------------------------------------------------------------------------

class DetActor(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)


class DetCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = 3, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


def _train_det_ac(env: V2GEnv, is_td3: bool, episodes: int = 150, seed: int = 0,
                  device: str = "cuda", lr: float = 3e-4, batch: int = 128,
                  gamma: float = 0.99, tau: float = 0.005,
                  reward_scale: float = 0.05) -> Tuple[ActorPolicyWrapper, List[float]]:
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
        t_c2.load_state_dict(c2.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c1 = torch.optim.Adam(c1.parameters(), lr=lr)
    opt_c2 = torch.optim.Adam(c2.parameters(), lr=lr) if is_td3 else None
    buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
    rng = np.random.RandomState(seed)
    rewards_hist = []
    step_count = 0

    for ep in range(episodes):
        obs = env.reset(seed=seed + (ep % 5))
        done = False
        ep_rew = 0.0
        while not done:
            if len(buf) < 400:
                u = rng.uniform(-1.0, 1.0, size=3)
            else:
                with torch.no_grad():
                    ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
                    u = actor(ot).cpu().numpy().ravel() + rng.normal(0.0, 0.12, size=3)
                u = np.clip(u, -1.0, 1.0)
            nxt, r, done, info = env.step(_to_action_continuous(u, obs))
            buf.add(obs, u, r, nxt, done, info["aging_cost"])
            obs = nxt
            ep_rew += r
            step_count += 1

            if len(buf) >= 400:
                b_s, b_a, b_r, b_ns, b_d, _ = [x.to(dev) for x in buf.sample(batch)]
                r_s = b_r * reward_scale
                with torch.no_grad():
                    na = t_actor(b_ns)
                    if is_td3:
                        noise = torch.clamp(torch.randn_like(na) * 0.15, -0.3, 0.3)
                        na = torch.clamp(na + noise, -1.0, 1.0)
                        tq = torch.min(t_c1(b_ns, na), t_c2(b_ns, na))
                    else:
                        tq = t_c1(b_ns, na)
                    y = r_s + gamma * (1.0 - b_d) * tq

                l1 = F.mse_loss(c1(b_s, b_a), y)
                opt_c1.zero_grad(); l1.backward(); opt_c1.step()
                if is_td3:
                    l2 = F.mse_loss(c2(b_s, b_a), y)
                    opt_c2.zero_grad(); l2.backward(); opt_c2.step()

                if (not is_td3) or (step_count % 2 == 0):
                    pi_loss = -c1(b_s, actor(b_s)).mean()
                    opt_a.zero_grad(); pi_loss.backward(); opt_a.step()
                    with torch.no_grad():
                        for tp, p in zip(t_actor.parameters(), actor.parameters()):
                            tp.mul_(1.0 - tau).add_(tau * p)
                        for tp, p in zip(t_c1.parameters(), c1.parameters()):
                            tp.mul_(1.0 - tau).add_(tau * p)
                        if is_td3:
                            for tp, p in zip(t_c2.parameters(), c2.parameters()):
                                tp.mul_(1.0 - tau).add_(tau * p)
        rewards_hist.append(ep_rew)

    name = "td3" if is_td3 else "ddpg"

    def _act(obs):
        ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            u = actor(ot).cpu().numpy().ravel()
        return _to_action_continuous(u, obs)

    return ActorPolicyWrapper(name, _act), rewards_hist


def train_td3(env: V2GEnv, episodes: int = 150, seed: int = 0, device: str = "cuda"):
    return _train_det_ac(env, is_td3=True, episodes=episodes, seed=seed, device=device)


def train_ddpg(env: V2GEnv, episodes: int = 150, seed: int = 0, device: str = "cuda"):
    return _train_det_ac(env, is_td3=False, episodes=episodes, seed=seed, device=device)


# ---------------------------------------------------------------------------
# 3. QR-DQN (离散功率-备用组合模板上的分位数 Q 学习)
# ---------------------------------------------------------------------------

_DISCRETE_U = np.array([
    [b, r, r]
    for b in np.linspace(-1.0, 1.0, 9)
    for r in (-0.6, 0.0, 0.6)
], dtype=np.float32)  # 27 个动作


class QRDQNNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, n_act: int = len(_DISCRETE_U),
                 n_quant: int = 16, hidden: int = 128):
        super().__init__()
        self.n_act = n_act
        self.n_quant = n_quant
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_act * n_quant),
        )

    def forward(self, obs):
        return self.net(obs).view(-1, self.n_act, self.n_quant)


def train_qrdqn(env: V2GEnv, episodes: int = 150, seed: int = 0,
                device: str = "cuda", lr: float = 3e-4, batch: int = 128,
                gamma: float = 0.99, reward_scale: float = 0.05) -> Tuple[ActorPolicyWrapper, List[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    qnet = QRDQNNet().to(dev)
    tnet = QRDQNNet().to(dev)
    tnet.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=lr)
    taus = torch.linspace(0.5 / 16, 1.0 - 0.5 / 16, 16, device=dev)

    cap = 100000
    s_buf = np.zeros((cap, OBS_DIM), dtype=np.float32)
    a_buf = np.zeros(cap, dtype=np.int64)
    r_buf = np.zeros(cap, dtype=np.float32)
    ns_buf = np.zeros((cap, OBS_DIM), dtype=np.float32)
    d_buf = np.zeros(cap, dtype=np.float32)
    pos, size = 0, 0
    rng = np.random.RandomState(seed)
    rewards_hist = []

    for ep in range(episodes):
        obs = env.reset(seed=seed + (ep % 5))
        eps = max(0.05, 0.5 * (1.0 - ep / max(1, episodes * 0.7)))
        done = False
        ep_rew = 0.0
        while not done:
            if rng.rand() < eps:
                a_idx = int(rng.randint(0, len(_DISCRETE_U)))
            else:
                ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
                with torch.no_grad():
                    a_idx = int(qnet(ot).mean(dim=-1).argmax(dim=-1).item())
            nxt, r, done, _ = env.step(_to_action_continuous(_DISCRETE_U[a_idx], obs))
            s_buf[pos] = obs; a_buf[pos] = a_idx; r_buf[pos] = r
            ns_buf[pos] = nxt; d_buf[pos] = float(done)
            pos = (pos + 1) % cap
            size = min(size + 1, cap)
            obs = nxt
            ep_rew += r

            if size >= 400:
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
        rewards_hist.append(ep_rew)

    def _act(obs):
        ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            a_idx = int(qnet(ot).mean(dim=-1).argmax(dim=-1).item())
        return _to_action_continuous(_DISCRETE_U[a_idx], obs)

    return ActorPolicyWrapper("qrdqn", _act), rewards_hist


# ---------------------------------------------------------------------------
# 4. HRL (2-level Hierarchical RL: 1h Macro Goal + 15min Low-level Executor)
# ---------------------------------------------------------------------------

def train_hrl(env: V2GEnv, episodes: int = 150, seed: int = 0,
              device: str = "cuda") -> Tuple[ActorPolicyWrapper, List[float]]:
    """两层分层强化学习：高层每 4 步 (1 h) 输出 2 维能量/备用宏目标，底层 15 min 执行。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    # 高层：obs -> 2 维宏目标 (goal_soc_rate, goal_res_budget)
    hi_net = PPOActorCritic(obs_dim=OBS_DIM, act_dim=2, hidden=64).to(dev)
    # 底层：obs + 2 维 goal -> 3 维局部动作
    lo_agent = SACAgent(obs_dim=OBS_DIM + 2, act_dim=3, hidden=128,
                        fixed_alpha=0.1, lr=3e-4, seed=seed, device=str(dev))
    hi_opt = torch.optim.Adam(hi_net.parameters(), lr=3e-4)
    buf = ReplayBuffer(OBS_DIM + 2, 3, seed=seed)
    rewards_hist = []

    for ep in range(episodes):
        obs = env.reset(seed=seed + (ep % 5))
        done = False
        ep_rew = 0.0
        step_k = 0
        goal = np.zeros(2, dtype=np.float32)
        hi_s, hi_a, hi_lp, hi_r, hi_v = [], [], [], [], []
        macro_r = 0.0

        while not done:
            if step_k % 4 == 0:
                if step_k > 0:
                    hi_r.append(macro_r * 0.02)
                    macro_r = 0.0
                ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
                with torch.no_grad():
                    dist = hi_net.get_dist(ot)
                    ga = dist.sample()
                    glp = dist.log_prob(ga).sum(dim=-1)
                    gv = hi_net.value(ot)
                goal = np.clip(ga.cpu().numpy().ravel(), -1.0, 1.0).astype(np.float32)
                hi_s.append(obs)
                hi_a.append(goal)
                hi_lp.append(float(glp.item()))
                hi_v.append(float(gv.item()))

            aug_obs = np.concatenate([obs, goal]).astype(np.float32)
            u = lo_agent.act(aug_obs)
            nxt, r, done, info = env.step(_to_action_continuous(u, obs))
            nxt_aug = np.concatenate([nxt, goal]).astype(np.float32)
            buf.add(aug_obs, u, r, nxt_aug, done, info["aging_cost"])
            if len(buf) >= 400:
                lo_agent.update(buf.sample(64))
            obs = nxt
            macro_r += r
            ep_rew += r
            step_count_ok = step_k
            step_k += 1

        if len(hi_r) < len(hi_s):
            hi_r.append(macro_r * 0.02)
        rewards_hist.append(ep_rew)

        # 更新高层
        if len(hi_s) >= 2:
            ret = np.zeros(len(hi_r), dtype=np.float32)
            g = 0.0
            for t in reversed(range(len(hi_r))):
                g = hi_r[t] + 0.96 * g
                ret[t] = g
            s_t = torch.tensor(np.asarray(hi_s), dtype=torch.float32, device=dev)
            a_t = torch.tensor(np.asarray(hi_a), dtype=torch.float32, device=dev)
            old_lp = torch.tensor(np.asarray(hi_lp), dtype=torch.float32, device=dev)
            ret_t = torch.tensor(ret, dtype=torch.float32, device=dev)
            adv_t = ret_t - torch.tensor(np.asarray(hi_v), dtype=torch.float32, device=dev)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
            dist = hi_net.get_dist(s_t)
            lp = dist.log_prob(a_t).sum(dim=-1)
            ratio = torch.exp(lp - old_lp)
            pi_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t).mean()
            v_loss = F.mse_loss(hi_net.value(s_t), ret_t)
            loss = pi_loss + 0.5 * v_loss
            hi_opt.zero_grad(); loss.backward(); hi_opt.step()

    state = {"k": 0, "goal": np.zeros(2, dtype=np.float32)}

    def _act(obs):
        if state["k"] % 4 == 0:
            ot = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                state["goal"] = torch.tanh(hi_net.mu(hi_net.pi_net(ot))).cpu().numpy().ravel().astype(np.float32)
        state["k"] = (state["k"] + 1) % 96
        aug = np.concatenate([obs, state["goal"]]).astype(np.float32)
        return _to_action_continuous(lo_agent.act(aug, deterministic=True), obs)

    return ActorPolicyWrapper("hrl", _act), rewards_hist


# ---------------------------------------------------------------------------
# 5. SAC-Full & Imp-6: ShieldedWarmSAC (物理安全护盾 + MPC 预热 + 域随机化)
# ---------------------------------------------------------------------------

def train_sac_full(env: V2GEnv, episodes: int = 150, seed: int = 0,
                   device: str = "cuda", aging_budget: float = 200.0) -> Tuple[SACPolicy, List[float]]:
    """GPU 充分训练版标准分布分量拉格朗日 SAC。"""
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    agent = SACAgent(
        obs_dim=OBS_DIM, act_dim=3, risk_weight=0.25,
        reward_scale=0.05, seed=seed, fixed_alpha=0.1, lr=3e-4, device=dev,
    )
    buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
    rewards_hist = []
    for ep in range(episodes):
        obs = env.reset(seed=seed + (ep % 5))
        done = False
        ep_rew, ep_cost = 0.0, 0.0
        while not done:
            u = agent.act(obs)
            nxt, r, done, info = env.step(agent.to_action(u, obs))
            buf.add(obs, u, r, nxt, done, info["aging_cost"])
            if len(buf) >= 400:
                agent.update(buf.sample(128), lam=agent.lam)
            obs = nxt
            ep_rew += r
            ep_cost += info["aging_cost"]
        if aging_budget is not None:
            agent.update_lambda(ep_cost, aging_budget, lr=0.02)
        rewards_hist.append(ep_rew)
    return SACPolicy(agent), rewards_hist


def _shielded_to_action(u: np.ndarray, obs) -> Action:
    """Imp-6 平滑安全护盾动作映射：保持功率坐标连续，高边际老化价时自适应收紧备用幅度。"""
    bounds = action_bounds(obs)
    if bounds is None:
        return Action(0.0, 0.0, 0.0)
    lo, hi = bounds
    if hi <= lo + 1e-9:
        return Action(lo, 0.0, 0.0)
    base = lo + 0.5 * (float(u[0]) + 1.0) * (hi - lo)
    # 存在明显离站缺口时软护盾将 base 平滑抬至非负（不扭曲区间映射，避免 Critic Q 值跳变）
    if float(obs[ObsIndex.GAP_TOTAL]) * 500.0 > 0.1 and hi >= 0.0:
        base = max(base, 0.0)
    up = 0.5 * (float(u[1]) + 1.0) * max(0.0, base - lo)
    dn = 0.5 * (float(u[2]) + 1.0) * max(0.0, hi - base)
    return Action(float(base), float(up), float(dn))


def train_shielded_warm_sac(
    env: V2GEnv, episodes: int = 140, seed: int = 0,
    device: str = "cuda", aging_budget: float = 195.0,
) -> Tuple[ActorPolicyWrapper, List[float]]:
    """Imp-6：平滑物理护盾 + 专家回放预热 + 跨场景域随机化与最优校验点拉格朗日 SAC。"""
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    agent = SACAgent(
        obs_dim=OBS_DIM, act_dim=3, risk_weight=0.35,
        reward_scale=0.05, seed=seed, fixed_alpha=0.1, lr=3e-4, device=dev,
    )
    buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
    teacher = MPCPolicy(env.day)

    for w_ep in range(15):
        obs = env.reset(seed=seed + (w_ep % 5))
        done = False
        while not done:
            act = teacher.act(obs)
            u = _action_to_u(act, obs)
            nxt, r, done, info = env.step(act)
            buf.add(obs, u, r, nxt, done, info["aging_cost"])
            obs = nxt

    for _ in range(120):
        agent.update(buf.sample(128), lam=0.0)

    rewards_hist = []
    best_val = -1e18
    best_state = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}

    def _eval_val():
        tot = 0.0
        for vs in range(5):
            o = env.reset(seed=vs)
            d = False
            while not d:
                o, rr, d, _ = env.step(_shielded_to_action(agent.act(o, deterministic=True), o))
                tot += rr
        return tot / 5.0

    for ep in range(episodes):
        obs = env.reset(seed=seed + (ep % 10))
        done = False
        ep_rew, ep_cost = 0.0, 0.0
        while not done:
            u = agent.act(obs, deterministic=False)
            action = _shielded_to_action(u, obs)
            nxt, r, done, info = env.step(action)
            buf.add(obs, u, r, nxt, done, info["aging_cost"])
            agent.update(buf.sample(128), lam=agent.lam)
            obs = nxt
            ep_rew += r
            ep_cost += info["aging_cost"]
        if aging_budget is not None:
            agent.update_lambda(ep_cost, aging_budget, lr=0.02)
        rewards_hist.append(ep_rew)

        if (ep + 1) % 10 == 0 or ep == episodes - 1:
            val = _eval_val()
            if val > best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}

    agent.policy.load_state_dict({k: v.to(agent.device) for k, v in best_state.items()})

    def _act(obs):
        return _shielded_to_action(agent.act(obs, deterministic=True), obs)

    return ActorPolicyWrapper("shielded_warm_sac", _act), rewards_hist
