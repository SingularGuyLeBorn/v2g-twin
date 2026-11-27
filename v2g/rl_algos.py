"""G3：主流深度强化学习家族（观测归一化 + PBRS 塑形支持 + Imp-6）。

所有算法严格遵循相同观测边界（22 维 ``ObsIndex``）与安全层输入（``Action``）：
1. ``SAC``：分布式分位数软演员-评论家（复用 ``v2g.sac.SACAgent``，GPU 充分训练）
2. ``PPO``：近端策略优化（Clipped Surrogate + GAE + 余弦学习率退火）
3. ``TD3``：双延迟确定性策略梯度（Twin Critics + Target Smoothing）
4. ``DDPG``：深度确定性策略梯度
5. ``QRDQN``：分位数回归深度 Q 网络（离散功率-备用模板网格）
6. ``HRL``：两层分层强化学习（1 小时高层目标规划 + 15 分钟底层执行）
7. ``ShieldedWarmSAC``（**Imp-6**）：平滑安全护盾 + MPC 回放预热 + 域随机化 + 校验选优拉格朗日 SAC
"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import OBS_DIM, ObsIndex, V2GEnv
from .model import Action
from .mpc import MPCPolicy
from .policy import action_bounds
from .sac import ReplayBuffer, SACAgent


class RunningObsNorm:
    """在线 Welford 观测均值/方差归一化器；评估阶段冻结统计量。"""

    def __init__(self, dim: int = OBS_DIM, clip: float = 5.0):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.ones(dim, dtype=np.float64)
        self.count = 1.0
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        self.count += 1.0
        delta = arr - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (arr - self.mean)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.maximum(self.m2 / max(1.0, self.count), 1e-4))
        z = (np.asarray(x, dtype=np.float64) - self.mean) / std
        return np.clip(z, -self.clip, self.clip).astype(np.float32)


def _to_action_continuous(u: np.ndarray, raw_obs) -> Action:
    bounds = action_bounds(raw_obs)
    if bounds is None:
        return Action(0.0, 0.0, 0.0)
    lo, hi = bounds
    if hi <= lo + 1e-9:
        return Action(lo, 0.0, 0.0)
    base = lo + 0.5 * (float(u[0]) + 1.0) * (hi - lo)
    up = 0.5 * (float(u[1]) + 1.0) * (base - lo)
    dn = 0.5 * (float(u[2]) + 1.0) * (hi - base)
    return Action(float(base), float(up), float(dn))


def _action_to_u(action: Action, raw_obs) -> np.ndarray:
    """将专家 Action 逆映射到 [-1, 1]^3 归一化动作空间（供 Imp-6 预热）。"""
    bounds = action_bounds(raw_obs)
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
    """统一执行端包装器，兼容 ``run_episode``；动作计算基于原始观测边界，网络输入可经归一化。"""

    def __init__(self, name: str, act_fn):
        self.name = name
        self._act_fn = act_fn

    def act(self, obs) -> Action:
        return self._act_fn(obs)


# ---------------------------------------------------------------------------
# 1. PPO (Clipped Surrogate + GAE + ObsNorm)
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


def train_ppo(env: V2GEnv, episodes: int = 500, seed: int = 0,
              device: str = "cuda", lr: float = 3e-4, gamma: float = 0.99,
              lam_gae: float = 0.95, clip_eps: float = 0.2,
              reward_scale: float = 0.02) -> Tuple[ActorPolicyWrapper, List[float]]:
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
        ot = torch.as_tensor(norm.normalize(raw_obs), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            u = torch.tanh(net.mu(net.pi_net(ot))).cpu().numpy().ravel()
        return _to_action_continuous(u, raw_obs)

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


def _train_det_ac(env: V2GEnv, is_td3: bool, episodes: int = 500, seed: int = 0,
                  device: str = "cuda", lr: float = 3e-4, batch: int = 256,
                  gamma: float = 0.99, tau: float = 0.005, update_every: int = 2,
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
                        tq = torch.min(t_c1(b_ns, na), t_c2(b_ns, na))
                    else:
                        tq = t_c1(b_ns, na)
                    y = r_s + gamma * (1.0 - b_d) * tq

                l1 = F.mse_loss(c1(b_s, b_a), y)
                opt_c1.zero_grad(); l1.backward(); opt_c1.step()
                if is_td3:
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
                        if is_td3:
                            for tp, p in zip(t_c2.parameters(), c2.parameters()):
                                tp.mul_(1.0 - tau).add_(tau * p)
        rewards_hist.append(ep_true_rew)

    name = "td3" if is_td3 else "ddpg"

    def _act(raw_obs):
        ot = torch.as_tensor(norm.normalize(raw_obs), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            u = actor(ot).cpu().numpy().ravel()
        return _to_action_continuous(u, raw_obs)

    return ActorPolicyWrapper(name, _act), rewards_hist


def train_td3(env: V2GEnv, episodes: int = 500, seed: int = 0, device: str = "cuda"):
    return _train_det_ac(env, is_td3=True, episodes=episodes, seed=seed, device=device)


def train_ddpg(env: V2GEnv, episodes: int = 500, seed: int = 0, device: str = "cuda"):
    return _train_det_ac(env, is_td3=False, episodes=episodes, seed=seed, device=device)


# ---------------------------------------------------------------------------
# 3. QR-DQN (离散功率-备用组合模板上的分位数 Q 学习)
# ---------------------------------------------------------------------------

_DISCRETE_U = np.array([
    [b, r, r]
    for b in np.linspace(-1.0, 1.0, 9)
    for r in (-0.6, 0.0, 0.6)
], dtype=np.float32)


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


def train_qrdqn(env: V2GEnv, episodes: int = 500, seed: int = 0,
                device: str = "cuda", lr: float = 3e-4, batch: int = 256,
                gamma: float = 0.99, update_every: int = 2,
                reward_scale: float = 0.05) -> Tuple[ActorPolicyWrapper, List[float]]:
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
        ot = torch.as_tensor(norm.normalize(raw_obs), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            a_idx = int(qnet(ot).mean(dim=-1).argmax(dim=-1).item())
        return _to_action_continuous(_DISCRETE_U[a_idx], raw_obs)

    return ActorPolicyWrapper("qrdqn", _act), rewards_hist


# ---------------------------------------------------------------------------
# 4. HRL (2-level Hierarchical RL: 1h Macro Goal + 15min Low-level Executor)
# ---------------------------------------------------------------------------

def train_hrl(env: V2GEnv, episodes: int = 500, seed: int = 0,
              device: str = "cuda", update_every: int = 2) -> Tuple[ActorPolicyWrapper, List[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    hi_net = PPOActorCritic(obs_dim=OBS_DIM, act_dim=2, hidden=64).to(dev)
    lo_agent = SACAgent(obs_dim=OBS_DIM + 2, act_dim=3, hidden=128,
                        fixed_alpha=0.1, lr=3e-4, seed=seed, device=str(dev))
    hi_opt = torch.optim.Adam(hi_net.parameters(), lr=3e-4)
    buf = ReplayBuffer(OBS_DIM + 2, 3, seed=seed)
    norm = RunningObsNorm(OBS_DIM)
    rewards_hist = []
    step_total = 0

    for ep in range(episodes):
        raw_obs = env.reset(seed=seed + (ep % 10))
        done = False
        ep_true_rew = 0.0
        step_k = 0
        goal = np.zeros(2, dtype=np.float32)
        hi_s, hi_a, hi_lp, hi_r, hi_v = [], [], [], [], []
        macro_r = 0.0

        while not done:
            norm.update(raw_obs)
            n_obs = norm.normalize(raw_obs)
            if step_k % 4 == 0:
                if step_k > 0:
                    hi_r.append(macro_r * 0.02)
                    macro_r = 0.0
                ot = torch.as_tensor(n_obs, dtype=torch.float32, device=dev).unsqueeze(0)
                with torch.no_grad():
                    dist = hi_net.get_dist(ot)
                    ga = dist.sample()
                    glp = dist.log_prob(ga).sum(dim=-1)
                    gv = hi_net.value(ot)
                goal = np.clip(ga.cpu().numpy().ravel(), -1.0, 1.0).astype(np.float32)
                hi_s.append(n_obs); hi_a.append(goal); hi_lp.append(float(glp.item())); hi_v.append(float(gv.item()))

            aug_obs = np.concatenate([n_obs, goal]).astype(np.float32)
            u = lo_agent.act(aug_obs)
            nxt, r, done, info = env.step(_to_action_continuous(u, raw_obs))
            nxt_aug = np.concatenate([norm.normalize(nxt), goal]).astype(np.float32)
            buf.add(aug_obs, u, r, nxt_aug, done, info["aging_cost"])
            step_total += 1
            if len(buf) >= 400 and step_total % update_every == 0:
                lo_agent.update(buf.sample(128))
            raw_obs = nxt
            macro_r += r
            ep_true_rew += info.get("true_reward", r)
            step_k += 1

        if len(hi_r) < len(hi_s):
            hi_r.append(macro_r * 0.02)
        rewards_hist.append(ep_true_rew)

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

    def _act(raw_obs):
        n_obs = norm.normalize(raw_obs)
        if state["k"] % 4 == 0:
            ot = torch.as_tensor(n_obs, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                state["goal"] = torch.tanh(hi_net.mu(hi_net.pi_net(ot))).cpu().numpy().ravel().astype(np.float32)
        state["k"] = (state["k"] + 1) % 96
        aug = np.concatenate([n_obs, state["goal"]]).astype(np.float32)
        return _to_action_continuous(lo_agent.act(aug, deterministic=True), raw_obs)

    return ActorPolicyWrapper("hrl", _act), rewards_hist


# ---------------------------------------------------------------------------
# 5. SAC-Full & Imp-6: ShieldedWarmSAC
# ---------------------------------------------------------------------------

def train_sac_full(env: V2GEnv, episodes: int = 500, seed: int = 0,
                   device: str = "cuda", aging_budget: float = 200.0,
                   update_every: int = 2) -> Tuple[ActorPolicyWrapper, List[float]]:
    """GPU 充分收敛版标准分布分量拉格朗日 SAC（含观测归一化）。"""
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    agent = SACAgent(
        obs_dim=OBS_DIM, act_dim=3, risk_weight=0.25,
        reward_scale=0.05, seed=seed, fixed_alpha=0.1, lr=3e-4, device=dev,
    )
    buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
    norm = RunningObsNorm(OBS_DIM)
    rewards_hist = []
    step_total = 0
    for ep in range(episodes):
        raw_obs = env.reset(seed=seed + (ep % 10))
        done = False
        ep_true_rew, ep_cost = 0.0, 0.0
        while not done:
            norm.update(raw_obs)
            n_obs = norm.normalize(raw_obs)
            u = agent.act(n_obs)
            nxt, r, done, info = env.step(_to_action_continuous(u, raw_obs))
            buf.add(n_obs, u, r, norm.normalize(nxt), done, info["aging_cost"])
            step_total += 1
            if len(buf) >= 400 and step_total % update_every == 0:
                agent.update(buf.sample(256), lam=agent.lam)
            raw_obs = nxt
            ep_true_rew += info.get("true_reward", r)
            ep_cost += info["aging_cost"]
        if aging_budget is not None:
            agent.update_lambda(ep_cost, aging_budget, lr=0.02)
        rewards_hist.append(ep_true_rew)

    def _act(raw_obs):
        return _to_action_continuous(agent.act(norm.normalize(raw_obs), deterministic=True), raw_obs)

    return ActorPolicyWrapper("sac_full", _act), rewards_hist


def _shielded_to_action(u: np.ndarray, raw_obs) -> Action:
    """Imp-6 平滑安全护盾动作映射：存在离站缺口时屏蔽低效主动放电。"""
    bounds = action_bounds(raw_obs)
    if bounds is None:
        return Action(0.0, 0.0, 0.0)
    lo, hi = bounds
    if hi <= lo + 1e-9:
        return Action(lo, 0.0, 0.0)
    base = lo + 0.5 * (float(u[0]) + 1.0) * (hi - lo)
    if float(raw_obs[ObsIndex.GAP_TOTAL]) * 500.0 > 0.1 and hi >= 0.0:
        base = max(base, 0.0)
    up = 0.5 * (float(u[1]) + 1.0) * max(0.0, base - lo)
    dn = 0.5 * (float(u[2]) + 1.0) * max(0.0, hi - base)
    return Action(float(base), float(up), float(dn))


def train_shielded_warm_sac(
    env: V2GEnv, episodes: int = 500, seed: int = 0,
    device: str = "cuda", aging_budget: float = 195.0,
    update_every: int = 2,
) -> Tuple[ActorPolicyWrapper, List[float]]:
    """Imp-6：平滑物理护盾 + 专家回放预热 + 跨场景域随机化与最优校验点拉格朗日 SAC。"""
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    agent = SACAgent(
        obs_dim=OBS_DIM, act_dim=3, risk_weight=0.35,
        reward_scale=0.05, seed=seed, fixed_alpha=0.1, lr=3e-4, device=dev,
    )
    buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
    norm = RunningObsNorm(OBS_DIM)
    teacher = MPCPolicy(env.day)

    for w_ep in range(15):
        raw_obs = env.reset(seed=seed + (w_ep % 5))
        done = False
        while not done:
            norm.update(raw_obs)
            n_obs = norm.normalize(raw_obs)
            act = teacher.act(raw_obs)
            u = _action_to_u(act, raw_obs)
            nxt, r, done, info = env.step(act)
            buf.add(n_obs, u, r, norm.normalize(nxt), done, info["aging_cost"])
            raw_obs = nxt

    for _ in range(120):
        agent.update(buf.sample(256), lam=0.0)

    rewards_hist = []
    best_val = -1e18
    best_state = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}
    step_total = 0

    def _eval_val():
        tot = 0.0
        for vs in range(5):
            o = env.reset(seed=vs)
            d = False
            while not d:
                o, rr, d, inf = env.step(_shielded_to_action(agent.act(norm.normalize(o), deterministic=True), o))
                tot += inf.get("true_reward", rr)
        return tot / 5.0

    for ep in range(episodes):
        raw_obs = env.reset(seed=seed + (ep % 10))
        done = False
        ep_true_rew, ep_cost = 0.0, 0.0
        while not done:
            norm.update(raw_obs)
            n_obs = norm.normalize(raw_obs)
            u = agent.act(n_obs, deterministic=False)
            action = _shielded_to_action(u, raw_obs)
            nxt, r, done, info = env.step(action)
            buf.add(n_obs, u, r, norm.normalize(nxt), done, info["aging_cost"])
            step_total += 1
            if step_total % update_every == 0:
                agent.update(buf.sample(256), lam=agent.lam)
            raw_obs = nxt
            ep_true_rew += info.get("true_reward", r)
            ep_cost += info["aging_cost"]
        if aging_budget is not None:
            agent.update_lambda(ep_cost, aging_budget, lr=0.02)
        rewards_hist.append(ep_true_rew)

        if (ep + 1) % 25 == 0 or ep == episodes - 1:
            val = _eval_val()
            if val > best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}

    agent.policy.load_state_dict({k: v.to(agent.device) for k, v in best_state.items()})

    def _act(raw_obs):
        return _shielded_to_action(agent.act(norm.normalize(raw_obs), deterministic=True), raw_obs)

    return ActorPolicyWrapper("shielded_warm_sac", _act), rewards_hist


# ---------------------------------------------------------------------------
# 6. V3 Imp-17 & Imp-18c & Method-A/B: Residual-MILP-PPO, GRU-IQN, MAPPO, 自适应收敛引擎
# ---------------------------------------------------------------------------

def _residual_to_action(base_act: Action, delta_u: np.ndarray, raw_obs, scale: float = 0.35) -> Action:
    """将 Rolling-MILP 先验动作与有界残差 delta_u in [-1,1]^3 合成安全区间内动作。"""
    bounds = action_bounds(raw_obs)
    if bounds is None:
        return Action(0.0, 0.0, 0.0)
    lo, hi = bounds
    if hi <= lo + 1e-9:
        return Action(lo, 0.0, 0.0)
    span = hi - lo
    base = float(np.clip(base_act.base_kw + scale * float(delta_u[0]) * span, lo, hi))
    max_up = max(0.0, base - lo)
    max_dn = max(0.0, hi - base)
    up = float(np.clip(base_act.up_kw + scale * float(delta_u[1]) * max_up, 0.0, max_up))
    dn = float(np.clip(base_act.dn_kw + scale * float(delta_u[2]) * max_dn, 0.0, max_dn))
    return Action(base, up, dn)


def _eval_rl_val(env: V2GEnv, act_fn, val_seeds=(100, 101)) -> float:
    tot = 0.0
    for vs in val_seeds:
        o = env.reset(seed=int(vs))
        done = False
        while not done:
            o, r, done, info = env.step(act_fn(o))
            tot += info.get("true_reward", r)
    return tot / max(1, len(val_seeds))


def train_residual_milp_ppo(
    env: V2GEnv,
    seed: int = 0,
    train_seeds=(0, 1, 2),
    val_seeds=(100, 101),
    max_episodes: int = 1200,
    lr: float = 3e-4,
    hidden_dim: int = 128,
    gamma: float = 0.99,
    clip_eps: float = 0.18,
    ent_coef: float = 0.015,
    res_scale: float = 0.35,
    device: str = "cuda",
):
    """Imp-17a：以 Rolling-MILP 为安全基座的残差策略 PPO + 平台期逃逸自适应收敛。"""
    from .solvers import RollingMILPPolicy
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    np_rng = np.random.RandomState(seed)
    base_pol = RollingMILPPolicy(env.day, horizon=6)

    class _ResActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(
                nn.Linear(OBS_DIM + 3, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            )
            self.mu = nn.Linear(hidden_dim, 3)
            # 零初始化残差输出层，使策略开局精确退化为强 Rolling-MILP 先验
            nn.init.zeros_(self.mu.weight)
            nn.init.zeros_(self.mu.bias)
            self.log_std = nn.Parameter(torch.full((3,), -1.2))
            self.v = nn.Sequential(
                nn.Linear(OBS_DIM + 3, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )

    net = _ResActorCritic().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    norm = RunningObsNorm(OBS_DIM)
    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=80, max_steps=max_episodes, eval_every=40,
        patience_1=3, patience_2=3, min_delta=1.0, max_escapes=2, maximize=True,
    ))
    rewards_hist = []
    cur_ent = float(ent_coef)
    batch_s, batch_a, batch_lp, batch_adv, batch_ret = [], [], [], [], []

    def _feat(raw_obs, b_act: Action) -> np.ndarray:
        n_obs = norm.normalize(raw_obs)
        bounds = action_bounds(raw_obs)
        if bounds is None or bounds[1] <= bounds[0] + 1e-9:
            b_feat = np.zeros(3, dtype=np.float32)
        else:
            lo, hi = bounds
            b_feat = np.array([
                2.0 * (b_act.base_kw - lo) / (hi - lo) - 1.0,
                b_act.up_kw / max(1.0, hi - lo),
                b_act.dn_kw / max(1.0, hi - lo),
            ], dtype=np.float32)
        return np.concatenate([n_obs, b_feat]).astype(np.float32)

    def _det_act(raw_obs):
        b_act = base_pol.act(raw_obs)
        ft = torch.as_tensor(_feat(raw_obs, b_act), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            du = torch.tanh(net.mu(net.pi(ft))).cpu().numpy().ravel()
        return _residual_to_action(b_act, du, raw_obs, scale=res_scale)

    for ep in range(1, max_episodes + 1):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4
        raw_obs = env.reset(seed=tr_seed)
        done = False
        ep_s, ep_a, ep_lp, ep_r, ep_v = [], [], [], [], []
        ep_true_rew = 0.0
        while not done:
            norm.update(raw_obs)
            b_act = base_pol.act(raw_obs)
            ft = _feat(raw_obs, b_act)
            st_t = torch.as_tensor(ft, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                mu = torch.tanh(net.mu(net.pi(st_t)))
                std = torch.exp(torch.clamp(net.log_std, -2.5, 0.2))
                dist = torch.distributions.Normal(mu, std)
                u = torch.clamp(dist.sample(), -1.0, 1.0)
                lp = dist.log_prob(u).sum(-1)
                val = net.v(st_t).squeeze(-1)
            u_np = u.squeeze(0).cpu().numpy()
            nxt, r, done, info = env.step(_residual_to_action(b_act, u_np, raw_obs, scale=res_scale))
            ep_s.append(ft); ep_a.append(u_np); ep_lp.append(float(lp.item()))
            ep_r.append(float(r)); ep_v.append(float(val.item()))
            raw_obs = nxt
            ep_true_rew += info.get("true_reward", r)
        rewards_hist.append(ep_true_rew)

        adv = np.zeros(len(ep_r), dtype=np.float32)
        ret = np.zeros(len(ep_r), dtype=np.float32)
        gae, nxt_v = 0.0, 0.0
        for t in reversed(range(len(ep_r))):
            delta = ep_r[t] + gamma * nxt_v - ep_v[t]
            gae = delta + gamma * 0.95 * gae
            adv[t] = gae
            ret[t] = gae + ep_v[t]
            nxt_v = ep_v[t]
        batch_s.extend(ep_s); batch_a.extend(ep_a); batch_lp.extend(ep_lp)
        batch_adv.extend(adv.tolist()); batch_ret.extend(ret.tolist())

        if ep % 4 == 0:
            bs = torch.as_tensor(np.asarray(batch_s), dtype=torch.float32, device=dev)
            ba = torch.as_tensor(np.asarray(batch_a), dtype=torch.float32, device=dev)
            blp = torch.as_tensor(np.asarray(batch_lp), dtype=torch.float32, device=dev)
            badv = torch.as_tensor(np.asarray(batch_adv), dtype=torch.float32, device=dev)
            bret = torch.as_tensor(np.asarray(batch_ret), dtype=torch.float32, device=dev)
            badv = (badv - badv.mean()) / (badv.std() + 1e-6)
            for _ in range(4):
                idx = np_rng.permutation(len(bs))
                for st_i in range(0, len(bs), 128):
                    mb = idx[st_i:st_i + 128]
                    mu = torch.tanh(net.mu(net.pi(bs[mb])))
                    std = torch.exp(torch.clamp(net.log_std, -2.5, 0.2))
                    dist = torch.distributions.Normal(mu, std)
                    new_lp = dist.log_prob(ba[mb]).sum(-1)
                    ratio = torch.exp(new_lp - blp[mb])
                    s1 = ratio * badv[mb]
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv[mb]
                    pi_loss = -torch.min(s1, s2).mean() - cur_ent * dist.entropy().mean()
                    v_loss = F.mse_loss(net.v(bs[mb]).squeeze(-1), bret[mb])
                    loss = pi_loss + 0.5 * v_loss
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            batch_s.clear(); batch_a.clear(); batch_lp.clear(); batch_adv.clear(); batch_ret.clear()

        if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
            val_sc = _eval_rl_val(env, _det_act, val_seeds)
            snap = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            dec = mon.update(ep, val_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
            if dec.action == "escape":
                for g in opt.param_groups:
                    g["lr"] = max(2e-5, g["lr"] * 0.5)
                cur_ent = min(0.04, cur_ent * 1.5)
                with torch.no_grad():
                    net.log_std.add_(0.25).clamp_(-2.5, 0.2)
            elif dec.action == "stop":
                break

    if mon.best_state is not None:
        snap, m_b, m2_b, cnt_b = mon.best_state
        net.load_state_dict({k: v.to(dev) for k, v in snap.items()})
        norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
    return ActorPolicyWrapper("residual_milp_ppo", _det_act), rewards_hist, mon.summary()


class _GRUIQNNet(nn.Module):
    """Imp-17b：4 步 GRU 历史编码 + 余弦连续分位数映射（IQN） over 27 物理模板。"""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128, n_cos: int = 32):
        super().__init__()
        self.n_cos = int(n_cos)
        self.gru = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.cos_fc = nn.Linear(n_cos, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        self.register_buffer("pis", torch.arange(1, n_cos + 1, dtype=torch.float32) * float(np.pi))

    def forward(self, seq_x: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
        # seq_x: (B, L, D), taus: (B, N_q)
        _, h = self.gru(seq_x)  # (1, B, H)
        state_emb = h.squeeze(0).unsqueeze(1)  # (B, 1, H)
        cos_feat = torch.cos(taus.unsqueeze(-1) * self.pis.view(1, 1, -1))
        tau_emb = F.relu(self.cos_fc(cos_feat))  # (B, N_q, H)
        joint = state_emb * tau_emb
        return self.head(joint)  # (B, N_q, n_actions)


def train_gru_iqn(
    env: V2GEnv,
    seed: int = 0,
    train_seeds=(0, 1, 2),
    val_seeds=(100, 101),
    max_episodes: int = 1200,
    lr: float = 5e-4,
    hidden_dim: int = 128,
    gamma: float = 0.99,
    batch_size: int = 128,
    seq_len: int = 4,
    n_quant: int = 8,
    device: str = "cuda",
):
    """Imp-17b：循环隐状态隐式分位数网络 GRU-IQN + 平台期逃逸自适应收敛。"""
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    n_acts = len(_DISCRETE_U)
    q_net = _GRUIQNNet(OBS_DIM, n_acts, hidden_dim=hidden_dim).to(dev)
    t_net = _GRUIQNNet(OBS_DIM, n_acts, hidden_dim=hidden_dim).to(dev)
    t_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=lr)
    norm = RunningObsNorm(OBS_DIM)

    cap = 60000
    buf_s = np.zeros((cap, seq_len, OBS_DIM), dtype=np.float32)
    buf_ns = np.zeros((cap, seq_len, OBS_DIM), dtype=np.float32)
    buf_a = np.zeros((cap,), dtype=np.int64)
    buf_r = np.zeros((cap,), dtype=np.float32)
    buf_d = np.zeros((cap,), dtype=np.float32)
    ptr, size = 0, 0

    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=80, max_steps=max_episodes, eval_every=40,
        patience_1=3, patience_2=3, min_delta=1.2, max_escapes=2, maximize=True,
    ))
    taus_eval = torch.linspace(0.05, 0.50, n_quant, device=dev).unsqueeze(0)

    def _greedy_act(hist_buf, raw_obs):
        seq = torch.as_tensor(np.asarray(hist_buf)[None, ...], dtype=torch.float32, device=dev)
        with torch.no_grad():
            q_vals = q_net(seq, taus_eval).mean(dim=1).squeeze(0)
            a_idx = int(torch.argmax(q_vals).item())
        return _to_action_continuous(_DISCRETE_U[a_idx], raw_obs)

    class _SeqPolicyWrap:
        name = "gru_iqn"
        def __init__(self):
            self.hist = np.zeros((seq_len, OBS_DIM), dtype=np.float32)
        def act(self, raw_obs):
            n_o = norm.normalize(raw_obs)
            self.hist = np.roll(self.hist, -1, axis=0)
            self.hist[-1] = n_o
            return _greedy_act(self.hist, raw_obs)

    eval_wrap = _SeqPolicyWrap()

    def _eval_val_seq():
        tot = 0.0
        for vs in val_seeds:
            eval_wrap.hist.fill(0.0)
            o = env.reset(seed=int(vs))
            done = False
            while not done:
                o, r, done, info = env.step(eval_wrap.act(o))
                tot += info.get("true_reward", r)
        return tot / max(1, len(val_seeds))

    rewards_hist = []
    eps_floor = 0.04
    eps = 0.90
    step_cnt = 0

    for ep in range(1, max_episodes + 1):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4
        raw_obs = env.reset(seed=tr_seed)
        hist = np.zeros((seq_len, OBS_DIM), dtype=np.float32)
        done = False
        ep_true_rew = 0.0
        while not done:
            norm.update(raw_obs)
            hist = np.roll(hist, -1, axis=0)
            hist[-1] = norm.normalize(raw_obs)
            if rng.rand() < eps:
                a_idx = int(rng.randint(n_acts))
            else:
                seq_t = torch.as_tensor(hist[None, ...], dtype=torch.float32, device=dev)
                with torch.no_grad():
                    a_idx = int(torch.argmax(q_net(seq_t, taus_eval).mean(dim=1).squeeze(0)).item())
            nxt, r, done, info = env.step(_to_action_continuous(_DISCRETE_U[a_idx], raw_obs))
            nxt_hist = np.roll(hist, -1, axis=0)
            nxt_hist[-1] = norm.normalize(nxt)

            buf_s[ptr] = hist; buf_ns[ptr] = nxt_hist
            buf_a[ptr] = a_idx; buf_r[ptr] = float(r) * 0.05; buf_d[ptr] = float(done)
            ptr = (ptr + 1) % cap
            size = min(size + 1, cap)
            step_cnt += 1
            raw_obs = nxt
            ep_true_rew += info.get("true_reward", r)

            if size >= 512 and step_cnt % 2 == 0:
                idx = rng.randint(0, size, size=batch_size)
                sb = torch.as_tensor(buf_s[idx], device=dev)
                nsb = torch.as_tensor(buf_ns[idx], device=dev)
                ab = torch.as_tensor(buf_a[idx], device=dev)
                rb = torch.as_tensor(buf_r[idx], device=dev).unsqueeze(-1)
                db = torch.as_tensor(buf_d[idx], device=dev).unsqueeze(-1)

                tau = torch.rand((batch_size, n_quant), device=dev)
                tau_p = torch.rand((batch_size, n_quant), device=dev)
                q_all = q_net(sb, tau)
                q_curr = q_all.gather(2, ab.view(-1, 1, 1).expand(-1, n_quant, 1)).squeeze(-1)
                with torch.no_grad():
                    nxt_best = q_net(nsb, taus_eval.expand(batch_size, -1)).mean(dim=1).argmax(dim=-1)
                    qt_all = t_net(nsb, tau_p)
                    qt = qt_all.gather(2, nxt_best.view(-1, 1, 1).expand(-1, n_quant, 1)).squeeze(-1)
                    target = rb + gamma * (1.0 - db) * qt
                td = target.unsqueeze(1) - q_curr.unsqueeze(2)
                abs_td = torch.abs(td)
                huber = torch.where(abs_td <= 1.0, 0.5 * td ** 2, abs_td - 0.5)
                wt = torch.abs(tau.unsqueeze(2) - (td < 0).float())
                loss = (wt * huber).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), 2.0); opt.step()
                if step_cnt % 200 == 0:
                    t_net.load_state_dict(q_net.state_dict())

        eps = max(eps_floor, eps * 0.985)
        rewards_hist.append(ep_true_rew)
        if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
            val_sc = _eval_val_seq()
            snap = {k: v.detach().cpu().clone() for k, v in q_net.state_dict().items()}
            dec = mon.update(ep, val_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
            if dec.action == "escape":
                for g in opt.param_groups:
                    g["lr"] = max(2e-5, g["lr"] * 0.5)
                eps = max(eps, 0.22)  # 重新注入温和探索试探平台期逃逸
            elif dec.action == "stop":
                break

    if mon.best_state is not None:
        snap, m_b, m2_b, cnt_b = mon.best_state
        q_net.load_state_dict({k: v.to(dev) for k, v in snap.items()})
        norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
    eval_wrap.hist.fill(0.0)
    return eval_wrap, rewards_hist, mon.summary()


def train_ctde_mappo(
    env: V2GEnv,
    zone_buses=(6, 18, 30),
    episodes: int = 120,
    seed: int = 0,
    lr: float = 3e-4,
    device: str = "cuda",
):
    """Imp-18c：多站点（Bus 6/18/30）集中训练-分散执行多智能体 CTDE-MAPPO。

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


def train_rl_adaptive(
    algo_name: str,
    env: V2GEnv,
    hp_cfg: dict,
    seed: int = 0,
    train_seeds=(0, 1, 2),
    val_seeds=(100, 101),
    max_episodes: int = 1200,
    device: str = "cuda",
):
    """Method-A+B 统一自适平台期逃逸 + 多超参入口。"""
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    key = str(algo_name)
    if key == "Residual-MILP-PPO":
        return train_residual_milp_ppo(
            env, seed=seed, train_seeds=train_seeds, val_seeds=val_seeds,
            max_episodes=max_episodes,
            lr=float(hp_cfg.get("lr", 3e-4)),
            hidden_dim=int(hp_cfg.get("hidden_dim", 128)),
            gamma=float(hp_cfg.get("gamma", 0.99)),
            clip_eps=float(hp_cfg.get("clip_eps", 0.18)),
            ent_coef=float(hp_cfg.get("ent_coef", 0.015)),
            res_scale=float(hp_cfg.get("res_scale", 0.35)),
            device=device,
        )
    if key == "GRU-IQN":
        return train_gru_iqn(
            env, seed=seed, train_seeds=train_seeds, val_seeds=val_seeds,
            max_episodes=max_episodes,
            lr=float(hp_cfg.get("lr", 5e-4)),
            hidden_dim=int(hp_cfg.get("hidden_dim", 128)),
            gamma=float(hp_cfg.get("gamma", 0.99)),
            batch_size=int(hp_cfg.get("batch_size", 128)),
            device=device,
        )
    if key in ("Guided-TD3", "Guided-TD3 (Imp-20)"):
        return train_guided_td3_iql(
            env, seed=seed, train_seeds=train_seeds, val_seeds=val_seeds,
            n_demo_eps=int(hp_cfg.get("n_demo_eps", 12)),
            offline_updates=int(hp_cfg.get("offline_updates", 240)),
            max_episodes=max_episodes,
            lr=float(hp_cfg.get("lr", 3e-4)),
            hidden_dim=int(hp_cfg.get("hidden_dim", 192)),
            gamma=float(hp_cfg.get("gamma", 0.99)),
            batch_size=int(hp_cfg.get("batch_size", 128)),
            lam_bc=float(hp_cfg.get("lam_bc", 2.5)),
            bc_decay=float(hp_cfg.get("bc_decay", 0.992)),
            expl_std=float(hp_cfg.get("expl_std", 0.12)),
            device=device,
        )
    if key in ("Reserve-Guided-TD3", "Reserve-Guided-TD3 (Imp-26b)"):
        return train_reserve_guided_td3(
            env, seed=seed, train_seeds=train_seeds, val_seeds=val_seeds,
            n_demo_eps=int(hp_cfg.get("n_demo_eps", 12)),
            offline_updates=int(hp_cfg.get("offline_updates", 260)),
            max_episodes=max_episodes,
            lr=float(hp_cfg.get("lr", 3e-4)),
            hidden_dim=int(hp_cfg.get("hidden_dim", 192)),
            gamma=float(hp_cfg.get("gamma", 0.99)),
            batch_size=int(hp_cfg.get("batch_size", 256)),
            lam_bc=float(hp_cfg.get("lam_bc", 2.0)),
            bc_decay=float(hp_cfg.get("bc_decay", 0.990)),
            expl_std=float(hp_cfg.get("expl_std", 0.12)),
            use_agc_memory=bool(hp_cfg.get("use_agc_memory", False)),
            device=device,
        )
    if key in ("Reserve-Guided-TD3-AGC", "Reserve-Guided-TD3-AGC (Imp-27b)"):
        return train_reserve_guided_td3(
            env, seed=seed, train_seeds=train_seeds, val_seeds=val_seeds,
            n_demo_eps=int(hp_cfg.get("n_demo_eps", 12)),
            offline_updates=int(hp_cfg.get("offline_updates", 260)),
            max_episodes=max_episodes,
            lr=float(hp_cfg.get("lr", 3e-4)),
            hidden_dim=int(hp_cfg.get("hidden_dim", 256)),
            gamma=float(hp_cfg.get("gamma", 0.99)),
            batch_size=int(hp_cfg.get("batch_size", 256)),
            lam_bc=float(hp_cfg.get("lam_bc", 2.5)),
            bc_decay=float(hp_cfg.get("bc_decay", 0.990)),
            expl_std=float(hp_cfg.get("expl_std", 0.11)),
            use_agc_memory=True,
            device=device,
        )

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    lr = float(hp_cfg.get("lr", 3e-4))
    hidden_dim = int(hp_cfg.get("hidden_dim", 128))
    gamma = float(hp_cfg.get("gamma", 0.99))
    batch_size = int(hp_cfg.get("batch_size", 256))
    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=120, max_steps=max_episodes, eval_every=40,
        patience_1=3, patience_2=3, min_delta=1.2, max_escapes=2, maximize=True,
    ))
    rewards_hist = []

    if key in ("SAC-Full", "ShieldedWarmSAC (Imp-6)"):
        is_imp6 = key == "ShieldedWarmSAC (Imp-6)"
        act_fn_map = _shielded_to_action if is_imp6 else _to_action_continuous
        agent = SACAgent(
            obs_dim=OBS_DIM, act_dim=3,
            risk_weight=float(hp_cfg.get("risk_weight", 0.30 if is_imp6 else 0.25)),
            reward_scale=float(hp_cfg.get("reward_scale", 0.05)),
            seed=seed,
            fixed_alpha=float(hp_cfg.get("alpha", 0.10)),
            lr=lr, device=dev,
        )
        buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
        norm = RunningObsNorm(OBS_DIM)
        if is_imp6:
            teacher = MPCPolicy(env.day)
            for w_ep in range(12):
                ro = env.reset(seed=int(train_seeds[w_ep % len(train_seeds)]))
                d = False
                while not d:
                    norm.update(ro)
                    a = teacher.act(ro)
                    nx, r, d, inf = env.step(a)
                    buf.add(norm.normalize(ro), _action_to_u(a, ro), r, norm.normalize(nx), d, inf["aging_cost"])
                    ro = nx
            for _ in range(80):
                agent.update(buf.sample(batch_size), lam=0.0)
        step_total = 0
        def _det(ro):
            return act_fn_map(agent.act(norm.normalize(ro), deterministic=True), ro)
        for ep in range(1, max_episodes + 1):
            ro = env.reset(seed=int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4)
            d, ep_true, ep_cost = False, 0.0, 0.0
            while not d:
                norm.update(ro)
                no = norm.normalize(ro)
                u = agent.act(no, deterministic=False)
                nx, r, d, inf = env.step(act_fn_map(u, ro))
                buf.add(no, u, r, norm.normalize(nx), d, inf["aging_cost"])
                step_total += 1
                if len(buf) >= max(400, batch_size) and step_total % 2 == 0:
                    agent.update(buf.sample(batch_size), lam=agent.lam)
                ro = nx
                ep_true += inf.get("true_reward", r)
                ep_cost += inf["aging_cost"]
            agent.update_lambda(ep_cost, float(hp_cfg.get("aging_budget", 200.0)), lr=0.02)
            rewards_hist.append(ep_true)
            if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
                v_sc = _eval_rl_val(env, _det, val_seeds)
                snap = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}
                dec = mon.update(ep, v_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
                if dec.action == "escape":
                    for opt in (agent.policy_opt, agent.critic1_opt, agent.critic2_opt):
                        for g in opt.param_groups:
                            g["lr"] = max(2e-5, g["lr"] * 0.5)
                    if agent.fixed_alpha is not None:
                        agent.fixed_alpha = min(0.25, agent.fixed_alpha * 1.4)
                elif dec.action == "stop":
                    break
        if mon.best_state is not None:
            snap, m_b, m2_b, cnt_b = mon.best_state
            agent.policy.load_state_dict({k: v.to(dev) for k, v in snap.items()})
            norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
        return ActorPolicyWrapper("sac_adaptive", _det), rewards_hist, mon.summary()

    if key == "PPO":
        clip_eps = float(hp_cfg.get("clip_eps", 0.20))
        ent_c = float(hp_cfg.get("ent_coef", 0.01))
        ac = PPOActorCritic(OBS_DIM, 3, hidden=hidden_dim).to(dev)
        opt = torch.optim.Adam(ac.parameters(), lr=lr)
        norm = RunningObsNorm(OBS_DIM)
        def _det(ro):
            st = torch.as_tensor(norm.normalize(ro), dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                u = torch.tanh(ac.mu(ac.pi_net(st))).cpu().numpy().ravel()
            return _to_action_continuous(u, ro)
        bs, ba, blp, badv, bret = [], [], [], [], []
        for ep in range(1, max_episodes + 1):
            ro = env.reset(seed=int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4)
            d, ep_s, ep_a, ep_lp, ep_r, ep_v, ep_true = False, [], [], [], [], [], 0.0
            while not d:
                norm.update(ro)
                no = norm.normalize(ro)
                st = torch.as_tensor(no, dtype=torch.float32, device=dev).unsqueeze(0)
                with torch.no_grad():
                    dist = ac.get_dist(st)
                    u = torch.clamp(dist.sample(), -1.0, 1.0)
                    lp = dist.log_prob(u).sum(-1)
                    v = ac.value(st)
                u_np = u.squeeze(0).cpu().numpy()
                nx, r, d, inf = env.step(_to_action_continuous(u_np, ro))
                ep_s.append(no); ep_a.append(u_np); ep_lp.append(float(lp.item()))
                ep_r.append(float(r)); ep_v.append(float(v.item()))
                ro = nx; ep_true += inf.get("true_reward", r)
            rewards_hist.append(ep_true)
            adv = np.zeros(len(ep_r), dtype=np.float32); ret = np.zeros(len(ep_r), dtype=np.float32)
            gae, nv = 0.0, 0.0
            for t in reversed(range(len(ep_r))):
                delta = ep_r[t] + gamma * nv - ep_v[t]
                gae = delta + gamma * 0.95 * gae
                adv[t] = gae; ret[t] = gae + ep_v[t]; nv = ep_v[t]
            bs.extend(ep_s); ba.extend(ep_a); blp.extend(ep_lp)
            badv.extend(adv.tolist()); bret.extend(ret.tolist())
            if ep % 4 == 0:
                ts = torch.as_tensor(np.asarray(bs), dtype=torch.float32, device=dev)
                ta = torch.as_tensor(np.asarray(ba), dtype=torch.float32, device=dev)
                tlp = torch.as_tensor(np.asarray(blp), dtype=torch.float32, device=dev)
                tadv = torch.as_tensor(np.asarray(badv), dtype=torch.float32, device=dev)
                tret = torch.as_tensor(np.asarray(bret), dtype=torch.float32, device=dev)
                tadv = (tadv - tadv.mean()) / (tadv.std() + 1e-6)
                for _ in range(4):
                    idx = rng.permutation(len(ts))
                    for si in range(0, len(ts), 128):
                        mb = idx[si:si + 128]
                        dist = ac.get_dist(ts[mb])
                        nlp = dist.log_prob(ta[mb]).sum(-1)
                        rat = torch.exp(nlp - tlp[mb])
                        pi_l = -torch.min(rat * tadv[mb], torch.clamp(rat, 1 - clip_eps, 1 + clip_eps) * tadv[mb]).mean() - ent_c * dist.entropy().mean()
                        v_l = F.mse_loss(ac.value(ts[mb]), tret[mb])
                        loss = pi_l + 0.5 * v_l
                        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 1.0); opt.step()
                bs.clear(); ba.clear(); blp.clear(); badv.clear(); bret.clear()
            if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
                v_sc = _eval_rl_val(env, _det, val_seeds)
                snap = {k: v.detach().cpu().clone() for k, v in ac.state_dict().items()}
                dec = mon.update(ep, v_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
                if dec.action == "escape":
                    for g in opt.param_groups:
                        g["lr"] = max(2e-5, g["lr"] * 0.5)
                    ent_c = min(0.05, ent_c * 1.5)
                elif dec.action == "stop":
                    break
        if mon.best_state is not None:
            snap, m_b, m2_b, cnt_b = mon.best_state
            ac.load_state_dict({k: v.to(dev) for k, v in snap.items()})
            norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
        return ActorPolicyWrapper("ppo_adaptive", _det), rewards_hist, mon.summary()

    if key == "TD3":
        actor = DetActor(OBS_DIM, 3, hidden=hidden_dim).to(dev)
        actor_tgt = DetActor(OBS_DIM, 3, hidden=hidden_dim).to(dev)
        actor_tgt.load_state_dict(actor.state_dict())
        q1 = DetCritic(OBS_DIM, 3, hidden=hidden_dim).to(dev)
        q2 = DetCritic(OBS_DIM, 3, hidden=hidden_dim).to(dev)
        q1_t = DetCritic(OBS_DIM, 3, hidden=hidden_dim).to(dev)
        q2_t = DetCritic(OBS_DIM, 3, hidden=hidden_dim).to(dev)
        q1_t.load_state_dict(q1.state_dict()); q2_t.load_state_dict(q2.state_dict())
        opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
        opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr)
        buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
        norm = RunningObsNorm(OBS_DIM)
        expl_std = float(hp_cfg.get("expl_std", 0.14))
        step_cnt = 0
        def _det(ro):
            ot = torch.as_tensor(norm.normalize(ro), dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                return _to_action_continuous(actor(ot).cpu().numpy().ravel(), ro)
        for ep in range(1, max_episodes + 1):
            ro = env.reset(seed=int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4)
            d, ep_true = False, 0.0
            while not d:
                norm.update(ro)
                no = norm.normalize(ro)
                if len(buf) < 400:
                    u = rng.uniform(-1.0, 1.0, size=3)
                else:
                    ot = torch.as_tensor(no, dtype=torch.float32, device=dev).unsqueeze(0)
                    with torch.no_grad():
                        u = np.clip(actor(ot).cpu().numpy().ravel() + rng.normal(0.0, expl_std, size=3), -1.0, 1.0)
                nx, r, d, inf = env.step(_to_action_continuous(u, ro))
                buf.add(no, u, r, norm.normalize(nx), d, inf["aging_cost"])
                step_cnt += 1; ro = nx; ep_true += inf.get("true_reward", r)
                if len(buf) >= max(400, batch_size) and step_cnt % 2 == 0:
                    s_b, a_b, r_b, ns_b, d_b, _ = buf.sample(batch_size)
                    s_t = torch.as_tensor(s_b, device=dev); a_t = torch.as_tensor(a_b, device=dev)
                    r_t = torch.as_tensor(r_b, device=dev) * 0.05
                    ns_t = torch.as_tensor(ns_b, device=dev); d_t = torch.as_tensor(d_b, device=dev)
                    with torch.no_grad():
                        noise = torch.clamp(torch.randn_like(a_t) * 0.15, -0.35, 0.35)
                        na = torch.clamp(actor_tgt(ns_t) + noise, -1.0, 1.0)
                        tgt = r_t + gamma * (1.0 - d_t) * torch.min(q1_t(ns_t, na), q2_t(ns_t, na))
                    loss_q = F.mse_loss(q1(s_t, a_t), tgt) + F.mse_loss(q2(s_t, a_t), tgt)
                    opt_q.zero_grad(); loss_q.backward(); opt_q.step()
                    if step_cnt % 4 == 0:
                        loss_a = -q1(s_t, actor(s_t)).mean()
                        opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                        with torch.no_grad():
                            for tp, p in zip(actor_tgt.parameters(), actor.parameters()): tp.mul_(0.995).add_(0.005 * p)
                            for tp, p in zip(q1_t.parameters(), q1.parameters()): tp.mul_(0.995).add_(0.005 * p)
                            for tp, p in zip(q2_t.parameters(), q2.parameters()): tp.mul_(0.995).add_(0.005 * p)
            rewards_hist.append(ep_true)
            if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
                v_sc = _eval_rl_val(env, _det, val_seeds)
                snap = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                dec = mon.update(ep, v_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
                if dec.action == "escape":
                    for opt in (opt_a, opt_q):
                        for g in opt.param_groups: g["lr"] = max(2e-5, g["lr"] * 0.5)
                    expl_std = min(0.30, expl_std * 1.5)
                elif dec.action == "stop":
                    break
        if mon.best_state is not None:
            snap, m_b, m2_b, cnt_b = mon.best_state
            actor.load_state_dict({k: v.to(dev) for k, v in snap.items()})
            norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
        return ActorPolicyWrapper("td3_adaptive", _det), rewards_hist, mon.summary()

    # QR-DQN 默认适配分支
    n_acts = len(_DISCRETE_U)
    n_quant = int(hp_cfg.get("n_quant", 16))
    q_net = QRDQNNet(OBS_DIM, n_acts, n_quant=n_quant, hidden=hidden_dim).to(dev)
    t_net = QRDQNNet(OBS_DIM, n_acts, n_quant=n_quant, hidden=hidden_dim).to(dev)
    t_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=lr)
    taus = torch.linspace(0.5 / n_quant, 1.0 - 0.5 / n_quant, n_quant, device=dev)
    norm = RunningObsNorm(OBS_DIM)
    cap = 150000
    s_buf = np.zeros((cap, OBS_DIM), dtype=np.float32)
    a_buf = np.zeros(cap, dtype=np.int64)
    r_buf = np.zeros(cap, dtype=np.float32)
    ns_buf = np.zeros((cap, OBS_DIM), dtype=np.float32)
    d_buf = np.zeros(cap, dtype=np.float32)
    pos, size, eps, step_cnt = 0, 0, 0.80, 0
    def _det(ro):
        ot = torch.as_tensor(norm.normalize(ro), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            return _to_action_continuous(_DISCRETE_U[int(q_net(ot).mean(dim=-1).argmax(dim=-1).item())], ro)
    for ep in range(1, max_episodes + 1):
        ro = env.reset(seed=int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4)
        d, ep_true = False, 0.0
        while not d:
            norm.update(ro)
            no = norm.normalize(ro)
            if rng.rand() < eps:
                a_idx = int(rng.randint(n_acts))
            else:
                ot = torch.as_tensor(no, dtype=torch.float32, device=dev).unsqueeze(0)
                with torch.no_grad():
                    a_idx = int(q_net(ot).mean(dim=-1).argmax(dim=-1).item())
            nx, r, d, inf = env.step(_to_action_continuous(_DISCRETE_U[a_idx], ro))
            s_buf[pos] = no; a_buf[pos] = a_idx; r_buf[pos] = r; ns_buf[pos] = norm.normalize(nx); d_buf[pos] = float(d)
            pos = (pos + 1) % cap; size = min(size + 1, cap); step_cnt += 1
            ro = nx; ep_true += inf.get("true_reward", r)
            if size >= max(400, batch_size) and step_cnt % 2 == 0:
                idx = rng.randint(0, size, size=batch_size)
                bs = torch.as_tensor(s_buf[idx], device=dev); ba = torch.as_tensor(a_buf[idx], device=dev)
                br = torch.as_tensor(r_buf[idx], device=dev) * 0.05; bns = torch.as_tensor(ns_buf[idx], device=dev)
                bd = torch.as_tensor(d_buf[idx], device=dev)
                with torch.no_grad():
                    next_q = t_net(bns)
                    best_a = next_q.mean(dim=-1).argmax(dim=-1)
                    nq_best = next_q[torch.arange(batch_size, device=dev), best_a]
                    tgt = br.unsqueeze(1) + gamma * (1.0 - bd).unsqueeze(1) * nq_best
                pred = q_net(bs)[torch.arange(batch_size, device=dev), ba]
                diff = tgt.unsqueeze(1) - pred.unsqueeze(2)
                abs_d = diff.abs()
                huber = torch.where(abs_d <= 1.0, 0.5 * diff.pow(2), abs_d - 0.5)
                wt = (taus.view(1, -1, 1) - (diff.detach() < 0).float()).abs()
                loss = (wt * huber).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if step_cnt % 200 == 0:
                    t_net.load_state_dict(q_net.state_dict())
        eps = max(0.04, eps * 0.985)
        rewards_hist.append(ep_true)
        if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
            v_sc = _eval_rl_val(env, _det, val_seeds)
            snap = {k: v.detach().cpu().clone() for k, v in q_net.state_dict().items()}
            dec = mon.update(ep, v_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
            if dec.action == "escape":
                for g in opt.param_groups:
                    g["lr"] = max(2e-5, g["lr"] * 0.5)
                eps = max(eps, 0.22)
            elif dec.action == "stop":
                break
    if mon.best_state is not None:
        snap, m_b, m2_b, cnt_b = mon.best_state
        q_net.load_state_dict({k: v.to(dev) for k, v in snap.items()})
        norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
    return ActorPolicyWrapper("qrdqn_adaptive", _det), rewards_hist, mon.summary()


def train_guided_td3_iql(
    env: V2GEnv,
    seed: int = 0,
    train_seeds=(0, 1, 2),
    val_seeds=(100, 101),
    n_demo_eps: int = 12,
    offline_updates: int = 240,
    max_episodes: int = 960,
    lr: float = 3e-4,
    hidden_dim: int = 192,
    gamma: float = 0.99,
    batch_size: int = 128,
    lam_bc: float = 2.5,
    bc_decay: float = 0.992,
    expl_std: float = 0.12,
    device: str = "cuda",
):
    """Imp-20：Offline-to-Online MILP 引导保守强化学习（TD3+BC 离线预热 + 平台期逃逸在线精调）。

    把 ``Rolling-MILP`` 的低方差零缺口安全性与 ``TD3`` 的高收益探索上限融合为一：
    1. 用 ``RollingMILPPolicy`` 在训练种子生成无缺口高质量轨迹与微扰负样本填入离线池；
    2. 离线阶段执行 TD3+BC 更新（归一 Q 最大化 + 行为克隆锚定），直接从 MILP 安全基线起步；
    3. 在线阶段采用 50/50 混合回放 + 指数衰减 BC 正则 + ``PlateauEscapeMonitor`` 平台期逃逸，
       在保留稳定性的同时突破预测时域局部最优并严控 ``CVaR`` 尾部波动。
    """
    from .solvers import RollingMILPPolicy
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    actor = DetActor(OBS_DIM, hidden=hidden_dim).to(dev)
    actor_tgt = DetActor(OBS_DIM, hidden=hidden_dim).to(dev)
    actor_tgt.load_state_dict(actor.state_dict())
    q1 = DetCritic(OBS_DIM, hidden=hidden_dim).to(dev)
    q2 = DetCritic(OBS_DIM, hidden=hidden_dim).to(dev)
    q1_t = DetCritic(OBS_DIM, hidden=hidden_dim).to(dev)
    q2_t = DetCritic(OBS_DIM, hidden=hidden_dim).to(dev)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr)
    norm = RunningObsNorm(OBS_DIM)

    cap_off, cap_on = 30000, 120000
    off_s = np.zeros((cap_off, OBS_DIM), dtype=np.float32)
    off_a = np.zeros((cap_off, 3), dtype=np.float32)
    off_r = np.zeros(cap_off, dtype=np.float32)
    off_ns = np.zeros((cap_off, OBS_DIM), dtype=np.float32)
    off_d = np.zeros(cap_off, dtype=np.float32)
    n_off = 0

    # 1. 收集离线 Rolling-MILP 示范轨迹（先遍历更新归一化统计量）
    milp_pol = RollingMILPPolicy(env.day, horizon=12, params=env.params, aging=env.aging)
    raw_trajs = []
    for ep in range(max(4, int(n_demo_eps))):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4
        ro = env.reset(seed=tr_seed)
        done = False
        while not done:
            norm.update(ro)
            if ep % 3 == 2:
                base_u = _action_to_u(milp_pol.act(ro), ro)
                u = np.clip(base_u + rng.normal(0.0, 0.08, size=3), -1.0, 1.0).astype(np.float32)
                act = _to_action_continuous(u, ro)
            else:
                act = milp_pol.act(ro)
                u = _action_to_u(act, ro)
            nx, r, done, _ = env.step(act)
            norm.update(nx)
            raw_trajs.append((ro.copy(), u.copy(), float(r), nx.copy(), float(done)))
            ro = nx
    for ro, u, r, nx, dn in raw_trajs[:cap_off]:
        off_s[n_off] = norm.normalize(ro)
        off_a[n_off] = u
        off_r[n_off] = r
        off_ns[n_off] = norm.normalize(nx)
        off_d[n_off] = dn
        n_off += 1

    # 2. 离线 TD3+BC 预热
    for step_off in range(max(40, int(offline_updates))):
        idx = rng.randint(0, n_off, size=min(batch_size, n_off))
        s_t = torch.as_tensor(off_s[idx], device=dev)
        a_t = torch.as_tensor(off_a[idx], device=dev)
        r_t = torch.as_tensor(off_r[idx], device=dev) * 0.05
        ns_t = torch.as_tensor(off_ns[idx], device=dev)
        d_t = torch.as_tensor(off_d[idx], device=dev)
        with torch.no_grad():
            noise = torch.clamp(torch.randn_like(a_t) * 0.15, -0.3, 0.3)
            na = torch.clamp(actor_tgt(ns_t) + noise, -1.0, 1.0)
            tgt = r_t + gamma * (1.0 - d_t) * torch.min(q1_t(ns_t, na), q2_t(ns_t, na))
        loss_q = F.mse_loss(q1(s_t, a_t), tgt) + F.mse_loss(q2(s_t, a_t), tgt)
        opt_q.zero_grad(); loss_q.backward(); opt_q.step()
        if step_off % 2 == 0:
            pi_s = actor(s_t)
            q_val = q1(s_t, pi_s)
            lmbda = 1.0 / (q_val.abs().mean().detach() + 1e-3)
            loss_a = -lmbda * q_val.mean() + lam_bc * F.mse_loss(pi_s, a_t)
            opt_a.zero_grad(); loss_a.backward(); opt_a.step()
            with torch.no_grad():
                for tp, p in zip(actor_tgt.parameters(), actor.parameters()): tp.mul_(0.99).add_(0.01 * p)
                for tp, p in zip(q1_t.parameters(), q1.parameters()): tp.mul_(0.99).add_(0.01 * p)
                for tp, p in zip(q2_t.parameters(), q2.parameters()): tp.mul_(0.99).add_(0.01 * p)

    on_s = np.zeros((cap_on, OBS_DIM), dtype=np.float32)
    on_a = np.zeros((cap_on, 3), dtype=np.float32)
    on_r = np.zeros(cap_on, dtype=np.float32)
    on_ns = np.zeros((cap_on, OBS_DIM), dtype=np.float32)
    on_d = np.zeros(cap_on, dtype=np.float32)
    pos, on_size, step_cnt = 0, 0, 0

    def _det(ro):
        ot = torch.as_tensor(norm.normalize(ro), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            return _to_action_continuous(np.clip(actor(ot).cpu().numpy().ravel(), -1.0, 1.0), ro)

    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=80, max_steps=max_episodes, eval_every=40,
        patience_1=3, patience_2=3, min_delta=1.2, max_escapes=2, maximize=True,
    ))
    snap0 = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    mon.update(0, _eval_rl_val(env, _det, val_seeds), state=(snap0, norm.mean.copy(), norm.m2.copy(), norm.count))

    rewards_hist = []
    cur_expl = float(expl_std)
    for ep in range(1, max_episodes + 1):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4
        ro = env.reset(seed=tr_seed)
        done, ep_true = False, 0.0
        cur_bc = max(0.05, lam_bc * (bc_decay ** ep))
        while not done:
            norm.update(ro)
            no = norm.normalize(ro)
            ot = torch.as_tensor(no, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                u = np.clip(actor(ot).cpu().numpy().ravel() + rng.normal(0.0, cur_expl, size=3), -1.0, 1.0)
            nx, r, done, inf = env.step(_to_action_continuous(u, ro))
            on_s[pos] = no; on_a[pos] = u; on_r[pos] = r; on_ns[pos] = norm.normalize(nx); on_d[pos] = float(done)
            pos = (pos + 1) % cap_on; on_size = min(on_size + 1, cap_on); step_cnt += 1
            ro = nx; ep_true += inf.get("true_reward", r)

            if on_size >= batch_size and step_cnt % 2 == 0:
                half = batch_size // 2
                idx_on = rng.randint(0, on_size, size=half)
                idx_off = rng.randint(0, n_off, size=batch_size - half)
                s_t = torch.as_tensor(np.concatenate([on_s[idx_on], off_s[idx_off]], axis=0), device=dev)
                a_t = torch.as_tensor(np.concatenate([on_a[idx_on], off_a[idx_off]], axis=0), device=dev)
                r_t = torch.as_tensor(np.concatenate([on_r[idx_on], off_r[idx_off]], axis=0), device=dev) * 0.05
                ns_t = torch.as_tensor(np.concatenate([on_ns[idx_on], off_ns[idx_off]], axis=0), device=dev)
                d_t = torch.as_tensor(np.concatenate([on_d[idx_on], off_d[idx_off]], axis=0), device=dev)

                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(a_t) * 0.15, -0.3, 0.3)
                    na = torch.clamp(actor_tgt(ns_t) + noise, -1.0, 1.0)
                    tgt = r_t + gamma * (1.0 - d_t) * torch.min(q1_t(ns_t, na), q2_t(ns_t, na))
                loss_q = F.mse_loss(q1(s_t, a_t), tgt) + F.mse_loss(q2(s_t, a_t), tgt)
                opt_q.zero_grad(); loss_q.backward(); opt_q.step()
                if step_cnt % 4 == 0:
                    pi_s = actor(s_t)
                    q_val = q1(s_t, pi_s)
                    lmbda = 1.0 / (q_val.abs().mean().detach() + 1e-3)
                    # 保守混合：在离线锚定子批保留适度 BC 锚定，防在线失控过冲
                    off_pi = pi_s[half:]
                    off_act = a_t[half:]
                    loss_a = -lmbda * q_val.mean() + cur_bc * F.mse_loss(off_pi, off_act)
                    opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                    with torch.no_grad():
                        for tp, p in zip(actor_tgt.parameters(), actor.parameters()): tp.mul_(0.995).add_(0.005 * p)
                        for tp, p in zip(q1_t.parameters(), q1.parameters()): tp.mul_(0.995).add_(0.005 * p)
                        for tp, p in zip(q2_t.parameters(), q2.parameters()): tp.mul_(0.995).add_(0.005 * p)
        rewards_hist.append(ep_true)
        if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
            v_sc = _eval_rl_val(env, _det, val_seeds)
            snap = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            dec = mon.update(ep, v_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
            if dec.action == "escape":
                for opt in (opt_a, opt_q):
                    for g in opt.param_groups:
                        g["lr"] = max(2e-5, g["lr"] * 0.5)
                cur_expl = min(0.24, cur_expl * 1.4)
            elif dec.action == "stop":
                break
    if mon.best_state is not None:
        snap, m_b, m2_b, cnt_b = mon.best_state
        actor.load_state_dict({k: v.to(dev) for k, v in snap.items()})
        norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
    return ActorPolicyWrapper("guided_td3_iql", _det), rewards_hist, mon.summary()


def train_reserve_guided_td3(
    env: V2GEnv,
    seed: int = 0,
    train_seeds=(0, 1, 2),
    val_seeds=(100, 101),
    n_demo_eps: int = 12,
    offline_updates: int = 260,
    max_episodes: int = 960,
    lr: float = 3e-4,
    hidden_dim: int = 192,
    gamma: float = 0.99,
    batch_size: int = 256,
    lam_bc: float = 2.0,
    bc_decay: float = 0.990,
    expl_std: float = 0.12,
    use_agc_memory: bool = False,
    device: str = "cuda",
):
    """Imp-26b / Imp-27b：ReserveMaxMILP 强示范 + 软优势门控 TD3+BC（可选 4 步因果 AGC 记忆）。

    1. 当 ``use_agc_memory=False`` 时（Imp-26b），使用 ``ReserveMaxMILPPolicy`` 在 22 维基础观测上训练；
    2. 当 ``use_agc_memory=True`` 时（Imp-27b），在内部为 Actor/Critic 拼接 4 步实测 AGC 记忆与
       ``CausalAGCPredictor`` 外推 ``a_hat_k``（共 27 维纯因果特征），并以 ``CausalAGCReserveMaxMILPPolicy``
       生成离线强示范，严守外部 22 维 ``OBS_DIM`` 契约同时逼近物理极限。
    """
    import math
    from .model import STEPS_PER_DAY
    from .solvers import CausalAGCPredictor, CausalAGCReserveMaxMILPPolicy, ReserveMaxMILPPolicy, RollingMILPPolicy
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    in_dim = OBS_DIM + (5 if use_agc_memory else 0)
    actor = DetActor(in_dim, hidden=hidden_dim).to(dev)
    actor_tgt = DetActor(in_dim, hidden=hidden_dim).to(dev)
    actor_tgt.load_state_dict(actor.state_dict())
    q1 = DetCritic(in_dim, hidden=hidden_dim).to(dev)
    q2 = DetCritic(in_dim, hidden=hidden_dim).to(dev)
    q1_t = DetCritic(in_dim, hidden=hidden_dim).to(dev)
    q2_t = DetCritic(in_dim, hidden=hidden_dim).to(dev)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr)
    norm = RunningObsNorm(OBS_DIM)

    class _CausalAugment:
        def __init__(self):
            self.pred = CausalAGCPredictor(order=4, ridge=1e-2)
            self.last_k = 999

        def encode(self, raw_obs, norm_obs: np.ndarray) -> np.ndarray:
            if not use_agc_memory:
                return norm_obs
            ang = math.atan2(float(raw_obs[ObsIndex.TIME_SIN]), float(raw_obs[ObsIndex.TIME_COS])) % (2.0 * math.pi)
            step_k = int(round(ang * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
            if step_k <= self.last_k:
                self.pred.reset()
            if step_k > 0:
                self.pred.observe(float(raw_obs[ObsIndex.AGC]))
            self.last_k = step_k
            win = self.pred.recent_window(4)
            a_hat = np.array([self.pred.predict_one()], dtype=np.float32)
            return np.concatenate([norm_obs, win, a_hat]).astype(np.float32)

    aug_tr = _CausalAugment()
    aug_eval = _CausalAugment()

    cap_off, cap_on = 30000, 120000
    off_s = np.zeros((cap_off, in_dim), dtype=np.float32)
    off_a = np.zeros((cap_off, 3), dtype=np.float32)
    off_r = np.zeros(cap_off, dtype=np.float32)
    off_ns = np.zeros((cap_off, in_dim), dtype=np.float32)
    off_d = np.zeros(cap_off, dtype=np.float32)
    n_off = 0

    pol_rm = (
        CausalAGCReserveMaxMILPPolicy(env.day, horizon=10, overcharge_penalty=0.30, buf_kwh=10.0, gate_gap_kwh=5.0, params=env.params, aging=env.aging)
        if use_agc_memory
        else ReserveMaxMILPPolicy(env.day, horizon=10, overcharge_penalty=0.30, buf_kwh=10.0, gate_gap_kwh=5.0, params=env.params, aging=env.aging)
    )
    pol_r8 = RollingMILPPolicy(env.day, horizon=8, params=env.params, aging=env.aging)
    raw_trajs = []
    for ep in range(max(4, int(n_demo_eps))):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4
        ro = env.reset(seed=tr_seed)
        use_static_tube = bool(getattr(env, "robust_tube", False)) and not bool(getattr(env, "dynamic_tube", False))
        teacher = pol_rm if (not use_static_tube or ep % 2 == 0) else pol_r8
        done = False
        while not done:
            norm.update(ro)
            if ep % 3 == 2:
                base_u = _action_to_u(teacher.act(ro), ro)
                u = np.clip(base_u + rng.normal(0.0, 0.06, size=3), -1.0, 1.0).astype(np.float32)
                act = _to_action_continuous(u, ro)
            else:
                act = teacher.act(ro)
                u = _action_to_u(act, ro)
            nx, r, done, _ = env.step(act)
            norm.update(nx)
            raw_trajs.append((ro.copy(), u.copy(), float(r), nx.copy(), float(done)))
            ro = nx
    aug_demo = _CausalAugment()
    for ro, u, r, nx, dn in raw_trajs[:cap_off]:
        off_s[n_off] = aug_demo.encode(ro, norm.normalize(ro))
        off_a[n_off] = u
        off_r[n_off] = r
        off_ns[n_off] = aug_demo.encode(nx, norm.normalize(nx)) if not dn else aug_demo.encode(ro, norm.normalize(nx))
        off_d[n_off] = dn
        n_off += 1

    for step_off in range(max(40, int(offline_updates))):
        idx = rng.randint(0, n_off, size=min(batch_size, n_off))
        s_t = torch.as_tensor(off_s[idx], device=dev)
        a_t = torch.as_tensor(off_a[idx], device=dev)
        r_t = torch.as_tensor(off_r[idx], device=dev) * 0.05
        ns_t = torch.as_tensor(off_ns[idx], device=dev)
        d_t = torch.as_tensor(off_d[idx], device=dev)
        with torch.no_grad():
            noise = torch.clamp(torch.randn_like(a_t) * 0.12, -0.25, 0.25)
            na = torch.clamp(actor_tgt(ns_t) + noise, -1.0, 1.0)
            tgt = r_t + gamma * (1.0 - d_t) * torch.min(q1_t(ns_t, na), q2_t(ns_t, na))
        loss_q = F.mse_loss(q1(s_t, a_t), tgt) + F.mse_loss(q2(s_t, a_t), tgt)
        opt_q.zero_grad(); loss_q.backward(); opt_q.step()
        if step_off % 2 == 0:
            pi_s = actor(s_t)
            q_val = q1(s_t, pi_s)
            lmbda = 1.0 / (q_val.abs().mean().detach() + 1e-3)
            loss_a = -lmbda * q_val.mean() + lam_bc * F.mse_loss(pi_s, a_t)
            opt_a.zero_grad(); loss_a.backward(); opt_a.step()
            with torch.no_grad():
                for tp, p in zip(actor_tgt.parameters(), actor.parameters()): tp.mul_(0.99).add_(0.01 * p)
                for tp, p in zip(q1_t.parameters(), q1.parameters()): tp.mul_(0.99).add_(0.01 * p)
                for tp, p in zip(q2_t.parameters(), q2.parameters()): tp.mul_(0.99).add_(0.01 * p)

    on_s = np.zeros((cap_on, in_dim), dtype=np.float32)
    on_a = np.zeros((cap_on, 3), dtype=np.float32)
    on_r = np.zeros(cap_on, dtype=np.float32)
    on_ns = np.zeros((cap_on, in_dim), dtype=np.float32)
    on_d = np.zeros(cap_on, dtype=np.float32)
    pos, on_size, step_cnt = 0, 0, 0

    def _det(ro):
        feat = aug_eval.encode(ro, norm.normalize(ro))
        ot = torch.as_tensor(feat, dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            return _to_action_continuous(np.clip(actor(ot).cpu().numpy().ravel(), -1.0, 1.0), ro)

    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=100, max_steps=max_episodes, eval_every=40,
        patience_1=3, patience_2=3, min_delta=1.0, max_escapes=2, maximize=True,
    ))
    snap0 = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    mon.update(0, _eval_rl_val(env, _det, val_seeds), state=(snap0, norm.mean.copy(), norm.m2.copy(), norm.count))

    rewards_hist = []
    cur_expl = float(expl_std)
    for ep in range(1, max_episodes + 1):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 4
        ro = env.reset(seed=tr_seed)
        done, ep_true = False, 0.0
        cur_bc = max(0.08, lam_bc * (bc_decay ** ep))
        while not done:
            norm.update(ro)
            no = norm.normalize(ro)
            s_feat = aug_tr.encode(ro, no)
            ot = torch.as_tensor(s_feat, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                u_det = actor(ot).cpu().numpy().ravel()
                noise_scale = np.array([cur_expl, 0.7 * cur_expl, 0.7 * cur_expl], dtype=np.float32)
                u = np.clip(u_det + rng.normal(0.0, 1.0, size=3) * noise_scale, -1.0, 1.0)
            nx, r, done, inf = env.step(_to_action_continuous(u, ro))
            norm.update(nx)
            nx_feat = aug_tr.encode(nx, norm.normalize(nx)) if not done else aug_tr.encode(ro, norm.normalize(nx))
            on_s[pos] = s_feat; on_a[pos] = u; on_r[pos] = r; on_ns[pos] = nx_feat; on_d[pos] = float(done)
            pos = (pos + 1) % cap_on; on_size = min(on_size + 1, cap_on); step_cnt += 1
            ro = nx; ep_true += inf.get("true_reward", r)

            if on_size >= batch_size and step_cnt % 2 == 0:
                half = batch_size // 2
                idx_on = rng.randint(0, on_size, size=half)
                idx_off = rng.randint(0, n_off, size=batch_size - half)
                s_t = torch.as_tensor(np.concatenate([on_s[idx_on], off_s[idx_off]], axis=0), device=dev)
                a_t = torch.as_tensor(np.concatenate([on_a[idx_on], off_a[idx_off]], axis=0), device=dev)
                r_t = torch.as_tensor(np.concatenate([on_r[idx_on], off_r[idx_off]], axis=0), device=dev) * 0.05
                ns_t = torch.as_tensor(np.concatenate([on_ns[idx_on], off_ns[idx_off]], axis=0), device=dev)
                d_t = torch.as_tensor(np.concatenate([on_d[idx_on], off_d[idx_off]], axis=0), device=dev)

                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(a_t) * 0.12, -0.25, 0.25)
                    na = torch.clamp(actor_tgt(ns_t) + noise, -1.0, 1.0)
                    tgt = r_t + gamma * (1.0 - d_t) * torch.min(q1_t(ns_t, na), q2_t(ns_t, na))
                loss_q = F.mse_loss(q1(s_t, a_t), tgt) + F.mse_loss(q2(s_t, a_t), tgt)
                opt_q.zero_grad(); loss_q.backward(); opt_q.step()
                if step_cnt % 4 == 0:
                    pi_s = actor(s_t)
                    q_val = q1(s_t, pi_s)
                    lmbda = 1.0 / (q_val.abs().mean().detach() + 1e-3)
                    off_s_sub = s_t[half:]
                    off_pi = pi_s[half:]
                    off_act = a_t[half:]
                    with torch.no_grad():
                        q_teach = torch.min(q1_t(off_s_sub, off_act), q2_t(off_s_sub, off_act))
                        q_curr = torch.min(q1_t(off_s_sub, off_pi), q2_t(off_s_sub, off_pi))
                        # 软优势门控：保留 0.35 保守锚定下界以防 critic 过估计归零，同时允许超越教师动作自由演进
                        mask_q = (0.35 + 0.65 * torch.sigmoid((q_teach - q_curr) * 2.0)).unsqueeze(-1)
                    bc_mse = (mask_q * (off_pi - off_act).pow(2)).mean()
                    loss_a = -lmbda * q_val.mean() + cur_bc * bc_mse
                    opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                    with torch.no_grad():
                        for tp, p in zip(actor_tgt.parameters(), actor.parameters()): tp.mul_(0.995).add_(0.005 * p)
                        for tp, p in zip(q1_t.parameters(), q1.parameters()): tp.mul_(0.995).add_(0.005 * p)
                        for tp, p in zip(q2_t.parameters(), q2.parameters()): tp.mul_(0.995).add_(0.005 * p)
        rewards_hist.append(ep_true)
        if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
            v_sc = _eval_rl_val(env, _det, val_seeds)
            snap = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            dec = mon.update(ep, v_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
            if dec.action == "escape":
                for opt in (opt_a, opt_q):
                    for g in opt.param_groups:
                        g["lr"] = max(2e-5, g["lr"] * 0.5)
                cur_expl = min(0.22, cur_expl * 1.35)
            elif dec.action == "stop":
                break
    if mon.best_state is not None:
        snap, m_b, m2_b, cnt_b = mon.best_state
        actor.load_state_dict({k: v.to(dev) for k, v in snap.items()})
        norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
    wrap_name = "reserve_guided_td3_agc" if use_agc_memory else "reserve_guided_td3"
    return ActorPolicyWrapper(wrap_name, _det), rewards_hist, mon.summary()


class StationGNNEncoder(nn.Module):
    """Imp-23b：IEEE 33 节点配电网双层图消息传递编码器，支持拓扑开关重构感知。"""

    def __init__(self, node_feat_dim: int = 4, hidden: int = 32):
        super().__init__()
        self.lin_in = nn.Linear(node_feat_dim, hidden)
        self.lin_mp1 = nn.Linear(hidden, hidden)
        self.lin_mp2 = nn.Linear(hidden, hidden)

    def forward(self, node_feats: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # node_feats: (B, N_bus, F), adj_norm: (B, N_bus, N_bus) or (N_bus, N_bus)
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
    """Imp-23b：图神经网络拓扑感知多站点协同强化学习（GNN-MAPPO）。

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


def train_opd_student(
    env: V2GEnv,
    seed: int = 0,
    train_seeds=(0, 1, 2),
    val_seeds=(100, 101),
    n_warmup_eps: int = 6,
    warmup_updates: int = 120,
    max_episodes: int = 50,
    updates_per_ep: int = 24,
    lr: float = 1e-3,
    hidden_dim: int = 96,
    batch_size: int = 256,
    use_agc_memory: bool = True,
    use_privileged_teacher: bool = True,
    teacher_horizon: int = 10,
    teacher_kind: str = "dro",
    n_scenarios: int = 24,
    opd_mode: str = "opd",
    teacher_policy=None,
    device: str = "cuda",
):
    """Imp-33：大模型风格在线策略蒸馏（OPD: Privileged Slow Teacher -> ~0.04 ms Causal Edge Student）。

    1. 特权慢老师（默认 24 场景 ``ScenarioTreeDROMILPPolicy(H=10, S=24)`` + 零延迟真实物理状态 ``env.privileged_observation()``）
       求解随机抗干扰最优调度（~3 ms/step，无法满足 0.5 ms 边缘硬实时约束）；
    2. 因果边缘学生（``DetActor`` + 可选 O(1) 4 步实测 AGC 滞后窗口，无矩阵求解）仅读取真实运行时的延迟/噪声 22 维观测；
    3. OPD 在学生闭环探索的真实在轨状态分布上向特权慢老师即时查询每步稠密监督信号，
       兼顾消除纯离线 BC 暴露偏差与纯 RL 高方差，纯 NumPy 推理延迟 ~0.04 ms（提速 >50× 且 0 超时）。
    """
    import math
    from .model import STEPS_PER_DAY
    from .safety import project_action
    from .solvers import (
        CausalAGCReserveMaxMILPPolicy,
        ReserveMaxMILPPolicy,
        ScenarioTreeDROMILPPolicy,
    )
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    in_dim = OBS_DIM + (4 if use_agc_memory else 0)
    actor = DetActor(in_dim, hidden=hidden_dim).to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(max_episodes)) * max(1, int(updates_per_ep)), eta_min=1e-4
    )
    norm = RunningObsNorm(OBS_DIM)

    bw_cap = env.fleet_max_reserve_bw_kw() if getattr(env, "ramp_constrained_reserve", False) else None
    if teacher_policy is None:
        if str(teacher_kind).lower() == "dro":
            teacher = ScenarioTreeDROMILPPolicy(
                env.day, horizon=teacher_horizon, n_scenarios=n_scenarios,
                params=env.params, aging=env.aging,
            )
        elif use_agc_memory:
            teacher = CausalAGCReserveMaxMILPPolicy(
                env.day, horizon=teacher_horizon, overcharge_penalty=0.30, buf_kwh=10.0,
                gate_gap_kwh=5.0, params=env.params, aging=env.aging, max_reserve_bw_kw=bw_cap,
            )
        else:
            teacher = ReserveMaxMILPPolicy(
                env.day, horizon=teacher_horizon, overcharge_penalty=0.30, buf_kwh=10.0,
                gate_gap_kwh=5.0, params=env.params, aging=env.aging, max_reserve_bw_kw=bw_cap,
            )
    else:
        teacher = teacher_policy

    class _CausalLagAugment:
        """O(1) 零矩阵求逆的 4 步实测 AGC 因果滞后窗口，确保边端推理 ~0.04 ms。"""

        def __init__(self):
            self.hist = [0.0, 0.0, 0.0, 0.0]
            self.last_k = 999

        def encode(self, raw_obs, norm_obs: np.ndarray) -> np.ndarray:
            if not use_agc_memory:
                return norm_obs
            ang = math.atan2(float(raw_obs[ObsIndex.TIME_SIN]), float(raw_obs[ObsIndex.TIME_COS])) % (2.0 * math.pi)
            step_k = int(round(ang * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
            if step_k <= self.last_k:
                self.hist = [0.0, 0.0, 0.0, 0.0]
            if step_k > 0:
                self.hist.append(float(raw_obs[ObsIndex.AGC]))
            self.last_k = step_k
            w = self.hist
            return np.concatenate([norm_obs, np.array([w[-1], w[-2], w[-3], w[-4]], dtype=np.float32)]).astype(np.float32)

    aug_tr = _CausalLagAugment()
    aug_eval = _CausalLagAugment()
    aug_warm = _CausalLagAugment()

    def _teacher_target_u(ro_student, ro_priv):
        obs_t = ro_priv if (use_privileged_teacher and ro_priv is not None) else ro_student
        t_act = teacher.act(obs_t)
        bounds = action_bounds(ro_student)
        if bounds is None:
            return np.zeros(3, dtype=np.float32), t_act, 1.0
        lo_s, hi_s = bounds
        b_p, u_p, d_p = project_action(
            t_act.base_kw, t_act.up_kw, t_act.dn_kw, lo_s, hi_s,
            max_up_kw=bw_cap, max_dn_kw=bw_cap,
        )
        act_proj = Action(b_p, u_p, d_p)
        u_tgt = _action_to_u(act_proj, ro_student)
        ang = math.atan2(float(ro_student[ObsIndex.TIME_SIN]), float(ro_student[ObsIndex.TIME_COS])) % (2.0 * math.pi)
        sk = int(round(ang * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        res_p = float(env.day.reserve_price[sk])
        w_step = 1.0 + 0.8 * max(0.0, res_p / 0.15) + 1.5 * float(float(ro_student[ObsIndex.MAX_GAP]) > 0.05)
        return u_tgt, act_proj, w_step

    cap = 60000
    buf_s = np.zeros((cap, in_dim), dtype=np.float32)
    buf_u = np.zeros((cap, 3), dtype=np.float32)
    buf_w = np.zeros(cap, dtype=np.float32)
    buf_pos, buf_size = 0, 0

    def _push_sample(feat, u_tgt, w_val):
        nonlocal buf_pos, buf_size
        buf_s[buf_pos] = feat
        buf_u[buf_pos] = u_tgt
        buf_w[buf_pos] = w_val
        buf_pos = (buf_pos + 1) % cap
        buf_size = min(buf_size + 1, cap)

    # 1. 预热示范池（仅使用 Teacher 轨迹初始化，建立 RunningObsNorm 与起步策略）
    warm_raw = []
    for ep in range(max(2, int(n_warmup_eps))):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 5
        ro = env.reset(seed=tr_seed)
        done = False
        while not done:
            norm.update(ro)
            ro_priv = env.privileged_observation() if use_privileged_teacher else ro
            u_tgt, act_proj, w_step = _teacher_target_u(ro, ro_priv)
            warm_raw.append((ro.copy(), u_tgt.copy(), float(w_step)))
            if ep % 3 == 2:
                u_pert = np.clip(u_tgt + rng.normal(0.0, 0.05, size=3), -1.0, 1.0).astype(np.float32)
                act_step = _to_action_continuous(u_pert, ro)
            else:
                act_step = act_proj
            nx, _, done, _ = env.step(act_step)
            norm.update(nx)
            ro = nx

    for ro, u_tgt, w_step in warm_raw:
        _push_sample(aug_warm.encode(ro, norm.normalize(ro)), u_tgt, w_step)

    def _fit_steps(n_steps: int, step_sched: bool = True):
        if buf_size < 16:
            return
        bs = min(batch_size, buf_size)
        for _ in range(n_steps):
            idx = rng.randint(0, buf_size, size=bs)
            s_t = torch.as_tensor(buf_s[idx], device=dev)
            u_t = torch.as_tensor(buf_u[idx], device=dev)
            w_t = torch.as_tensor(buf_w[idx], device=dev).unsqueeze(-1)
            pred = actor(s_t)
            loss = (w_t * F.smooth_l1_loss(pred, u_t, beta=0.08, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            opt.step()
            if step_sched:
                sched.step()

    _fit_steps(max(20, int(warmup_updates)), step_sched=False)

    np_weights = {}
    eval_hist = [0.0, 0.0, 0.0, 0.0]
    eval_last_k = 999

    def _sync_np():
        sd = actor.state_dict()
        np_weights["w0"] = sd["net.0.weight"].detach().cpu().numpy().T.copy()
        np_weights["b0"] = sd["net.0.bias"].detach().cpu().numpy().copy()
        np_weights["w2"] = sd["net.2.weight"].detach().cpu().numpy().T.copy()
        np_weights["b2"] = sd["net.2.bias"].detach().cpu().numpy().copy()
        np_weights["w4"] = sd["net.4.weight"].detach().cpu().numpy().T.copy()
        np_weights["b4"] = sd["net.4.bias"].detach().cpu().numpy().copy()
        np_weights["mean"] = norm.mean.astype(np.float32)
        np_weights["inv_std"] = (1.0 / np.sqrt(np.maximum(norm.m2 / max(1.0, norm.count), 1e-4))).astype(np.float32)
        np_weights["clip"] = float(norm.clip)

    _sync_np()

    def _det(ro):
        nonlocal eval_last_k
        ro_f = np.asarray(ro, dtype=np.float32)
        z = (ro_f - np_weights["mean"]) * np_weights["inv_std"]
        c_lim = np_weights["clip"]
        np.clip(z, -c_lim, c_lim, out=z)
        if use_agc_memory:
            ang = math.atan2(float(ro_f[0]), float(ro_f[1])) % (2.0 * math.pi)
            step_k = int(round(ang * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
            if step_k <= eval_last_k:
                eval_hist[:] = [0.0, 0.0, 0.0, 0.0]
            if step_k > 0:
                eval_hist.append(float(ro_f[14]))
            eval_last_k = step_k
            feat = np.empty(in_dim, dtype=np.float32)
            feat[:OBS_DIM] = z
            feat[OBS_DIM] = eval_hist[-1]
            feat[OBS_DIM + 1] = eval_hist[-2]
            feat[OBS_DIM + 2] = eval_hist[-3]
            feat[OBS_DIM + 3] = eval_hist[-4]
        else:
            feat = z
        h = np.maximum(0.0, feat @ np_weights["w0"] + np_weights["b0"])
        h = np.maximum(0.0, h @ np_weights["w2"] + np_weights["b2"])
        u = np.tanh(h @ np_weights["w4"] + np_weights["b4"])
        if float(ro_f[6]) <= 0.0:
            return Action(0.0, 0.0, 0.0)
        lo = float(ro_f[16]) * 100.0
        hi = float(ro_f[17]) * 100.0
        if hi <= lo + 1e-9:
            return Action(lo, 0.0, 0.0)
        base = lo + 0.5 * (float(u[0]) + 1.0) * (hi - lo)
        up = 0.5 * (float(u[1]) + 1.0) * (base - lo)
        dn = 0.5 * (float(u[2]) + 1.0) * (hi - base)
        return Action(float(base), float(up), float(dn))

    rewards_hist = []
    if str(opd_mode).lower() == "bc":
        # 纯离线 BC 基线：同更新量上限但零在线学生轨迹交互，直接校验并评估
        _fit_steps(max(20, int(max_episodes) * max(4, int(updates_per_ep) // 2)), step_sched=False)
        _sync_np()
        v_sc = _eval_rl_val(env, _det, val_seeds)
        rewards_hist.append(v_sc)
        return ActorPolicyWrapper("bc_edge_student", _det), rewards_hist, {"best_score": v_sc, "mode": "bc"}

    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=max(20, int(max_episodes // 3)), max_steps=max(1, int(max_episodes)),
        eval_every=max(5, min(10, int(max_episodes // 5) or 5)),
        patience_1=3, patience_2=3, min_delta=0.5, max_escapes=2, maximize=True,
    ))
    snap0 = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    mon.update(0, _eval_rl_val(env, _det, val_seeds), state=(snap0, norm.mean.copy(), norm.m2.copy(), norm.count))

    for ep in range(1, int(max_episodes) + 1):
        tr_seed = int(train_seeds[ep % len(train_seeds)]) + (ep // len(train_seeds)) % 5
        ro = env.reset(seed=tr_seed)
        done, ep_true = False, 0.0
        # 初期 DAgger 线性退火，快速过渡到 100% 学生真正在轨驱动轨迹
        beta_mix = max(0.0, 0.6 * (1.0 - ep / max(1, int(0.4 * max_episodes))))
        while not done:
            norm.update(ro)
            no = norm.normalize(ro)
            s_feat = aug_tr.encode(ro, no)
            ro_priv = env.privileged_observation() if use_privileged_teacher else ro
            u_tgt, act_teacher, w_step = _teacher_target_u(ro, ro_priv)
            _push_sample(s_feat, u_tgt, w_step)
            if rng.rand() < beta_mix:
                act_step = act_teacher
            else:
                ot = torch.as_tensor(s_feat, dtype=torch.float32, device=dev).unsqueeze(0)
                with torch.no_grad():
                    u_stu = actor(ot).cpu().numpy().ravel()
                act_step = _to_action_continuous(np.clip(u_stu, -1.0, 1.0), ro)
            nx, r, done, inf = env.step(act_step)
            norm.update(nx)
            ep_true += inf.get("true_reward", r)
            ro = nx
        rewards_hist.append(ep_true)
        _fit_steps(max(4, int(updates_per_ep)))
        _sync_np()
        if ep % mon.cfg.eval_every == 0 or ep == max_episodes:
            v_sc = _eval_rl_val(env, _det, val_seeds)
            snap = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            dec = mon.update(ep, v_sc, state=(snap, norm.mean.copy(), norm.m2.copy(), norm.count))
            if dec.action == "escape":
                for g in opt.param_groups:
                    g["lr"] = max(5e-5, g["lr"] * 0.5)
            elif dec.action == "stop":
                break
    if mon.best_state is not None:
        snap, m_b, m2_b, cnt_b = mon.best_state
        actor.load_state_dict({k: v.to(dev) for k, v in snap.items()})
        norm.mean, norm.m2, norm.count = m_b, m2_b, cnt_b
        _sync_np()
    return ActorPolicyWrapper("opd_edge_student", _det), rewards_hist, mon.summary()

