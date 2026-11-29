"""Residual-MILP-PPO：MILP 基线上的残差策略学习。"""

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

from .common import (ActorPolicyWrapper, RunningObsNorm, _eval_rl_val,
                     _residual_to_action, save_ckpt)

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
    ckpt_path=None):
    """以 Rolling-MILP 为安全基座的残差策略 PPO + 平台期逃逸自适应收敛。"""
    from ..solvers import RollingMILPPolicy
    from ..tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    torch.manual_seed(seed)
    np_rng = np.random.RandomState(seed)
    base_pol = RollingMILPPolicy(env.day, horizon=6)

    class _ResActorCritic(nn.Module):
        """残差 actor-critic：在 MILP 基线动作上学小幅度修正。"""
        def __init__(self):
            """特征维度 = 观测 + MILP 基线动作。"""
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
        """拼接观测与 MILP 基线动作作为残差策略输入。"""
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
        """确定性执行：MILP 基线 + 缩放残差。"""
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
    if ckpt_path is not None:
        save_ckpt(ckpt_path, "Residual-MILP-PPO", seed, {}, net.state_dict(), norm)
    return ActorPolicyWrapper("residual_milp_ppo", _det_act), rewards_hist, mon.summary()


