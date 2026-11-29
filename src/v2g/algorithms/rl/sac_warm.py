"""SAC-Full 与 ShieldedWarmSAC：护盾预热软演员-评论家。"""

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

from .common import (ActorPolicyWrapper, RunningObsNorm, _action_to_u,
                     _shielded_to_action, _to_action_continuous)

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
        """SAC 采样动作映射（训练 rollout 用）。"""
        return _to_action_continuous(agent.act(norm.normalize(raw_obs), deterministic=True), raw_obs)

    return ActorPolicyWrapper("sac_full", _act), rewards_hist



def train_shielded_warm_sac(
    env: V2GEnv, episodes: int = 500, seed: int = 0,
    device: str = "cuda", aging_budget: float = 195.0,
    update_every: int = 2,
) -> Tuple[ActorPolicyWrapper, List[float]]:
    """平滑物理护盾 + 专家回放预热 + 跨场景域随机化与最优校验点拉格朗日 SAC。"""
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
        """验证集打分（护盾内确定性策略）。"""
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
        """护盾内动作：MPC 预热先验 + SAC 残差修正。"""
        return _shielded_to_action(agent.act(norm.normalize(raw_obs), deterministic=True), raw_obs)

    return ActorPolicyWrapper("shielded_warm_sac", _act), rewards_hist


