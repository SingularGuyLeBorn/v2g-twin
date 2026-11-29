"""HRL：两层分层强化学习（1 小时高层目标 + 15 分钟底层执行）。"""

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
from .ppo import PPOActorCritic

def train_hrl(env: V2GEnv, episodes: int = 500, seed: int = 0,
              device: str = "cuda", update_every: int = 2) -> Tuple[ActorPolicyWrapper, List[float]]:
    """两层 HRL：高层每小时定能量目标，低层 15 分钟执行 PPO。"""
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
        """组合高层目标与低层执行输出最终动作。"""
        n_obs = norm.normalize(raw_obs)
        if state["k"] % 4 == 0:
            ot = torch.as_tensor(n_obs, dtype=torch.float32, device=dev).unsqueeze(0)
            with torch.no_grad():
                state["goal"] = torch.tanh(hi_net.mu(hi_net.pi_net(ot))).cpu().numpy().ravel().astype(np.float32)
        state["k"] = (state["k"] + 1) % 96
        aug = np.concatenate([n_obs, state["goal"]]).astype(np.float32)
        return _to_action_continuous(lo_agent.act(aug, deterministic=True), raw_obs)

    return ActorPolicyWrapper("hrl", _act), rewards_hist


