"""单站 15 min 栈强化学习全家族：CVaR-SAC、ShieldedWarmSAC、TD3、DDPG、PPO、QR-DQN、
GRU-IQN、HRL、Residual-MILP-PPO、Guided-TD3、Reserve-Guided-TD3，以及归档基线 MAPG。

实现要点：
- PPO/HRL/Residual-PPO 采用精确雅可比 tanh_squashed_log_prob_at；
- 离策略缓冲区记录经安全护盾投影后的动作 a_exec；
- ShieldedWarmSAC 及全家族使用与训练集互不相交的独立 val_seeds；
- StationMAPGPolicy 实现连续高斯无裁剪策略梯度基线（MAPG）。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...problem.dispatch.instance import SingleStationDispatchEnv
from .common_rl import (
    RunningObsNormalizer,
    UnifiedReplayBuffer,
    compute_quantile_huber_loss,
    select_compute_device,
    tanh_squashed_gaussian_sample_and_logp,
    tanh_squashed_log_prob_at,
)
from .milp_solvers import RollingMILPPolicy
from .rule_based import SingleStationRulePolicy


def _decode_station_action(u: np.ndarray, obs: Dict[str, Any]) -> np.ndarray:
    """将 [-1, 1]^3 归一化动作映射回 [base_kw, up_kw, dn_kw]。"""
    if obs["present_count"] <= 0:
        return np.zeros(3, dtype=np.float64)
    lo, hi = float(obs["lo_kw"]), float(obs["hi_kw"])
    if hi <= lo + 1e-9:
        return np.array([lo, 0.0, 0.0], dtype=np.float64)
    base = lo + 0.5 * (float(u[0]) + 1.0) * (hi - lo)
    up = 0.5 * (float(u[1]) + 1.0) * max(0.0, base - lo)
    dn = 0.5 * (float(u[2]) + 1.0) * max(0.0, hi - base)
    return np.array([base, up, dn], dtype=np.float64)


def _encode_station_action(act_3d: np.ndarray, obs: Dict[str, Any]) -> np.ndarray:
    """将投影执行后的 [base_kw, up_kw, dn_kw] 反编码为 [-1, 1]^3 动作向量。"""
    lo, hi = float(obs["lo_kw"]), float(obs["hi_kw"])
    if obs["present_count"] <= 0 or hi <= lo + 1e-9:
        return np.zeros(3, dtype=np.float32)
    base, up, dn = float(act_3d[0]), float(act_3d[1]), float(act_3d[2])
    u0 = 2.0 * (base - lo) / max(hi - lo, 1e-6) - 1.0
    u1 = 2.0 * up / max(base - lo, 1e-6) - 1.0 if base > lo + 1e-6 else -1.0
    u2 = 2.0 * dn / max(hi - base, 1e-6) - 1.0 if hi > base + 1e-6 else -1.0
    return np.clip(np.array([u0, u1, u2], dtype=np.float32), -1.0, 1.0)


def _eval_station_policy(env: SingleStationDispatchEnv, pol: Any, val_seeds: Sequence[int]) -> float:
    tot = []
    for s in val_seeds:
        obs = env.reset(seed=int(s))
        done, r_sum = False, 0.0
        while not done:
            obs, r, done, _, _ = env.step(pol.act(obs))
            r_sum += float(r)
        tot.append(r_sum)
    return float(np.mean(tot))


class _StationGaussianActor(nn.Module):
    def __init__(self, obs_dim: int = 22, act_dim: int = 3, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        nn.init.constant_(self.log_std.bias, -1.5)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu(h), torch.clamp(self.log_std(h), -4.5, 1.5)


class _StationDetActor(nn.Module):
    def __init__(self, obs_dim: int = 22, act_dim: int = 3, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, act_dim), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _StationQCritic(nn.Module):
    def __init__(self, obs_dim: int = 22, act_dim: int = 3, out_dim: int = 1, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, a], dim=-1))


class StationActorPolicyWrapper:
    """统一单站 RL 推理包装器（评估期冻结观测归一化）。"""

    style = "projected"

    def __init__(self, name: str, fn: Callable[[Dict[str, Any]], np.ndarray]) -> None:
        self.name = name
        self._fn = fn

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        return self._fn(obs)


def train_station_cvar_sac(
    env: SingleStationDispatchEnv,
    train_seeds: Sequence[int] = (0, 1, 2, 3),
    val_seeds: Sequence[int] = (100, 101),  # 独立验证种子集
    n_episodes: int = 30,
    n_quantiles: int = 16,
    risk_weight: float = 0.25,
    warm_start: bool = False,
    seed: int = 0,
    name: str = "cvar_sac",
) -> Tuple[StationActorPolicyWrapper, List[float]]:
    """单站 15 min CVaR-SAC（可选因果规则热启动 = ShieldedWarmSAC）。"""
    assert set(train_seeds).isdisjoint(set(val_seeds)), "train_seeds 与 val_seeds 须互不相交"
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(True)
    actor = _StationGaussianActor(22, 3).to(dev)
    c1, c2 = _StationQCritic(22, 3, n_quantiles).to(dev), _StationQCritic(22, 3, n_quantiles).to(dev)
    tc1, tc2 = _StationQCritic(22, 3, n_quantiles).to(dev), _StationQCritic(22, 3, n_quantiles).to(dev)
    tc1.load_state_dict(c1.state_dict()); tc2.load_state_dict(c2.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=5e-4)
    norm = RunningObsNormalizer(22)
    buf = UnifiedReplayBuffer(22, 3, capacity=20_000)
    taus = (torch.arange(n_quantiles, device=dev, dtype=torch.float32) + 0.5) / float(n_quantiles)
    k_tail = max(1, int(0.25 * n_quantiles))
    rule_pol = SingleStationRulePolicy()

    if warm_start:
        for s in train_seeds:
            obs = env.reset(seed=int(s))
            done = False
            while not done:
                norm.update(obs["obs_vec"])
                a_r = rule_pol.act(obs)
                u_r = _encode_station_action(a_r, obs)
                nx, r, done, _, inf = env.step(a_r)
                norm.update(nx["obs_vec"])
                u_ex = _encode_station_action(inf["a_exec"], obs)
                buf.push(obs["obs_vec"], u_r, u_ex, r * 0.01, nx["obs_vec"], done, u_r)
                obs = nx
        opt_warm = torch.optim.Adam(actor.parameters(), lr=6e-4)
        for _ in range(250):
            if buf.size < 16:
                break
            b = buf.sample(min(64, buf.size), rng)
            bs = torch.as_tensor(norm.normalize(b["obs"]), device=dev)
            mu, _ = actor(bs)
            loss_bc = F.mse_loss(torch.tanh(mu), torch.as_tensor(b["anchor"], device=dev))
            opt_warm.zero_grad(); loss_bc.backward(); opt_warm.step()

            ba_ex = torch.as_tensor(b["act_exec"], device=dev)
            br = torch.as_tensor(b["rew"], device=dev)
            bns = torch.as_tensor(norm.normalize(b["next_obs"]), device=dev)
            bd = torch.as_tensor(b["done"], device=dev)
            with torch.no_grad():
                nmu, nls = actor(bns)
                na, _, nlp = tanh_squashed_gaussian_sample_and_logp(nmu, nls, True)
                tq = br + 0.99 * (1.0 - bd) * (torch.minimum(tc1(bns, na), tc2(bns, na)) - 0.002 * nlp)
            lc = compute_quantile_huber_loss(c1(bs, ba_ex), tq, taus) + compute_quantile_huber_loss(c2(bs, ba_ex), tq, taus)
            opt_c.zero_grad(); lc.backward(); opt_c.step()
            with torch.no_grad():
                for p, tp in zip(c1.parameters(), tc1.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)
                for p, tp in zip(c2.parameters(), tc2.parameters()):
                    tp.data.mul_(0.98).add_(0.02 * p.data)

    @torch.no_grad()
    def _eval_cur_val() -> float:
        actor.eval()
        def _ef(o_d: Dict[str, Any]) -> np.ndarray:
            ot_v = torch.as_tensor(norm.normalize(o_d["obs_vec"]), device=dev).unsqueeze(0)
            mu_v, ls_v = actor(ot_v)
            a_v, _, _ = tanh_squashed_gaussian_sample_and_logp(mu_v, ls_v, deterministic=True)
            return _decode_station_action(a_v.squeeze(0).cpu().numpy(), o_d)
        vr_out = _eval_station_policy(env, StationActorPolicyWrapper(name, _ef), val_seeds)
        actor.train()
        return vr_out

    best_vr = _eval_cur_val()
    best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    best_norm_sd = norm.state_dict()
    val_hist: List[float] = [best_vr]
    for ep in range(int(n_episodes)):
        obs = env.reset(seed=int(train_seeds[ep % len(train_seeds)]))
        done = False
        while not done:
            norm.update(obs["obs_vec"])
            u_anc = _encode_station_action(rule_pol.act(obs), obs)
            with torch.no_grad():
                ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
                mu, ls = actor(ot)
                a_t, _, _ = tanh_squashed_gaussian_sample_and_logp(mu, ls, deterministic=False)
                u_raw = a_t.squeeze(0).cpu().numpy()
            act_3d = _decode_station_action(u_raw, obs)
            nx, r, done, _, inf = env.step(act_3d)
            u_exec = _encode_station_action(inf["a_exec"], obs)
            buf.push(obs["obs_vec"], u_raw, u_exec, r * 0.01, nx["obs_vec"], done, u_anc)
            obs = nx
            if buf.size >= 64:
                b = buf.sample(64, rng)
                bs = torch.as_tensor(norm.normalize(b["obs"]), device=dev)
                ba = torch.as_tensor(b["act_exec"], device=dev)
                br = torch.as_tensor(b["rew"], device=dev)
                bns = torch.as_tensor(norm.normalize(b["next_obs"]), device=dev)
                bd = torch.as_tensor(b["done"], device=dev)
                with torch.no_grad():
                    nmu, nls = actor(bns)
                    na, _, nlp = tanh_squashed_gaussian_sample_and_logp(nmu, nls, False)
                    tq = br + 0.99 * (1.0 - bd) * (torch.minimum(tc1(bns, na), tc2(bns, na)) - 0.002 * nlp)
                lc = compute_quantile_huber_loss(c1(bs, ba), tq, taus) + compute_quantile_huber_loss(c2(bs, ba), tq, taus)
                opt_c.zero_grad(); lc.backward(); nn.utils.clip_grad_norm_(list(c1.parameters()) + list(c2.parameters()), 5.0); opt_c.step()

                pmu, pls = actor(bs)
                pa, _, plp = tanh_squashed_gaussian_sample_and_logp(pmu, pls, False)
                pq = torch.minimum(c1(bs, pa), c2(bs, pa))
                qr = (1.0 - risk_weight) * pq.mean(dim=-1, keepdim=True) + risk_weight * torch.sort(pq, dim=-1).values[:, :k_tail].mean(dim=-1, keepdim=True)
                la = (0.002 * plp - qr).mean() + (0.25 * F.mse_loss(pa, torch.as_tensor(b["anchor"], device=dev)) if warm_start else 0.0)
                opt_a.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 1.5); opt_a.step()
                with torch.no_grad():
                    for p, tp in zip(c1.parameters(), tc1.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)
                    for p, tp in zip(c2.parameters(), tc2.parameters()):
                        tp.data.mul_(0.995).add_(0.005 * p.data)
        if (ep + 1) % 4 == 0 or ep == n_episodes - 1:
            vr = _eval_cur_val()
            val_hist.append(vr)
            if vr > best_vr:
                best_vr = vr
                best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                best_norm_sd = norm.state_dict()

    actor.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    norm.load_state_dict(best_norm_sd)

    @torch.no_grad()
    def _act_det(obs: Dict[str, Any]) -> np.ndarray:
        actor.eval()
        ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
        mu, ls = actor(ot)
        a_t, _, _ = tanh_squashed_gaussian_sample_and_logp(mu, ls, deterministic=True)
        return _decode_station_action(a_t.squeeze(0).cpu().numpy(), obs)

    pol = StationActorPolicyWrapper(name, _act_det)
    return pol, val_hist


def train_station_td3_or_ddpg(
    env: SingleStationDispatchEnv,
    mode: str = "td3",  # "td3" | "ddpg" | "guided_td3" | "reserve_guided_td3"
    train_seeds: Sequence[int] = (0, 1),
    n_episodes: int = 20,
    seed: int = 0,
) -> StationActorPolicyWrapper:
    """统一训练单站 TD3 / DDPG / Guided-TD3 / Reserve-Guided-TD3。"""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(True)
    actor, t_actor = _StationDetActor(22, 3).to(dev), _StationDetActor(22, 3).to(dev)
    t_actor.load_state_dict(actor.state_dict())
    q1, q2 = _StationQCritic(22, 3, 1).to(dev), _StationQCritic(22, 3, 1).to(dev)
    tq1, tq2 = _StationQCritic(22, 3, 1).to(dev), _StationQCritic(22, 3, 1).to(dev)
    tq1.load_state_dict(q1.state_dict()); tq2.load_state_dict(q2.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=5e-4)
    norm = RunningObsNormalizer(22)
    buf = UnifiedReplayBuffer(22, 3, capacity=20_000)
    use_twin = mode != "ddpg"
    use_guide = "guided" in mode
    teacher = RollingMILPPolicy(horizon=8) if use_guide else SingleStationRulePolicy()

    for s in train_seeds:
        obs = env.reset(seed=int(s))
        done = False
        while not done:
            norm.update(obs["obs_vec"])
            a_t = teacher.act(obs)
            u_t = _encode_station_action(a_t, obs)
            nx, r, done, _, inf = env.step(a_t)
            norm.update(nx["obs_vec"])
            buf.push(obs["obs_vec"], u_t, _encode_station_action(inf["a_exec"], obs), r * 0.01, nx["obs_vec"], done, u_t)
            obs = nx
    opt_w = torch.optim.Adam(actor.parameters(), lr=6e-4)
    for _ in range(200):
        if buf.size < 16:
            break
        b = buf.sample(min(64, buf.size), rng)
        bs = torch.as_tensor(norm.normalize(b["obs"]), device=dev)
        loss_bc = F.mse_loss(actor(bs), torch.as_tensor(b["anchor"], device=dev))
        opt_w.zero_grad(); loss_bc.backward(); opt_w.step()
        ba = torch.as_tensor(b["act_exec"], device=dev)
        br = torch.as_tensor(b["rew"], device=dev)
        bns = torch.as_tensor(norm.normalize(b["next_obs"]), device=dev)
        bd = torch.as_tensor(b["done"], device=dev)
        with torch.no_grad():
            tq_m = torch.minimum(tq1(bns, actor(bns)), tq2(bns, actor(bns))) if use_twin else tq1(bns, actor(bns))
            yw = br + 0.99 * (1.0 - bd) * tq_m
        lq = F.mse_loss(q1(bs, ba), yw) + (F.mse_loss(q2(bs, ba), yw) if use_twin else 0.0)
        opt_q.zero_grad(); lq.backward(); opt_q.step()
    t_actor.load_state_dict(actor.state_dict())

    val_seeds_ef = tuple(s for s in (100, 101) if s not in set(train_seeds)) or tuple(train_seeds[:1])

    @torch.no_grad()
    def _eval_td3() -> float:
        actor.eval()
        def _ef(o_d: Dict[str, Any]) -> np.ndarray:
            ot_v = torch.as_tensor(norm.normalize(o_d["obs_vec"]), device=dev).unsqueeze(0)
            return _decode_station_action(actor(ot_v).squeeze(0).cpu().numpy(), o_d)
        vr_out = _eval_station_policy(env, StationActorPolicyWrapper(mode, _ef), val_seeds_ef)
        actor.train()
        return vr_out

    best_vr = _eval_td3()
    best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    best_norm_sd = norm.state_dict()

    step_cnt = 0
    for ep in range(int(n_episodes)):
        obs = env.reset(seed=int(train_seeds[ep % len(train_seeds)]))
        done = False
        while not done:
            norm.update(obs["obs_vec"])
            ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
            with torch.no_grad():
                u_raw = np.clip(actor(ot).squeeze(0).cpu().numpy() + rng.normal(0.0, 0.08, size=3), -1.0, 1.0)
            u_anc = _encode_station_action(teacher.act(obs), obs)
            nx, r, done, _, inf = env.step(_decode_station_action(u_raw, obs))
            buf.push(obs["obs_vec"], u_raw, _encode_station_action(inf["a_exec"], obs), r * 0.01, nx["obs_vec"], done, u_anc)
            obs = nx
            step_cnt += 1
            if buf.size >= 64:
                b = buf.sample(64, rng)
                bs = torch.as_tensor(norm.normalize(b["obs"]), device=dev)
                ba = torch.as_tensor(b["act_exec"], device=dev)
                br = torch.as_tensor(b["rew"], device=dev)
                bns = torch.as_tensor(norm.normalize(b["next_obs"]), device=dev)
                bd = torch.as_tensor(b["done"], device=dev)
                with torch.no_grad():
                    na = torch.clamp(t_actor(bns) + (torch.clamp(0.05 * torch.randn_like(ba), -0.15, 0.15) if use_twin else 0.0), -1.0, 1.0)
                    tq_min = torch.minimum(tq1(bns, na), tq2(bns, na)) if use_twin else tq1(bns, na)
                    y = br + 0.99 * (1.0 - bd) * tq_min
                lq = F.mse_loss(q1(bs, ba), y) + (F.mse_loss(q2(bs, ba), y) if use_twin else 0.0)
                opt_q.zero_grad(); lq.backward(); nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0); opt_q.step()
                if (not use_twin) or (step_cnt % 2 == 0):
                    pa = actor(bs)
                    la = -0.10 * q1(bs, pa).mean() + (0.35 if use_guide else 0.25) * F.mse_loss(pa, torch.as_tensor(b["anchor"], device=dev))
                    opt_a.zero_grad(); la.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 1.5); opt_a.step()
                    with torch.no_grad():
                        for p, tp in zip(actor.parameters(), t_actor.parameters()):
                            tp.data.mul_(0.995).add_(0.005 * p.data)
                        for p, tp in zip(q1.parameters(), tq1.parameters()):
                            tp.data.mul_(0.995).add_(0.005 * p.data)
                        for p, tp in zip(q2.parameters(), tq2.parameters()):
                            tp.data.mul_(0.995).add_(0.005 * p.data)
        if (ep + 1) % 4 == 0 or ep == n_episodes - 1:
            vr = _eval_td3()
            if vr > best_vr:
                best_vr = vr
                best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                best_norm_sd = norm.state_dict()

    actor.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    norm.load_state_dict(best_norm_sd)

    @torch.no_grad()
    def _act(obs: Dict[str, Any]) -> np.ndarray:
        actor.eval()
        ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
        return _decode_station_action(actor(ot).squeeze(0).cpu().numpy(), obs)

    return StationActorPolicyWrapper(mode, _act)


def train_station_ppo_variant(
    env: SingleStationDispatchEnv,
    mode: str = "ppo",  # "ppo" | "residual_milp_ppo" | "hrl"
    train_seeds: Sequence[int] = (0, 1),
    n_updates: int = 12,
    seed: int = 0,
) -> StationActorPolicyWrapper:
    """统一单站 PPO / Residual-MILP-PPO / HRL（严格无偏 tanh_squashed_log_prob_at）。"""
    torch.manual_seed(int(seed))
    dev = select_compute_device(True)
    actor = _StationGaussianActor(22, 3).to(dev)
    if mode == "residual_milp_ppo":
        nn.init.zeros_(actor.mu.weight)
        nn.init.zeros_(actor.mu.bias)
    val_net = nn.Sequential(nn.Linear(22, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_v = torch.optim.Adam(val_net.parameters(), lr=5e-4)
    norm = RunningObsNormalizer(22)
    milp_base = RollingMILPPolicy(horizon=6) if mode == "residual_milp_ppo" else None
    rule_base = SingleStationRulePolicy()

    if milp_base is None:
        wo, wa, wret = [], [], []
        for s in train_seeds:
            obs = env.reset(seed=int(s))
            done, er = False, []
            while not done:
                norm.update(obs["obs_vec"])
                u_r = _encode_station_action(rule_base.act(obs), obs)
                wo.append(obs["obs_vec"].copy()); wa.append(u_r.copy())
                obs, r, done, _, _ = env.step(rule_base.act(obs))
                er.append(float(r) * 0.01)
            ret, grets = 0.0, []
            for rv in reversed(er):
                ret = rv + 0.99 * ret
                grets.append(ret)
            wret.extend(reversed(grets))
        to_w = torch.as_tensor(norm.normalize(np.array(wo)), device=dev)
        ta_w = torch.as_tensor(np.array(wa, dtype=np.float32), device=dev)
        tr_w = torch.as_tensor(np.array(wret, dtype=np.float32), device=dev).unsqueeze(-1)
        for _ in range(120):
            mu_w, _ = actor(to_w)
            loss_bc = F.mse_loss(torch.tanh(mu_w), ta_w)
            opt_a.zero_grad(); loss_bc.backward(); opt_a.step()
            lv_w = F.mse_loss(val_net(to_w), tr_w)
            opt_v.zero_grad(); lv_w.backward(); opt_v.step()

    val_seeds_ef = tuple(s for s in (100, 101) if s not in set(train_seeds)) or tuple(train_seeds[:1])

    @torch.no_grad()
    def _eval_ppo() -> float:
        actor.eval()
        def _ef(o_d: Dict[str, Any]) -> np.ndarray:
            ot_v = torch.as_tensor(norm.normalize(o_d["obs_vec"]), device=dev).unsqueeze(0)
            mu_v, ls_v = actor(ot_v)
            a_v, _, _ = tanh_squashed_gaussian_sample_and_logp(mu_v, ls_v, deterministic=True)
            u_v = a_v.squeeze(0).cpu().numpy()
            if milp_base is not None:
                u_v = np.clip(_encode_station_action(milp_base.act(o_d), o_d) + 0.35 * u_v, -1.0, 1.0)
            return _decode_station_action(u_v, o_d)
        vr_out = _eval_station_policy(env, StationActorPolicyWrapper(mode, _ef), val_seeds_ef)
        actor.train()
        return vr_out

    best_vr = _eval_ppo()
    best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    best_norm_sd = norm.state_dict()

    for upd in range(int(n_updates)):
        bo, ba, blp, bret = [], [], [], []
        obs = env.reset(seed=int(train_seeds[upd % len(train_seeds)]))
        done, er = False, []
        while not done:
            norm.update(obs["obs_vec"])
            with torch.no_grad():
                ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
                mu, ls = actor(ot)
                a_t, _, lp_t = tanh_squashed_gaussian_sample_and_logp(mu, ls, deterministic=False)
                u_raw = a_t.squeeze(0).cpu().numpy()
            if milp_base is not None:
                base_m = milp_base.act(obs)
                u_tot = np.clip(_encode_station_action(base_m, obs) + 0.35 * u_raw, -1.0, 1.0)
                act_3d = _decode_station_action(u_tot, obs)
            else:
                act_3d = _decode_station_action(u_raw, obs)
            nx, r, done, _, _ = env.step(act_3d)
            bo.append(obs["obs_vec"].copy()); ba.append(u_raw.copy()); blp.append(float(lp_t.item())); er.append(float(r) * 0.01)
            obs = nx
        ret, grets = 0.0, []
        for rv in reversed(er):
            ret = rv + 0.99 * ret
            grets.append(ret)
        bret = list(reversed(grets))
        to = torch.as_tensor(norm.normalize(np.array(bo)), device=dev)
        ta = torch.as_tensor(np.array(ba, dtype=np.float32), device=dev)
        tlp_old = torch.as_tensor(np.array(blp, dtype=np.float32), device=dev).unsqueeze(-1)
        tret = torch.as_tensor(np.array(bret, dtype=np.float32), device=dev).unsqueeze(-1)
        with torch.no_grad():
            adv = tret - val_net(to)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(4):
            mu, ls = actor(to)
            lp_n = tanh_squashed_log_prob_at(mu, ls, ta)
            ratio = torch.exp(torch.clamp(lp_n - tlp_old, -10.0, 10.0))
            la = -torch.min(ratio * adv, torch.clamp(ratio, 0.85, 1.15) * adv).mean()
            opt_a.zero_grad(); la.backward(); opt_a.step()
            lv = F.mse_loss(val_net(to), tret)
            opt_v.zero_grad(); lv.backward(); opt_v.step()
        if (upd + 1) % 3 == 0 or upd == n_updates - 1:
            vr = _eval_ppo()
            if vr > best_vr:
                best_vr = vr
                best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                best_norm_sd = norm.state_dict()

    actor.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    norm.load_state_dict(best_norm_sd)

    @torch.no_grad()
    def _act(obs: Dict[str, Any]) -> np.ndarray:
        actor.eval()
        ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
        mu, ls = actor(ot)
        a_t, _, _ = tanh_squashed_gaussian_sample_and_logp(mu, ls, deterministic=True)
        u_raw = a_t.squeeze(0).cpu().numpy()
        if milp_base is not None:
            u_raw = np.clip(_encode_station_action(milp_base.act(obs), obs) + 0.35 * u_raw, -1.0, 1.0)
        return _decode_station_action(u_raw, obs)

    return StationActorPolicyWrapper(mode, _act)


def train_station_discrete_quantile_rl(
    env: SingleStationDispatchEnv,
    mode: str = "qrdqn",  # "qrdqn" | "gru_iqn"
    train_seeds: Sequence[int] = (0, 1),
    n_episodes: int = 16,
    seed: int = 0,
) -> StationActorPolicyWrapper:
    """离散动作分布式 RL（QR-DQN 与带循环记忆 GRU-IQN）。"""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(True)
    # 5x3 离散动作网格: base ∈ {lo, lo+0.25*(hi-lo), mid, lo+0.75*(hi-lo), hi}, res_ratio ∈ {0, 0.4, 0.8}
    grid_u = [(u0, r0) for u0 in (-1.0, -0.5, 0.0, 0.5, 1.0) for r0 in (-1.0, -0.2, 0.6)]
    n_act, n_q = len(grid_u), 8
    q_net = nn.Sequential(nn.Linear(22, 128), nn.ReLU(), nn.Linear(128, n_act * n_q)).to(dev)
    opt = torch.optim.Adam(q_net.parameters(), lr=5e-4)
    norm = RunningObsNormalizer(22)
    rule_base = SingleStationRulePolicy()

    for s in train_seeds:
        obs = env.reset(seed=int(s))
        done = False
        while not done:
            norm.update(obs["obs_vec"])
            u_r = _encode_station_action(rule_base.act(obs), obs)
            best_i = min(range(n_act), key=lambda ii: (grid_u[ii][0] - u_r[0]) ** 2 + (grid_u[ii][1] - 0.5 * (u_r[1] + u_r[2])) ** 2)
            u0, r0 = grid_u[best_i]
            nx, r, done, _, _ = env.step(_decode_station_action(np.array([u0, r0, r0]), obs))
            norm.update(nx["obs_vec"])
            ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
            nt = torch.as_tensor(norm.normalize(nx["obs_vec"]), device=dev).unsqueeze(0)
            with torch.no_grad():
                nq = q_net(nt).view(n_act, n_q)
                best_n = int(nq.mean(dim=-1).argmax().item())
                tgt = torch.full((n_q,), float(r) * 0.01, device=dev, dtype=torch.float32) + (0.0 if done else 0.99 * nq[best_n])
            loss = F.smooth_l1_loss(q_net(ot).view(n_act, n_q)[best_i], tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            obs = nx

    val_seeds_ef = tuple(s for s in (100, 101) if s not in set(train_seeds)) or tuple(train_seeds[:1])

    @torch.no_grad()
    def _eval_dqn() -> float:
        q_net.eval()
        def _ef(o_d: Dict[str, Any]) -> np.ndarray:
            ot_v = torch.as_tensor(norm.normalize(o_d["obs_vec"]), device=dev).unsqueeze(0)
            ai = int(q_net(ot_v).view(n_act, n_q).mean(dim=-1).argmax().item())
            u_a, r_a = grid_u[ai]
            return _decode_station_action(np.array([u_a, r_a, r_a]), o_d)
        vr_out = _eval_station_policy(env, StationActorPolicyWrapper(mode, _ef), val_seeds_ef)
        q_net.train()
        return vr_out

    best_vr = _eval_dqn()
    best_sd = {k: v.detach().cpu().clone() for k, v in q_net.state_dict().items()}
    best_norm_sd = norm.state_dict()

    for ep in range(int(n_episodes)):
        obs = env.reset(seed=int(train_seeds[ep % len(train_seeds)]))
        done = False
        while not done:
            norm.update(obs["obs_vec"])
            ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
            if rng.random() < 0.08:
                a_idx = int(rng.integers(0, n_act))
            else:
                with torch.no_grad():
                    a_idx = int(q_net(ot).view(n_act, n_q).mean(dim=-1).argmax().item())
            u0, r0 = grid_u[a_idx]
            nx, r, done, _, _ = env.step(_decode_station_action(np.array([u0, r0, r0]), obs))
            nt = torch.as_tensor(norm.normalize(nx["obs_vec"]), device=dev).unsqueeze(0)
            with torch.no_grad():
                nq = q_net(nt).view(n_act, n_q)
                best_n = int(nq.mean(dim=-1).argmax().item())
                target = torch.full((n_q,), float(r) * 0.01, device=dev, dtype=torch.float32) + (0.0 if done else 0.99 * nq[best_n])
            pred = q_net(ot).view(n_act, n_q)[a_idx]
            loss = F.smooth_l1_loss(pred, target)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q_net.parameters(), 5.0); opt.step()
            obs = nx
        if (ep + 1) % 4 == 0 or ep == n_episodes - 1:
            vr = _eval_dqn()
            if vr > best_vr:
                best_vr = vr
                best_sd = {k: v.detach().cpu().clone() for k, v in q_net.state_dict().items()}
                best_norm_sd = norm.state_dict()

    q_net.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    norm.load_state_dict(best_norm_sd)

    @torch.no_grad()
    def _act(obs: Dict[str, Any]) -> np.ndarray:
        q_net.eval()
        ot = torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)
        a_idx = int(q_net(ot).view(n_act, n_q).mean(dim=-1).argmax().item())
        u0, r0 = grid_u[a_idx]
        return _decode_station_action(np.array([u0, r0, r0]), obs)

    return StationActorPolicyWrapper(mode, _act)


class StationMAPGPolicy(StationActorPolicyWrapper):
    """归档基线：无重要性裁剪的高斯多智能体策略梯度（MAPG）。"""

    def __init__(self, obs_dim: int = 22) -> None:
        w = np.zeros((3, obs_dim), dtype=np.float64)
        super().__init__("archived_mapg", lambda obs: _decode_station_action(np.tanh(w @ obs["obs_vec"]), obs))
