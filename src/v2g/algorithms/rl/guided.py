"""Guided-TD3 / Reserve-Guided-TD3：强示范软优势门控 TD3+BC。"""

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
                     _eval_rl_val, _to_action_continuous)
from .td3 import DetActor, DetCritic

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
    """Offline-to-Online MILP 引导保守强化学习（TD3+BC 离线预热 + 平台期逃逸在线精调）。

    把 ``Rolling-MILP`` 的低方差零缺口安全性与 ``TD3`` 的高收益探索上限融合为一：
    1. 用 ``RollingMILPPolicy`` 在训练种子生成无缺口高质量轨迹与微扰负样本填入离线池；
    2. 离线阶段执行 TD3+BC 更新（归一 Q 最大化 + 行为克隆锚定），直接从 MILP 安全基线起步；
    3. 在线阶段采用 50/50 混合回放 + 指数衰减 BC 正则 + ``PlateauEscapeMonitor`` 平台期逃逸，
       在保留稳定性的同时突破预测时域局部最优并严控 ``CVaR`` 尾部波动。
    """
    from ..solvers import RollingMILPPolicy
    from ..tuning import PlateauEscapeConfig, PlateauEscapeMonitor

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
        """验证用确定性动作。"""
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
    """ReserveMaxMILP 强示范 + 软优势门控 TD3+BC（可选 4 步因果 AGC 记忆）。

    1. 当 ``use_agc_memory=False`` 时，使用 ``ReserveMaxMILPPolicy`` 在 22 维基础观测上训练；
    2. 当 ``use_agc_memory=True`` 时，在内部为 Actor/Critic 拼接 4 步实测 AGC 记忆与
       ``CausalAGCPredictor`` 外推 ``a_hat_k``（共 27 维纯因果特征），并以 ``CausalAGCReserveMaxMILPPolicy``
       生成离线强示范，严守外部 22 维 ``OBS_DIM`` 契约同时逼近物理极限。
    """
    import math
    from ...core.model import STEPS_PER_DAY
    from ..solvers import CausalAGCPredictor, CausalAGCReserveMaxMILPPolicy, ReserveMaxMILPPolicy, RollingMILPPolicy
    from ..tuning import PlateauEscapeConfig, PlateauEscapeMonitor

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
        """因果特征增广：拼接 AGC 历史统计，不泄漏未来。"""
        def __init__(self):
            """记忆窗口长度初始化。"""
            self.pred = CausalAGCPredictor(order=4, ridge=1e-2)
            self.last_k = 999

        def encode(self, raw_obs, norm_obs: np.ndarray) -> np.ndarray:
            """编码当前观测 + AGC 记忆为增广特征。"""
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
        """验证用确定性动作（含增广特征）。"""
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


