"""自适应收敛引擎：多算法分派 + 平台期逃逸 + 验证集选优。"""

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
                     _eval_rl_val, _shielded_to_action, _to_action_continuous,
                     save_ckpt)
from .gru_iqn import train_gru_iqn
from .guided import train_guided_td3_iql, train_reserve_guided_td3
from .ppo import PPOActorCritic
from .qrdqn import QRDQNNet, _DISCRETE_U
from .residual import train_residual_milp_ppo
from .td3 import DetActor, DetCritic

def train_rl_adaptive(
    algo_name: str,
    env: V2GEnv,
    hp_cfg: dict,
    seed: int = 0,
    train_seeds=(0, 1, 2),
    val_seeds=(100, 101),
    max_episodes: int = 1200,
    device: str = "cuda",
    ckpt_path=None,
):
    """Method-A+B 统一自适平台期逃逸 + 多超参入口。

    ``ckpt_path`` 非空时把最优权重 + 观测归一化统计存为 .pt 检查点。
    """
    from ..tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    key = str(algo_name)
    if key == "Residual-MILP-PPO":
        return train_residual_milp_ppo(
            env, seed=seed, train_seeds=train_seeds, val_seeds=val_seeds,
            max_episodes=max_episodes, ckpt_path=ckpt_path,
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
            max_episodes=max_episodes, ckpt_path=ckpt_path,
            lr=float(hp_cfg.get("lr", 5e-4)),
            hidden_dim=int(hp_cfg.get("hidden_dim", 128)),
            gamma=float(hp_cfg.get("gamma", 0.99)),
            batch_size=int(hp_cfg.get("batch_size", 128)),
            device=device,
        )
    if key in ("Guided-TD3", "Guided-TD3"):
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
    if key in ("Reserve-Guided-TD3", "Reserve-Guided-TD3"):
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
    if key in ("Reserve-Guided-TD3-AGC", "Reserve-Guided-TD3-AGC"):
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

    if key in ("SAC-Full", "ShieldedWarmSAC"):
        is_warmsac = key == "ShieldedWarmSAC"
        act_fn_map = _shielded_to_action if is_warmsac else _to_action_continuous
        agent = SACAgent(
            obs_dim=OBS_DIM, act_dim=3,
            risk_weight=float(hp_cfg.get("risk_weight", 0.30 if is_warmsac else 0.25)),
            reward_scale=float(hp_cfg.get("reward_scale", 0.05)),
            seed=seed,
            fixed_alpha=float(hp_cfg.get("alpha", 0.10)),
            lr=lr, device=dev,
        )
        buf = ReplayBuffer(OBS_DIM, 3, seed=seed)
        norm = RunningObsNorm(OBS_DIM)
        if is_warmsac:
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
        if ckpt_path is not None:
            save_ckpt(ckpt_path, key, seed, hp_cfg, agent.policy.state_dict(), norm)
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
        if ckpt_path is not None:
            save_ckpt(ckpt_path, key, seed, hp_cfg, ac.state_dict(), norm)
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
        if ckpt_path is not None:
            save_ckpt(ckpt_path, key, seed, hp_cfg, actor.state_dict(), norm)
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
        """各算法通用的验证确定性动作闭包。"""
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
    if ckpt_path is not None:
        save_ckpt(ckpt_path, key, seed, hp_cfg, q_net.state_dict(), norm)
    return ActorPolicyWrapper("qrdqn_adaptive", _det), rewards_hist, mon.summary()


