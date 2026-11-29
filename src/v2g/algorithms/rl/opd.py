"""OPD：特权在线策略蒸馏（慢老师 -> 边缘极速因果学生）。"""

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
from .td3 import DetActor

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
    """大模型风格在线策略蒸馏（OPD: Privileged Slow Teacher -> ~0.04 ms Causal Edge Student）。

    1. 特权慢老师（默认 24 场景 ``ScenarioTreeDROMILPPolicy(H=10, S=24)`` + 零延迟真实物理状态 ``env.privileged_observation()``）
       求解随机抗干扰最优调度（~3 ms/step，无法满足 0.5 ms 边缘硬实时约束）；
    2. 因果边缘学生（``DetActor`` + 可选 O(1) 4 步实测 AGC 滞后窗口，无矩阵求解）仅读取真实运行时的延迟/噪声 22 维观测；
    3. OPD 在学生闭环探索的真实在轨状态分布上向特权慢老师即时查询每步稠密监督信号，
       兼顾消除纯离线 BC 暴露偏差与纯 RL 高方差，纯 NumPy 推理延迟 ~0.04 ms（提速 >50× 且 0 超时）。
    """
    import math
    from ...core.model import STEPS_PER_DAY
    from ...problem.safety import project_action
    from ..solvers import (
        CausalAGCReserveMaxMILPPolicy,
        ReserveMaxMILPPolicy,
        ScenarioTreeDROMILPPolicy,
    )
    from ..tuning import PlateauEscapeConfig, PlateauEscapeMonitor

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
            """延迟感知特征的记忆窗初始化。"""
            self.hist = [0.0, 0.0, 0.0, 0.0]
            self.last_k = 999

        def encode(self, raw_obs, norm_obs: np.ndarray) -> np.ndarray:
            """编码含观测/执行延迟的历史增广特征。"""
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
        """查询特权慢老师（零延迟 + DRO 求解）的目标动作。"""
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
        """把 (学生状态, 老师动作) 存入蒸馏缓冲。"""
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
        """对学生网络做 n 步监督回归（行为克隆损失）。"""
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
        """把 torch 学生权重同步为 NumPy 推理参数（边缘部署形态）。"""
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
        """蒸馏后学生的 NumPy 确定性推理。"""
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

