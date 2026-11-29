"""GRU-IQN：循环分位数隐式 Q 网络。"""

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

from .common import (ActorPolicyWrapper, RunningObsNorm,
                     _to_action_continuous, save_ckpt)
from .qrdqn import _DISCRETE_U

class _GRUIQNNet(nn.Module):
    """4 步 GRU 历史编码 + 余弦连续分位数映射（IQN） over 27 物理模板。"""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128, n_cos: int = 32):
        """GRU 编码历史序列 + 隐式分位数头（cos 基函数嵌入 τ）。"""
        super().__init__()
        self.n_cos = int(n_cos)
        self.gru = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.cos_fc = nn.Linear(n_cos, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        self.pis: torch.Tensor
        self.register_buffer("pis", torch.arange(1, n_cos + 1, dtype=torch.float32) * float(np.pi))

    def forward(self, seq_x: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
        # seq_x: (B, L, D), taus: (B, N_q)
        """序列编码后与分位数嵌入逐元素相乘，输出各动作分位数。"""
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
    ckpt_path=None):
    """循环隐状态隐式分位数网络 GRU-IQN + 平台期逃逸自适应收敛。"""
    from ..tuning import PlateauEscapeConfig, PlateauEscapeMonitor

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
        """分位数均值贪心动作。"""
        seq = torch.as_tensor(np.asarray(hist_buf)[None, ...], dtype=torch.float32, device=dev)
        with torch.no_grad():
            q_vals = q_net(seq, taus_eval).mean(dim=1).squeeze(0)
            a_idx = int(torch.argmax(q_vals).item())
        return _to_action_continuous(_DISCRETE_U[a_idx], raw_obs)

    class _SeqPolicyWrap:
        """带观测历史窗口的策略包装器（IQN 需要序列输入）。"""
        name = "gru_iqn"
        def __init__(self):
            """维护滚动观测窗。"""
            self.hist = np.zeros((seq_len, OBS_DIM), dtype=np.float32)
        def act(self, raw_obs):
            """入窗 → 序列前向 → 贪心动作。"""
            n_o = norm.normalize(raw_obs)
            self.hist = np.roll(self.hist, -1, axis=0)
            self.hist[-1] = n_o
            return _greedy_act(self.hist, raw_obs)

    eval_wrap = _SeqPolicyWrap()

    def _eval_val_seq():
        """序列策略的验证集打分。"""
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
    if ckpt_path is not None:
        save_ckpt(ckpt_path, "GRU-IQN", seed, {}, q_net.state_dict(), norm)
    return eval_wrap, rewards_hist, mon.summary()


