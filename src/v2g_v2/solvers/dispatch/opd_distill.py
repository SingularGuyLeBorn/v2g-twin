"""特权教师知识蒸馏（OPD）与纯行为克隆（BC）边缘学生求解器。

核心契约：
- 仅训练期教师可通过 env.privileged_context() 获知真实电池隐状态/未来真值；
- 蒸馏后的学生（OPDStudentPolicy / AnnualOPDStudentPolicy）导出为纯 NumPy 权重矩阵，
  执行期仅依赖因果 Observation，亚毫秒级边缘部署推理。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...problem.dispatch.edge_workload import ZEAConfig
from ...problem.dispatch.information_contracts import Observation
from ...problem.dispatch.instance import AnnualCoupledDispatchEnv, SingleStationDispatchEnv
from .common_rl import PlateauEscapeConfig, PlateauEscapeMonitor, RunningObsNormalizer, select_compute_device
from .param_policy import ParametricCausalPolicy
from .rl_station import _decode_station_action, _encode_station_action


class _MLPStudentNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim), nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _export_mlp_to_numpy(net: _MLPStudentNet, norm: RunningObsNormalizer) -> Dict[str, np.ndarray]:
    """将 PyTorch MLP 与冻结标准化器导出为纯 NumPy 边缘推理参数字典。"""
    sd = net.state_dict()
    return {
        "w0": sd["net.0.weight"].detach().cpu().numpy().T.copy(),
        "b0": sd["net.0.bias"].detach().cpu().numpy().copy(),
        "w2": sd["net.2.weight"].detach().cpu().numpy().T.copy(),
        "b2": sd["net.2.bias"].detach().cpu().numpy().copy(),
        "w4": sd["net.4.weight"].detach().cpu().numpy().T.copy(),
        "b4": sd["net.4.bias"].detach().cpu().numpy().copy(),
        "mean": norm.mean.astype(np.float32),
        "inv_std": (1.0 / np.sqrt(np.maximum(norm.var, 1e-6))).astype(np.float32),
        "clip": np.array([norm.clip], dtype=np.float32),
    }


def _numpy_mlp_forward(x: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    """纯 NumPy 前向推理（零 PyTorch 依赖，适合嵌入式边缘端部署）。"""
    z = np.clip((np.asarray(x, dtype=np.float32) - weights["mean"]) * weights["inv_std"], -float(weights["clip"][0]), float(weights["clip"][0]))
    h = np.maximum(0.0, z @ weights["w0"] + weights["b0"])
    h = np.maximum(0.0, h @ weights["w2"] + weights["b2"])
    return np.tanh(h @ weights["w4"] + weights["b4"])


class AnnualOPDStudentPolicy:
    """全年 10-ZEA 栈纯 NumPy 蒸馏学生策略（OPD-Distill / BC-Edge）。"""

    style = "projected"

    def __init__(self, weights: Dict[str, np.ndarray], n_zones: int = 10, name: str = "OPD-Distill") -> None:
        self.weights = weights
        self.n_zones = int(n_zones)
        self.name = name

    def act(self, obs: Observation) -> np.ndarray:
        """基于因果 Observation.global_vec 纯 NumPy 亚毫秒推理输出 [-1, 1]^(Z, 4)。"""
        u = _numpy_mlp_forward(obs.global_vec, self.weights)
        return u.reshape(self.n_zones, 4).astype(np.float64)


class StationOPDStudentPolicy:
    """单站 15 min 栈纯 NumPy 蒸馏学生策略。"""

    style = "projected"

    def __init__(self, weights: Dict[str, np.ndarray], name: str = "opd_edge_student") -> None:
        self.weights = weights
        self.name = name

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        """只读单站观测向量，纯 NumPy 推理返回 [base_kw, up_kw, dn_kw]。"""
        u = _numpy_mlp_forward(obs["obs_vec"], self.weights)
        return _decode_station_action(u, obs)


def train_annual_opd_student(
    env: AnnualCoupledDispatchEnv,
    teacher_policy: Any,
    train_days: Sequence[int],
    val_days: Sequence[int],
    n_episodes: int = 36,
    opd_mode: str = "opd",  # "opd" (DAgger 在轨特权教师蒸馏) | "bc" (纯离线行为克隆)
    teacher_action_mode: str = "physical",  # "physical" | "rl_norm"
    seed: int = 0,
) -> Tuple[AnnualOPDStudentPolicy, Dict[str, Any]]:
    """训练全年栈 OPD 蒸馏学生并导出纯 NumPy 边缘策略（支持特权教师）。"""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(True)

    obs0 = env.reset_annual(start_day_idx=int(train_days[0]), seed=int(seed))
    obs_dim = obs0.global_vec.shape[0]
    act_dim = 4 * env.n_zones
    net = _MLPStudentNet(obs_dim, act_dim, hidden=256).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=8e-4)
    norm = RunningObsNormalizer(obs_dim)
    anchor_pol = ParametricCausalPolicy(env.zeas, output_mode="rl_norm")

    buf_s: List[np.ndarray] = []
    buf_u: List[np.ndarray] = []
    tr_arr = np.asarray(list(train_days), dtype=int)

    def _teacher_norm_target(obs_cur: Observation) -> np.ndarray:
        if hasattr(teacher_policy, "set_privileged_context"):
            teacher_policy.set_privileged_context(
                env.privileged_context(horizon_slots=getattr(teacher_policy, "horizon_slots", 12))
            )
        p_t = np.asarray(teacher_policy.act(obs_cur), dtype=np.float64)
        if teacher_action_mode == "rl_norm":
            return np.clip(p_t.reshape(-1), -1.0, 1.0).astype(np.float32)
        da = obs_cur.day_ahead_slot
        vfc_cap = np.array([z.max_vfc_support_unit for z in env.zeas], dtype=np.float64)
        d_ev = p_t[:, 0] - da["p_ref_ch"]
        u0 = np.where(d_ev >= 0.0, d_ev / np.maximum(da["r_up_ch"], 1e-3), d_ev / np.maximum(da["r_down_ch"], 1e-3))
        d_sv = p_t[:, 1] - da["s_ref"]
        u1 = np.where(d_sv >= 0.0, d_sv / np.maximum(da["r_up_sv"], 1e-3), d_sv / np.maximum(da["r_down_sv"], 1e-3))
        u2 = 2.0 * (p_t[:, 2] / np.maximum(da["b_mig_bar"], 1e-3)) - 1.0
        u3 = 2.0 * (p_t[:, 3] / np.maximum(vfc_cap, 1e-3)) - 1.0
        return np.clip(np.column_stack([u0, u1, u2, u3]), -1.0, 1.0).reshape(-1).astype(np.float32)

    # 先用因果教师轨迹预热缓冲并更新归一化统计量
    for d in rng.choice(tr_arr, size=min(16, len(tr_arr)), replace=False):
        obs = env.reset_annual(start_day_idx=int(d), seed=int(seed) + int(d))
        done = False
        while not done:
            norm.update(obs.global_vec)
            u_tgt = _teacher_norm_target(obs) if teacher_policy is not None else anchor_pol.compute_norm_action(obs).reshape(-1).astype(np.float32)
            buf_s.append(obs.global_vec.copy())
            buf_u.append(u_tgt)
            obs, _, done, _, _ = env.step_rl_action(u_tgt.reshape(env.n_zones, 4))

    def _fit(n_steps: int) -> None:
        bs_all = torch.as_tensor(norm.normalize(np.array(buf_s)), device=dev)
        bu_all = torch.as_tensor(np.array(buf_u, dtype=np.float32), device=dev)
        for _ in range(n_steps):
            idx = rng.integers(0, len(buf_s), size=min(128, len(buf_s)))
            pred = net(bs_all[idx])
            loss = F.smooth_l1_loss(pred, bu_all[idx], beta=0.04)
            opt.zero_grad(); loss.backward(); opt.step()

    _fit(500)

    def _eval_val(weights: Dict[str, np.ndarray]) -> float:
        pol = AnnualOPDStudentPolicy(weights, env.n_zones)
        tot = 0.0
        last_bdl = 0.0
        env.reset_annual(start_day_idx=int(val_days[0]), seed=int(seed) + int(val_days[0]))
        for vd in val_days:
            o = env.reset_day(int(vd))
            done = False
            while not done:
                o, _, done, _, info = env.step_rl_action(pol.act(o))
                tot -= float(info["total_cost"])
                last_bdl = float(info["bdl_backlog"])
        return (tot - last_bdl * env.spec.ledger.c_bdl_backlog_cny * 72.0) / float(max(1, len(val_days)))

    if opd_mode.lower() == "bc":
        _fit(180)
        w_np = _export_mlp_to_numpy(net, norm)
        return AnnualOPDStudentPolicy(w_np, env.n_zones, name="BC-Edge"), {"mode": "bc", "val_score": _eval_val(w_np), "train_time_s": time.perf_counter() - t0}

    mon = PlateauEscapeMonitor(PlateauEscapeConfig(min_steps=12, max_steps=n_episodes, eval_every=6, patience_1=2, patience_2=2, min_delta=20.0, max_escapes=1))
    for ep in range(1, int(n_episodes) + 1):
        d = int(tr_arr[ep % len(tr_arr)])
        obs = env.reset_annual(start_day_idx=d, seed=int(seed) + ep * 13)
        beta_mix = max(0.0, 0.55 * (1.0 - float(ep) / max(1.0, 0.5 * n_episodes)))
        done = False
        while not done:
            u_tgt = _teacher_norm_target(obs) if teacher_policy is not None else anchor_pol.compute_norm_action(obs).reshape(-1).astype(np.float32)
            buf_s.append(obs.global_vec.copy()); buf_u.append(u_tgt)
            if rng.random() < beta_mix:
                u_step = u_tgt
            else:
                with torch.no_grad():
                    u_step = net(torch.as_tensor(norm.normalize(obs.global_vec), device=dev).unsqueeze(0)).squeeze(0).cpu().numpy()
            obs, _, done, _, _ = env.step_rl_action(np.clip(u_step, -1.0, 1.0).reshape(env.n_zones, 4))
        _fit(90)
        if ep % mon.cfg.eval_every == 0 or ep == n_episodes:
            w_np = _export_mlp_to_numpy(net, norm)
            dec = mon.update(ep, _eval_val(w_np), state=w_np)
            if dec.action == "escape":
                for g in opt.param_groups:
                    g["lr"] *= 0.5
            elif dec.action == "stop":
                break

    best_w = mon.best_state if mon.best_state is not None else _export_mlp_to_numpy(net, norm)
    return AnnualOPDStudentPolicy(best_w, env.n_zones, name="OPD-Distill"), {**mon.summary(), "mode": "opd", "train_time_s": time.perf_counter() - t0}


def train_station_opd_student(
    env: SingleStationDispatchEnv,
    teacher_policy: Any,
    train_seeds: Sequence[int] = (0, 1, 2),
    val_seeds: Sequence[int] = (100, 101),
    n_episodes: int = 16,
    seed: int = 0,
) -> Tuple[StationOPDStudentPolicy, Dict[str, Any]]:
    """训练单站 15 min OPD 蒸馏学生并导出纯 NumPy 策略。"""
    assert set(train_seeds).isdisjoint(set(val_seeds))
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = select_compute_device(True)
    net = _MLPStudentNet(22, 3, hidden=128).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    norm = RunningObsNormalizer(22)
    bs_list, bu_list = [], []

    for ep in range(int(n_episodes)):
        obs = env.reset(seed=int(train_seeds[ep % len(train_seeds)]))
        done = False
        beta = max(0.0, 0.5 * (1.0 - float(ep) / max(1.0, 0.6 * n_episodes)))
        while not done:
            norm.update(obs["obs_vec"])
            u_t = _encode_station_action(teacher_policy.act(obs), obs)
            bs_list.append(obs["obs_vec"].copy()); bu_list.append(u_t)
            if rng.random() < beta:
                act_step = _decode_station_action(u_t, obs)
            else:
                with torch.no_grad():
                    u_s = net(torch.as_tensor(norm.normalize(obs["obs_vec"]), device=dev).unsqueeze(0)).squeeze(0).cpu().numpy()
                act_step = _decode_station_action(u_s, obs)
            obs, _, done, _, _ = env.step(act_step)
        bs_t = torch.as_tensor(norm.normalize(np.array(bs_list)), device=dev)
        bu_t = torch.as_tensor(np.array(bu_list, dtype=np.float32), device=dev)
        for _ in range(25):
            idx = rng.integers(0, len(bs_list), size=min(64, len(bs_list)))
            loss = F.smooth_l1_loss(net(bs_t[idx]), bu_t[idx], beta=0.08)
            opt.zero_grad(); loss.backward(); opt.step()

    w_np = _export_mlp_to_numpy(net, norm)
    pol = StationOPDStudentPolicy(w_np)
    val_r = []
    for s in val_seeds:
        o = env.reset(seed=int(s))
        done, sr = False, 0.0
        while not done:
            o, r, done, _, _ = env.step(pol.act(o))
            sr += float(r)
        val_r.append(sr)
    return pol, {"val_reward": float(np.mean(val_r))}
