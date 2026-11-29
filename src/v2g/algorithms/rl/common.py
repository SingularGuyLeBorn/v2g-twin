"""RL 家族共享组件：观测归一化、动作映射与安全护盾包装。"""

from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...problem.env import OBS_DIM, ObsIndex, V2GEnv
from ...core.model import Action
from ..mpc import MPCPolicy
from ..policy import action_bounds
from ..sac import ReplayBuffer, SACAgent

class RunningObsNorm:
    """在线 Welford 观测均值/方差归一化器；评估阶段冻结统计量。"""

    def __init__(self, dim: int = OBS_DIM, clip: float = 5.0):
        """初始化计数与一二阶矩累积量。"""
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.ones(dim, dtype=np.float64)
        self.count = 1.0
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        """用新观测递推更新均值/方差。"""
        arr = np.asarray(x, dtype=np.float64)
        self.count += 1.0
        delta = arr - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (arr - self.mean)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """按当前统计量标准化观测。"""
        std = np.sqrt(np.maximum(self.m2 / max(1.0, self.count), 1e-4))
        z = (np.asarray(x, dtype=np.float64) - self.mean) / std
        return np.clip(z, -self.clip, self.clip).astype(np.float32)


def _to_action_continuous(u: np.ndarray, raw_obs) -> Action:
    """[-1,1]³ 连续输出 → 环境控制区间内的 Action（base/up/dn）。"""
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
    """将专家 Action 逆映射到 [-1, 1]^3 归一化动作空间（供 预热）。"""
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
    """把任意推理函数包装成环境策略接口（name + act）。"""
    act_with_topology: Optional[Callable] = None  # GNN-MAPPO 拓扑感知入口（可选）
    """统一执行端包装器，兼容 ``run_episode``；动作计算基于原始观测边界，网络输入可经归一化。"""

    def __init__(self, name: str, act_fn):
        """登记策略名与推理函数。"""
        self.name = name
        self._act_fn = act_fn

    def act(self, obs) -> Action:
        """调用推理函数返回 Action。"""
        return self._act_fn(obs)



def _shielded_to_action(u: np.ndarray, raw_obs) -> Action:
    """平滑安全护盾动作映射：存在离站缺口时屏蔽低效主动放电。"""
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
    """在验证种子集上跑确定性策略，返回平均收益（HPO 打分用）。"""
    tot = 0.0
    for vs in val_seeds:
        o = env.reset(seed=int(vs))
        done = False
        while not done:
            o, r, done, info = env.step(act_fn(o))
            tot += info.get("true_reward", r)
    return tot / max(1, len(val_seeds))




def save_ckpt(path, algo: str, seed: int, hp_cfg: dict, model_state: dict,
              norm) -> None:
    """保存训练检查点：最优权重 + 观测归一化统计 + 超参。

    权重取平台期监控恢复的最优快照（调用点保证已加载回网络）。
    用于微调复用、多种子集成、蒸馏老师与断点分析。
    """
    import torch as _torch
    _torch.save({
        "algo": str(algo),
        "seed": int(seed),
        "hp_cfg": dict(hp_cfg or {}),
        "model_state": {k: v.detach().cpu() for k, v in model_state.items()},
        "norm_mean": _torch.as_tensor(norm.mean.copy()),
        "norm_m2": _torch.as_tensor(norm.m2.copy()),
        "norm_count": int(norm.count),
    }, str(path))
