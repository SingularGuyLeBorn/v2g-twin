"""P3 强化学习与自适应超参优化通用底座（单一实现，全家族共享）。

核心特性：
- tanh_squashed_log_prob 提供精确雅可比修正的对数概率计算；
- UnifiedReplayBuffer 显式记录 (a_raw, a_exec)，适配护盾内置 MDP 语义；
- 训练/验证种子与日期相互独立；eval 阶段冻结 RunningObsNormalizer 统计量；
- 提供统一的 RunningObsNormalizer 与 PlateauEscapeMonitor 实现。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def select_compute_device(prefer_cuda: bool = True) -> torch.device:
    """优先使用可用 CUDA GPU，否则回退至 CPU。"""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RunningObsNormalizer:
    """在线 Welford 均值/方差标准化器（训练期更新，评估期严格冻结以满足因果性）。"""

    def __init__(self, obs_dim: int, clip: float = 6.0) -> None:
        self.obs_dim = int(obs_dim)
        self.clip = float(clip)
        self.mean = np.zeros(self.obs_dim, dtype=np.float64)
        self.var = np.ones(self.obs_dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, batch_obs: np.ndarray) -> None:
        """仅在训练期调用，增量更新 Welford 统计量。"""
        arr = np.asarray(batch_obs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        batch_mean = arr.mean(axis=0)
        batch_var = arr.var(axis=0)
        batch_count = arr.shape[0]
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total_count
        m_prev = self.var * self.count
        m_batch = batch_var * batch_count
        m2 = m_prev + m_batch + (delta ** 2) * self.count * batch_count / total_count
        self.var = m2 / max(total_count, 1e-6)
        self.count = total_count

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """只读标准化（评估期冻结统计量），并裁剪到 [-clip, clip]。"""
        return np.clip((obs - self.mean) / np.sqrt(self.var + 1e-6), -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> Dict[str, np.ndarray]:
        """导出统计量字典以供检查点保存。"""
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": np.array([self.count], dtype=np.float64)}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        """从检查点恢复标准化统计量。"""
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.var = np.asarray(state["var"], dtype=np.float64).copy()
        self.count = float(state["count"][0])


class UnifiedReplayBuffer:
    """统一离策略经验回放池：同时记录策略原始动作 a_raw 与护盾投影动作 a_exec。"""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 120_000) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act_raw = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.act_exec = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)
        self.anchor = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        obs: np.ndarray,
        act_raw: np.ndarray,
        act_exec: np.ndarray,
        rew: float,
        next_obs: np.ndarray,
        done: bool,
        anchor: Optional[np.ndarray] = None,
    ) -> None:
        """写入一条转移样本，独立存储策略原始动作 a_raw 与护盾执行动作 a_exec。"""
        idx = self.ptr % self.capacity
        self.obs[idx] = obs
        self.act_raw[idx] = act_raw
        self.act_exec[idx] = act_exec
        self.rew[idx, 0] = float(rew)
        self.next_obs[idx] = next_obs
        self.done[idx, 0] = 1.0 if done else 0.0
        if anchor is not None:
            self.anchor[idx] = anchor
        self.ptr += 1
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        """均匀随机采样一个批次。"""
        idx = rng.integers(0, self.size, size=min(int(batch_size), self.size))
        return {
            "obs": self.obs[idx],
            "act_raw": self.act_raw[idx],
            "act_exec": self.act_exec[idx],
            "rew": self.rew[idx],
            "next_obs": self.next_obs[idx],
            "done": self.done[idx],
            "anchor": self.anchor[idx],
        }


def tanh_squashed_gaussian_sample_and_logp(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """无偏 tanh-Squashed 高斯采样与精确 Jacobian 对数概率。

    返回:
        (action_tanh, pre_tanh_u, log_prob_sum)
    """
    std = torch.exp(torch.clamp(log_std, -5.0, 2.0))
    if deterministic:
        u = mu
    else:
        u = mu + std * torch.randn_like(mu)
    a = torch.tanh(u)
    # 精确 Jacobian: log p(a) = log N(u; mu, std) - sum(log(1 - tanh(u)^2 + eps))
    gauss_lp = -0.5 * (((u - mu) / (std + 1e-8)) ** 2 + 2.0 * torch.log(std + 1e-8) + math.log(2.0 * math.pi))
    jac = torch.log(torch.clamp(1.0 - a * a, min=1e-6))
    logp = (gauss_lp - jac).sum(dim=-1, keepdim=True)
    return a, u, logp


def tanh_squashed_log_prob_at(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    action_tanh: torch.Tensor,
) -> torch.Tensor:
    """给定已执行 [-1, 1] tanh 动作，通过 atanh 反解并在边界安全裁剪计算精确 log_prob。"""
    std = torch.exp(torch.clamp(log_std, -5.0, 2.0))
    a_clamped = torch.clamp(action_tanh, -0.9999, 0.9999)
    u = torch.atanh(a_clamped)
    gauss_lp = -0.5 * (((u - mu) / (std + 1e-8)) ** 2 + 2.0 * torch.log(std + 1e-8) + math.log(2.0 * math.pi))
    jac = torch.log(torch.clamp(1.0 - a_clamped * a_clamped, min=1e-6))
    return (gauss_lp - jac).sum(dim=-1, keepdim=True)


def compute_quantile_huber_loss(
    pred_quantiles: torch.Tensor,
    target_quantiles: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """计算分布式分位数 Critic 的 Quantile-Huber 损失（供 CVaR-SAC 共享）。"""
    diff = target_quantiles.unsqueeze(1) - pred_quantiles.unsqueeze(2)
    abs_diff = torch.abs(diff)
    huber = torch.where(abs_diff <= kappa, 0.5 * diff ** 2, kappa * (abs_diff - 0.5 * kappa))
    indicator = (diff.detach() < 0.0).float()
    weight = torch.abs(taus.view(1, -1, 1) - indicator)
    return (weight * huber).mean()


@dataclass(frozen=True)
class PlateauEscapeConfig:
    """两阶段平台期探测与逃逸收敛监控器配置。"""

    min_steps: int = 30
    max_steps: int = 500
    eval_every: int = 10
    patience_1: int = 3
    patience_2: int = 3
    min_delta: float = 0.5
    max_escapes: int = 2
    ema_alpha: float = 0.55
    maximize: bool = True


@dataclass
class ConvergenceDecision:
    """验证评估后的收敛裁决结果。"""

    action: str  # "continue" | "escape" | "stop"
    is_best: bool
    score: float
    ema_score: float
    best_score: float
    escapes_used: int
    stall_windows: int
    reason: str = ""


class PlateauEscapeMonitor:
    """通用两阶段平台期逃逸监控器（供 RL、EA、OPD 共用）。"""

    def __init__(self, cfg: Optional[PlateauEscapeConfig] = None) -> None:
        self.cfg = cfg or PlateauEscapeConfig()
        self.best_score: float = -math.inf if self.cfg.maximize else math.inf
        self.best_step: int = -1
        self.best_state: Any = None
        self.ema_score: Optional[float] = None
        self.stall_windows: int = 0
        self.escapes_used: int = 0
        self.trace: List[Dict[str, Any]] = []
        self.stop_reason: str = "running"

    def _improved(self, score: float, ref: float) -> bool:
        return (score > ref + self.cfg.min_delta) if self.cfg.maximize else (score < ref - self.cfg.min_delta)

    def _better(self, score: float, ref: float) -> bool:
        return (score > ref) if self.cfg.maximize else (score < ref)

    def update(self, step: int, val_score: float, state: Any = None) -> ConvergenceDecision:
        """记录一次验证集得分并裁决继续 / 逃逸重加热 / 停机。"""
        score = float(val_score)
        self.ema_score = score if self.ema_score is None else (self.cfg.ema_alpha * score + (1.0 - self.cfg.ema_alpha) * self.ema_score)
        is_best = self._better(score, self.best_score)
        gain = self._improved(score, self.best_score) or (self.best_step < 0)
        if is_best:
            self.best_score = score
            self.best_step = int(step)
            if state is not None:
                self.best_state = state

        if gain:
            self.stall_windows = 0
        elif step >= self.cfg.min_steps:
            self.stall_windows += 1

        action, reason = "continue", "improving" if gain else "monitoring"
        if step >= self.cfg.max_steps:
            action, reason = "stop", "max_budget_reached"
            self.stop_reason = reason
        elif step >= self.cfg.min_steps:
            if self.escapes_used < self.cfg.max_escapes and self.stall_windows >= self.cfg.patience_1:
                self.escapes_used += 1
                self.stall_windows = 0
                action, reason = "escape", f"plateau_escape_{self.escapes_used}"
            elif self.escapes_used >= self.cfg.max_escapes and self.stall_windows >= self.cfg.patience_2:
                action, reason = "stop", "post_escape_plateau_converged"
                self.stop_reason = reason

        self.trace.append({"step": int(step), "score": score, "ema": self.ema_score, "action": action})
        return ConvergenceDecision(action, is_best, score, self.ema_score, self.best_score, self.escapes_used, self.stall_windows, reason)

    def summary(self) -> Dict[str, Any]:
        """导出收敛过程摘要。"""
        return {
            "best_score": self.best_score,
            "best_step": self.best_step,
            "escapes_used": self.escapes_used,
            "stop_reason": self.stop_reason,
            "n_evals": len(self.trace),
        }


class AdaptiveHPO:
    """拉丁超立方初探 + 精英邻域精搜的训练/验证集超参优化器。"""

    def __init__(self, space: Dict[str, Tuple[float, float, str]], seed: int = 0) -> None:
        self.space = space
        self.rng = np.random.default_rng(int(seed))
        self.history: List[Dict[str, Any]] = []

    def sample_lhs(self, n: int) -> List[Dict[str, float]]:
        """生成 n 个分层拉丁超立方配置样本。"""
        keys = list(self.space.keys())
        perms = {k: self.rng.permutation(n) for k in keys}
        configs: List[Dict[str, float]] = []
        for i in range(n):
            cfg: Dict[str, float] = {}
            for k in keys:
                lo, hi, scale = self.space[k]
                u = (float(perms[k][i]) + float(self.rng.random())) / float(n)
                if scale == "log":
                    cfg[k] = float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
                else:
                    cfg[k] = float(lo + u * (hi - lo))
            configs.append(cfg)
        return configs

    def search(self, eval_fn: Callable[[Dict[str, float]], float], n_init: int = 6, n_refine: int = 4) -> Dict[str, Any]:
        """在给定验证评估函数 eval_fn 上寻优，返回最优超参。"""
        best_cfg: Optional[Dict[str, float]] = None
        best_score = -math.inf
        for cfg in self.sample_lhs(n_init):
            sc = float(eval_fn(cfg))
            self.history.append({"cfg": cfg, "score": sc})
            if sc > best_score:
                best_score, best_cfg = sc, dict(cfg)
        assert best_cfg is not None
        for _ in range(n_refine):
            cand = dict(best_cfg)
            for k, (lo, hi, scale) in self.space.items():
                jitter = float(self.rng.normal(0.0, 0.15))
                if scale == "log":
                    cand[k] = float(np.clip(cand[k] * math.exp(jitter), lo, hi))
                else:
                    cand[k] = float(np.clip(cand[k] + jitter * (hi - lo), lo, hi))
            sc = float(eval_fn(cand))
            self.history.append({"cfg": cand, "score": sc})
            if sc > best_score:
                best_score, best_cfg = sc, cand
        return {"best_cfg": best_cfg, "best_score": best_score, "trials": len(self.history)}
