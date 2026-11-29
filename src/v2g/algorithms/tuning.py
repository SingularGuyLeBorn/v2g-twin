"""Method-A & Method-B：无预设死上限的平台期逃逸收敛判定器与三集防泄漏多超参寻优器（HPO）。

核心设计：
1. ``PlateauEscapeMonitor``：彻底取消固定 Epoch/Episode 盲停。
   - 先设定宽裕的防死循环上界 ``max_steps``，按 ``eval_every`` 在验证集上采样；
   - 一阶停滞时**不直接早停**，而是发出 ``action="escape"`` 指令，触发学习率退火/回火重启
     或探索重加热（``WarmRestart / Re-heat``），观察能否突破平台期冲出二次上升；
   - 只有经历 ``max_escapes`` 次平台期逃逸重探后仍无验证集突破，才判定真正收敛并返回最佳检查点。
2. ``AdaptiveHPO``：零外部依赖的拉丁超立方初探 + Top-K 局部贝叶斯/精英邻域精搜。
   - 严格隔离 ``train_seeds``（训练）-> ``val_seeds``（选优/早停）-> ``test_seeds``（终评），
     确保不在测试集上调超参。
"""

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PlateauEscapeConfig:
    """平台期逃逸收敛监控的配置。

    两阶段判定：连续 ``patience_1`` 个评估窗无显著改进（> ``min_delta``）判入
    平台期，触发一次"逃逸"（学习率/探索扰动重启）；逃逸 ``max_escapes`` 次后
    再无改进即收敛停机。用 EMA 平滑分数防抖。
    """

    min_steps: int = 80        # 至少训练这么多步才允许判定收敛
    max_steps: int = 2000      # 步数硬上限
    eval_every: int = 40       # 每隔多少步在验证集上打分一次
    patience_1: int = 3        # 第一阶段：连续几个窗口无改进判入平台期
    patience_2: int = 3        # 第二阶段：逃逸后连续几个窗口无改进判收敛
    min_delta: float = 1.5     # 显著改进的最小幅度
    max_escapes: int = 2       # 最多逃逸次数
    ema_alpha: float = 0.55    # 分数 EMA 平滑系数
    maximize: bool = True      # True=分数越大越好（收益），False=越小越好（误差）


@dataclass
class ConvergenceDecision:
    """一次验证评估后的收敛裁决。"""

    action: str  # "continue" 继续训练 | "escape" 触发逃逸扰动 | "stop" 收敛停机
    is_best: bool
    score: float
    ema_score: float
    best_score: float
    escapes_used: int
    stall_windows: int
    reason: str = ""


class PlateauEscapeMonitor:
    """两阶段平台期探测与逃逸收敛监控器。"""

    def __init__(self, cfg: Optional[PlateauEscapeConfig] = None):
        self.cfg = cfg or PlateauEscapeConfig()
        self.best_score: float = -math.inf if self.cfg.maximize else math.inf
        self.best_step: int = -1
        self.best_state: Any = None
        self.ema_score: Optional[float] = None
        self.stall_windows: int = 0
        self.escapes_used: int = 0
        self.trace: List[Dict[str, Any]] = []
        self.escape_events: List[Dict[str, Any]] = []
        self.stop_reason: str = "running"

    def _improved(self, score: float, ref: float) -> bool:
        if self.cfg.maximize:
            return score > ref + self.cfg.min_delta
        return score < ref - self.cfg.min_delta

    def _is_better_raw(self, score: float, ref: float) -> bool:
        return (score > ref) if self.cfg.maximize else (score < ref)

    def update(self, step: int, val_score: float, state: Any = None) -> ConvergenceDecision:
        score = float(val_score)
        if self.ema_score is None:
            self.ema_score = score
        else:
            a = self.cfg.ema_alpha
            self.ema_score = a * score + (1.0 - a) * self.ema_score

        is_best = self._is_better_raw(score, self.best_score)
        ref = self.best_score
        meaningful_gain = self._improved(score, ref) or (self.best_step < 0)

        if is_best:
            self.best_score = score
            self.best_step = int(step)
            if state is not None:
                self.best_state = state

        if meaningful_gain:
            self.stall_windows = 0
        elif step >= self.cfg.min_steps:
            self.stall_windows += 1

        action = "continue"
        reason = "improving" if meaningful_gain else "monitoring"

        if step >= self.cfg.max_steps:
            action = "stop"
            reason = "max_budget_reached"
            self.stop_reason = reason
        elif step >= self.cfg.min_steps:
            if self.escapes_used < self.cfg.max_escapes and self.stall_windows >= self.cfg.patience_1:
                self.escapes_used += 1
                self.stall_windows = 0
                action = "escape"
                reason = f"plateau_escape_probe_{self.escapes_used}"
                self.escape_events.append({
                    "step": int(step),
                    "probe_id": self.escapes_used,
                    "val_score": round(score, 4),
                    "best_so_far": round(self.best_score, 4),
                })
            elif self.escapes_used >= self.cfg.max_escapes and self.stall_windows >= self.cfg.patience_2:
                action = "stop"
                reason = f"converged_after_{self.escapes_used}_escapes"
                self.stop_reason = reason

        self.trace.append({
            "step": int(step),
            "val_score": round(score, 4),
            "ema_score": round(self.ema_score, 4),
            "best_score": round(self.best_score, 4),
            "action": action,
            "escapes_used": self.escapes_used,
        })
        return ConvergenceDecision(
            action=action,
            is_best=is_best,
            score=score,
            ema_score=float(self.ema_score),
            best_score=float(self.best_score),
            escapes_used=self.escapes_used,
            stall_windows=self.stall_windows,
            reason=reason,
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "best_score": round(float(self.best_score), 4),
            "best_step": self.best_step,
            "escapes_used": self.escapes_used,
            "escape_events": list(self.escape_events),
            "stop_reason": self.stop_reason,
            "n_evals": len(self.trace),
        }


def _decode_param(spec: Tuple[Any, ...], u: float) -> Any:
    kind = spec[0]
    u = float(np.clip(u, 0.0, 0.999999))
    if kind == "uniform":
        lo, hi = float(spec[1]), float(spec[2])
        return lo + u * (hi - lo)
    if kind == "log_uniform":
        lo, hi = math.log(float(spec[1])), math.log(float(spec[2]))
        return math.exp(lo + u * (hi - lo))
    if kind == "int":
        lo, hi = int(spec[1]), int(spec[2])
        return int(min(hi, lo + int(u * (hi - lo + 1))))
    if kind == "choice":
        opts = list(spec[1])
        return opts[int(min(len(opts) - 1, int(u * len(opts))))]
    raise ValueError(f"Unknown param spec kind: {kind}")


def _encode_param(spec: Tuple[Any, ...], val: Any) -> float:
    kind = spec[0]
    if kind == "uniform":
        lo, hi = float(spec[1]), float(spec[2])
        return float(np.clip((float(val) - lo) / max(1e-12, hi - lo), 0.0, 1.0))
    if kind == "log_uniform":
        lo, hi = math.log(float(spec[1])), math.log(float(spec[2]))
        return float(np.clip((math.log(float(val)) - lo) / max(1e-12, hi - lo), 0.0, 1.0))
    if kind == "int":
        lo, hi = int(spec[1]), int(spec[2])
        return float(np.clip((int(val) - lo + 0.5) / max(1.0, hi - lo + 1), 0.0, 1.0))
    if kind == "choice":
        opts = list(spec[1])
        idx = opts.index(val) if val in opts else 0
        return (idx + 0.5) / max(1, len(opts))
    return 0.5


def lhs_configs(
    space: Dict[str, Tuple[Any, ...]],
    n_samples: int,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """拉丁超立方采样，保证超参数空间在低评估次数下均匀覆盖。"""
    rng = np.random.RandomState(seed)
    keys = list(space.keys())
    n = max(1, int(n_samples))
    u_mat = np.zeros((n, len(keys)), dtype=float)
    for j in range(len(keys)):
        perm = rng.permutation(n)
        u_mat[:, j] = (perm + rng.uniform(0.0, 1.0, size=n)) / n
    configs = []
    for i in range(n):
        cfg = {k: _decode_param(space[k], u_mat[i, j]) for j, k in enumerate(keys)}
        configs.append(cfg)
    return configs


class AdaptiveHPO:
    """两阶段严格防泄漏 HPO：拉丁超立方探索 -> Top-K 验证精英邻域精搜。"""

    def __init__(
        self,
        space: Dict[str, Tuple[Any, ...]],
        n_init: int = 4,
        n_refine: int = 2,
        seed: int = 0,
        maximize: bool = True,
    ):
        self.space = dict(space)
        self.n_init = int(n_init)
        self.n_refine = int(n_refine)
        self.seed = int(seed)
        self.maximize = bool(maximize)

    def search(
        self,
        eval_val_fn: Callable[[Dict[str, Any], int], Tuple[float, Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """运行验证集 HPO，返回最优超参、全部试验记录及统计分布。"""
        rng = np.random.RandomState(self.seed + 77)
        trials: List[Dict[str, Any]] = []
        init_cfgs = lhs_configs(self.space, self.n_init, seed=self.seed)

        for tid, cfg in enumerate(init_cfgs):
            val_score, info = eval_val_fn(cfg, tid)
            trials.append({
                "trial_id": tid,
                "phase": "lhs_init",
                "config": dict(cfg),
                "val_score": float(val_score),
                "info": info,
            })

        keys = list(self.space.keys())
        for r_idx in range(self.n_refine):
            ordered = sorted(trials, key=lambda x: x["val_score"], reverse=self.maximize)
            elites = ordered[:max(1, min(2, len(ordered)))]
            parent = elites[r_idx % len(elites)]["config"]
            child = {}
            for k in keys:
                u_base = _encode_param(self.space[k], parent[k])
                if self.space[k][0] == "choice" and rng.rand() < 0.70:
                    child[k] = parent[k]
                else:
                    u_new = float(np.clip(u_base + rng.normal(0.0, 0.18), 0.0, 0.9999))
                    child[k] = _decode_param(self.space[k], u_new)
            tid = len(trials)
            val_score, info = eval_val_fn(child, tid)
            trials.append({
                "trial_id": tid,
                "phase": "local_refine",
                "config": dict(child),
                "val_score": float(val_score),
                "info": info,
            })

        best = max(trials, key=lambda x: x["val_score"]) if self.maximize else min(trials, key=lambda x: x["val_score"])
        scores = [t["val_score"] for t in trials]
        return {
            "best_config": best["config"],
            "best_val_score": round(float(best["val_score"]), 4),
            "best_trial_id": best["trial_id"],
            "val_score_mean": round(float(np.mean(scores)), 4),
            "val_score_std": round(float(np.std(scores)), 4),
            "n_trials": len(trials),
            "trials": trials,
        }
