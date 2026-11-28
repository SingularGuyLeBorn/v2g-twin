"""Rollout 原语：单 episode 执行与收益 CVaR 统计。

算法层与编排层共用的最小执行循环，不含任何策略实现。
"""

import numpy as np

from .env import V2GEnv


def run_episode(env: V2GEnv, policy, reset: bool = True) -> None:
    """跑完一天；环境和策略都由调用方提供。"""
    obs = env.reset(seed=env.seed) if reset else env._observation()
    done = False
    while not done:
        obs, _, done, _ = env.step(policy.act(obs))


def cvar(values, alpha: float = 0.1) -> float:
    """收益（或奖励）下尾 CVaR；alpha=0.1 表示最差 10% 的均值。"""
    x = np.sort(np.asarray(values, dtype=float))
    k = max(1, int(np.ceil(alpha * len(x))))
    return float(x[:k].mean())
