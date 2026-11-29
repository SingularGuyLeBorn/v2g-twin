"""CEM 训练循环。

策略本身保持无状态执行；只有这里允许策略与环境交互。CEM 是黑盒
优化，不冒充 DRL：它优化线性策略参数，用来验证闭环和给出对照。
"""

import numpy as np

from ..problem.env import V2GEnv
from .policy import CEMPolicy


def evaluate(env: V2GEnv, policy: CEMPolicy, seed: int) -> float:
    """在固定种子下跑一整天，返回累计真实收益（CEM 的适应度）。"""
    """跑一整天的累计奖励；同种子下各候选共享同一批场景。"""
    obs = env.reset(seed=seed)
    total = 0.0
    done = False
    while not done:
        obs, reward, done, _ = env.step(policy.act(obs))
        total += reward
    return float(total)


def train_cem(policy: CEMPolicy, env: V2GEnv, seed: int = 0,
              generations: int = 3, population: int = 4, elite=None) -> CEMPolicy:
    """交叉熵方法：采样—评估—取精英—更新高斯。"""
    if elite is None:
        elite = max(1, population // 2)
    if elite <= 0 or elite >= population:
        raise ValueError("需要 0 < elite < population")

    dim = policy.obs_dim
    n_param = 3 * dim + 3
    rng = np.random.RandomState(seed)
    mu = np.zeros(n_param)
    sigma = np.full(n_param, 0.5)

    for _ in range(generations):
        candidates = rng.normal(mu, sigma, size=(population, n_param))
        scores = []
        for cand in candidates:
            W = cand[:3 * dim].reshape(3, dim)
            b = cand[3 * dim:]
            policy.set_params(W, b)
            scores.append(evaluate(env, policy, seed))
        order = np.argsort(scores)[-elite:]
        elites = candidates[order]
        mu = elites.mean(axis=0)
        sigma = elites.std(axis=0) + 0.05

    policy.set_params(mu[:3 * dim].reshape(3, dim), mu[3 * dim:])
    return policy
