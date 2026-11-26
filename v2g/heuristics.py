"""启发式与进化算法家族及 Imp-5 健康包络引导混合进化算法 (MemeticHealthPSODE)。

包含五种同口径闭环优化策略（共享 ``LinearPolicy`` 接口，只读观测 ``ObsIndex``）：
1. ``PSO``：标准粒子群优化（全局+个体最优速度更新）；
2. ``GA``：实数编码遗传算法（锦标赛选择 + BLX-alpha 交叉 + 高斯变异）；
3. ``DE``：差分进化算法（DE/rand/1/bin）；
4. ``SA``：模拟退火算法（指数退温 + 高斯邻域扰动）；
5. ``MemeticHealthPSODE``（**Imp-5**）：针对标准启发式算法在 69 维策略空间盲搜、
   不感知边际老化价且易早熟收敛的痛点，提出：
   - 物理健康先验初始化（以价格—边际老化价差额与离站缺口为引导初值）；
   - PSO 社会学习与 DE/current-to-pbest 差分变异协同演化；
   - 精英解坐标局部搜索（Memetic 局部精修）。
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .env import OBS_DIM, ObsIndex, V2GEnv
from .model import Action
from .policy import action_bounds


class LinearControlPolicy:
    """与 CEM 同结构的线性控制策略：``raw = tanh(W @ obs + b)``。"""

    def __init__(self, name: str = "heuristic", obs_dim: int = OBS_DIM):
        self.name = name
        self.obs_dim = int(obs_dim)
        self.n_param = 3 * self.obs_dim + 3
        self.W = np.zeros((3, self.obs_dim), dtype=float)
        self.b = np.zeros(3, dtype=float)

    def set_vector(self, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=float).ravel()
        if v.size != self.n_param:
            raise ValueError(f"参数维度不匹配: 期望 {self.n_param}, 实际 {v.size}")
        self.W = v[:3 * self.obs_dim].reshape(3, self.obs_dim)
        self.b = v[3 * self.obs_dim:]

    def get_vector(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b])

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if hi <= lo + 1e-9:
            return Action(lo, 0.0, 0.0)

        raw = np.tanh(self.W @ np.asarray(obs, dtype=float) + self.b)
        base = lo + 0.5 * (raw[0] + 1.0) * (hi - lo)
        up = max(0.0, float(raw[1])) * (base - lo)
        dn = max(0.0, float(raw[2])) * (hi - base)
        return Action(float(base), float(up), float(dn))


def health_prior_vector(obs_dim: int = OBS_DIM) -> np.ndarray:
    """构造物理健康先验参数向量：低价/缺口时充电，高价且老化便宜时少量放电并适度报备用。"""
    W = np.zeros((3, obs_dim), dtype=float)
    b = np.zeros(3, dtype=float)
    # 通道 0 (base): 缺口正反馈、电价负反馈、边际老化价抑制过度放电
    W[0, ObsIndex.PRICE] = -2.2
    W[0, ObsIndex.GAP_TOTAL] = 3.0
    W[0, ObsIndex.MAX_GAP] = 1.5
    W[0, ObsIndex.MARGINAL_PRICE] = -0.8
    W[0, ObsIndex.PV] = 0.8
    b[0] = 0.6
    # 通道 1/2 (up/dn 备用比例): 保守适度申报以防高额 AGC 吞吐折旧
    W[1, ObsIndex.PRICE] = 0.4
    W[1, ObsIndex.MARGINAL_PRICE] = -0.5
    b[1] = 0.1
    W[2, ObsIndex.PRICE] = -0.4
    W[2, ObsIndex.MARGINAL_PRICE] = -0.5
    b[2] = 0.1
    return np.concatenate([W.ravel(), b])


def evaluate_vector(env: V2GEnv, policy: LinearControlPolicy, vec: np.ndarray,
                    seed: int) -> float:
    policy.set_vector(vec)
    obs = env.reset(seed=seed)
    total = 0.0
    done = False
    while not done:
        obs, reward, done, _ = env.step(policy.act(obs))
        total += reward
    return float(total)


def train_pso(env: V2GEnv, seed: int = 0, pop_size: int = 12,
              iters: int = 15, w_inertia: float = 0.72,
              c1: float = 1.49, c2: float = 1.49) -> Tuple[LinearControlPolicy, List[float]]:
    """标准粒子群优化 (PSO)。"""
    policy = LinearControlPolicy(name="pso")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    pos = rng.uniform(-1.5, 1.5, size=(pop_size, dim))
    vel = rng.uniform(-0.3, 0.3, size=(pop_size, dim))
    pbest_pos = pos.copy()
    pbest_val = np.array([evaluate_vector(env, policy, p, seed) for p in pos])
    g_idx = int(np.argmax(pbest_val))
    gbest_pos = pbest_pos[g_idx].copy()
    gbest_val = float(pbest_val[g_idx])
    curve = [gbest_val]

    for _ in range(iters):
        r1 = rng.rand(pop_size, dim)
        r2 = rng.rand(pop_size, dim)
        vel = (
            w_inertia * vel
            + c1 * r1 * (pbest_pos - pos)
            + c2 * r2 * (gbest_pos[None, :] - pos)
        )
        vel = np.clip(vel, -1.0, 1.0)
        pos = np.clip(pos + vel, -4.0, 4.0)
        for i in range(pop_size):
            val = evaluate_vector(env, policy, pos[i], seed)
            if val > pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = pos[i].copy()
                if val > gbest_val:
                    gbest_val = val
                    gbest_pos = pos[i].copy()
        curve.append(gbest_val)

    policy.set_vector(gbest_pos)
    return policy, curve


def train_ga(env: V2GEnv, seed: int = 0, pop_size: int = 12,
             generations: int = 15, mut_rate: float = 0.15,
             mut_std: float = 0.35) -> Tuple[LinearControlPolicy, List[float]]:
    """实数编码遗传算法 (GA)：精英保留 + 锦标赛选择 + BLX 交叉 + 高斯变异。"""
    policy = LinearControlPolicy(name="ga")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    pop = rng.uniform(-1.5, 1.5, size=(pop_size, dim))
    scores = np.array([evaluate_vector(env, policy, p, seed) for p in pop])
    best_idx = int(np.argmax(scores))
    best_vec = pop[best_idx].copy()
    best_val = float(scores[best_idx])
    curve = [best_val]

    def _tour():
        a, b = rng.randint(0, pop_size, size=2)
        return pop[a] if scores[a] >= scores[b] else pop[b]

    for _ in range(generations):
        order = np.argsort(scores)[::-1]
        next_pop = [pop[order[0]].copy(), pop[order[1]].copy()]  # 2 个精英
        while len(next_pop) < pop_size:
            p1, p2 = _tour(), _tour()
            alpha = rng.uniform(-0.2, 1.2, size=dim)
            child = alpha * p1 + (1.0 - alpha) * p2
            mask = rng.rand(dim) < mut_rate
            child[mask] += rng.normal(0.0, mut_std, size=int(mask.sum()))
            next_pop.append(np.clip(child, -4.0, 4.0))
        pop = np.asarray(next_pop)
        scores = np.array([evaluate_vector(env, policy, p, seed) for p in pop])
        idx = int(np.argmax(scores))
        if scores[idx] > best_val:
            best_val = float(scores[idx])
            best_vec = pop[idx].copy()
        curve.append(best_val)

    policy.set_vector(best_vec)
    return policy, curve


def train_de(env: V2GEnv, seed: int = 0, pop_size: int = 12,
             generations: int = 15, f_scale: float = 0.6,
             cr: float = 0.7) -> Tuple[LinearControlPolicy, List[float]]:
    """差分进化算法 (DE/rand/1/bin)。"""
    policy = LinearControlPolicy(name="de")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    pop = rng.uniform(-1.5, 1.5, size=(pop_size, dim))
    scores = np.array([evaluate_vector(env, policy, p, seed) for p in pop])
    best_idx = int(np.argmax(scores))
    best_vec = pop[best_idx].copy()
    best_val = float(scores[best_idx])
    curve = [best_val]

    for _ in range(generations):
        for i in range(pop_size):
            idxs = [j for j in range(pop_size) if j != i]
            r1, r2, r3 = rng.choice(idxs, size=3, replace=False)
            mutant = np.clip(pop[r1] + f_scale * (pop[r2] - pop[r3]), -4.0, 4.0)
            cross = rng.rand(dim) < cr
            cross[rng.randint(0, dim)] = True
            trial = np.where(cross, mutant, pop[i])
            val = evaluate_vector(env, policy, trial, seed)
            if val >= scores[i]:
                pop[i] = trial
                scores[i] = val
                if val > best_val:
                    best_val = val
                    best_vec = trial.copy()
        curve.append(best_val)

    policy.set_vector(best_vec)
    return policy, curve


def train_sa(env: V2GEnv, seed: int = 0, steps: int = 120,
             t0: float = 25.0, t_min: float = 0.2) -> Tuple[LinearControlPolicy, List[float]]:
    """模拟退火算法 (SA)。"""
    policy = LinearControlPolicy(name="sa")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    curr = rng.uniform(-1.0, 1.0, size=dim)
    curr_val = evaluate_vector(env, policy, curr, seed)
    best = curr.copy()
    best_val = curr_val
    curve = [best_val]
    decay = (t_min / t0) ** (1.0 / max(1, steps - 1))
    temp = t0

    for _ in range(steps):
        cand = curr.copy()
        # 每次扰动约 15% 维度
        mask = rng.rand(dim) < 0.15
        if not mask.any():
            mask[rng.randint(0, dim)] = True
        cand[mask] += rng.normal(0.0, 0.35, size=int(mask.sum()))
        cand = np.clip(cand, -4.0, 4.0)
        cand_val = evaluate_vector(env, policy, cand, seed)
        delta = cand_val - curr_val
        if delta >= 0.0 or rng.rand() < math.exp(max(-40.0, delta / max(1e-6, temp))):
            curr = cand
            curr_val = cand_val
            if curr_val > best_val:
                best_val = curr_val
                best = curr.copy()
        temp *= decay
        curve.append(best_val)

    policy.set_vector(best)
    return policy, curve


def train_memetic_health_psode(
    env: V2GEnv, seed: int = 0, pop_size: int = 12, iters: int = 15
) -> Tuple[LinearControlPolicy, List[float]]:
    """Imp-5：健康包络引导混合进化算法 (MemeticHealthPSODE)。

    针对标准 PSO/GA/DE 盲搜高维动作容易碰撞安全投影和忽视边际老化价的问题：
    1. 使用物理健康先验向量 ``health_prior_vector()`` 引导一半初始种群；
    2. 结合自适应惯性权重的 PSO 更新与 DE/current-to-pbest 差分变异；
    3. 每代对最优解沿关键物理坐标（电价、缺口、边际老化、截距）做局部 Memetic 精修。
    """
    policy = LinearControlPolicy(name="memetic_psode")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    prior = health_prior_vector(policy.obs_dim)

    pop = np.zeros((pop_size, dim), dtype=float)
    n_guided = pop_size // 2
    for i in range(n_guided):
        pop[i] = np.clip(prior + rng.normal(0.0, 0.35 * (i / max(1, n_guided)), size=dim), -4.0, 4.0)
    for i in range(n_guided, pop_size):
        pop[i] = rng.uniform(-1.5, 1.5, size=dim)

    vel = rng.normal(0.0, 0.2, size=(pop_size, dim))
    pbest = pop.copy()
    pbest_val = np.array([evaluate_vector(env, policy, p, seed) for p in pop])
    g_idx = int(np.argmax(pbest_val))
    gbest = pbest[g_idx].copy()
    gbest_val = float(pbest_val[g_idx])
    curve = [gbest_val]

    # 关键物理特征坐标（仅在局部精修阶段重点搜索，避免盲目全维搜索浪费预算）
    key_dims = [
        ObsIndex.PRICE, ObsIndex.GAP_TOTAL, ObsIndex.MARGINAL_PRICE,
        ObsIndex.PV, 3 * policy.obs_dim + 0, 3 * policy.obs_dim + 1, 3 * policy.obs_dim + 2,
    ]

    for it in range(iters):
        w = 0.85 - 0.45 * (it / max(1, iters - 1))
        for i in range(pop_size):
            if i % 2 == 0:
                # 自适应 PSO 更新
                r1, r2 = rng.rand(dim), rng.rand(dim)
                vel[i] = np.clip(
                    w * vel[i] + 1.4 * r1 * (pbest[i] - pop[i]) + 1.6 * r2 * (gbest - pop[i]),
                    -1.0, 1.0,
                )
                cand = np.clip(pop[i] + vel[i], -4.0, 4.0)
            else:
                # DE/current-to-pbest/1 保持种群多样性
                a, b = rng.choice([j for j in range(pop_size) if j != i], size=2, replace=False)
                mutant = pop[i] + 0.5 * (gbest - pop[i]) + 0.5 * (pop[a] - pop[b])
                mask = rng.rand(dim) < 0.65
                mask[rng.randint(0, dim)] = True
                cand = np.clip(np.where(mask, mutant, pop[i]), -4.0, 4.0)

            val = evaluate_vector(env, policy, cand, seed)
            pop[i] = cand
            if val > pbest_val[i]:
                pbest_val[i] = val
                pbest[i] = cand.copy()
                if val > gbest_val:
                    gbest_val = val
                    gbest = cand.copy()

        # Memetic 局部协调精修（沿关键物理权重做小步长双向试探）
        step = 0.25 * (1.0 - 0.6 * it / max(1, iters - 1))
        for d_idx in key_dims:
            for sign in (-1.0, 1.0):
                probe = gbest.copy()
                probe[d_idx] = float(np.clip(probe[d_idx] + sign * step, -4.0, 4.0))
                val = evaluate_vector(env, policy, probe, seed)
                if val > gbest_val:
                    gbest_val = val
                    gbest = probe
                    break
        curve.append(gbest_val)

    policy.set_vector(gbest)
    return policy, curve
