"""启发式与进化算法家族及 健康包络引导混合进化算法 (MemeticHealthPSODE)。

包含五种同口径闭环优化策略（共享 ``LinearPolicy`` 接口，只读观测 ``ObsIndex``）：
1. ``PSO``：标准粒子群优化（全局+个体最优速度更新）；
2. ``GA``：实数编码遗传算法（锦标赛选择 + BLX-alpha 交叉 + 高斯变异）；
3. ``DE``：差分进化算法（DE/rand/1/bin）；
4. ``SA``：模拟退火算法（指数退温 + 高斯邻域扰动）；
5. ``MemeticHealthPSODE``：针对标准启发式算法在 69 维策略空间盲搜、
   不感知边际老化价且易早熟收敛的痛点，提出：
   - 物理健康先验初始化（以价格—边际老化价差额与离站缺口为引导初值）；
   - PSO 社会学习与 DE/current-to-pbest 差分变异协同演化；
   - 精英解坐标局部搜索（Memetic 局部精修）。
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..problem.env import OBS_DIM, ObsIndex, V2GEnv
from ..core.model import Action
from .policy import action_bounds


class LinearControlPolicy:
    """与 CEM 同结构的线性控制策略：``raw = tanh(W @ obs + b)``。"""

    def __init__(self, name: str = "heuristic", obs_dim: int = OBS_DIM):
        """初始化零向量参数；维数与观测一致。"""
        self.name = name
        self.obs_dim = int(obs_dim)
        self.n_param = 3 * self.obs_dim + 3
        self.W = np.zeros((3, self.obs_dim), dtype=float)
        self.b = np.zeros(3, dtype=float)

    def set_vector(self, vec: np.ndarray) -> None:
        """把扁平参数向量写回 W/b（进化算法每代调用）。"""
        v = np.asarray(vec, dtype=float).ravel()
        if v.size != self.n_param:
            raise ValueError(f"参数维度不匹配: 期望 {self.n_param}, 实际 {v.size}")
        self.W = v[:3 * self.obs_dim].reshape(3, self.obs_dim)
        self.b = v[3 * self.obs_dim:]

    def get_vector(self) -> np.ndarray:
        """导出扁平参数向量（交叉/变异的操作对象）。"""
        return np.concatenate([self.W.ravel(), self.b])

    def act(self, obs) -> Action:
        """执行：tanh(W·obs+b) → 功率区间映射 + 备用比例。"""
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
    """在给定种子下评估一个参数向量的日收益（进化适应度）。"""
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
    """健康包络引导混合进化算法 (MemeticHealthPSODE)。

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


def train_cma_es(env: V2GEnv, seed: int = 0, pop_size: int = 24,
                 iters: int = 30, sigma0: float = 0.5) -> Tuple[LinearControlPolicy, List[float]]:
    """完整协方差矩阵自适应进化策略 (μ/μ_w, λ)-CMA-ES。"""
    policy = LinearControlPolicy(name="cma_es")
    dim = policy.n_param
    rng = np.random.RandomState(seed)

    lam = max(8, int(pop_size))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    mu_eff = 1.0 / np.sum(weights ** 2)

    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    cs = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    mean = np.zeros(dim, dtype=float)
    sigma = float(sigma0)
    pc = np.zeros(dim, dtype=float)
    ps = np.zeros(dim, dtype=float)
    C = np.eye(dim, dtype=float)
    best_vec = mean.copy()
    best_val = evaluate_vector(env, policy, best_vec, seed)
    curve = [best_val]

    for _ in range(iters):
        eigvals, eigvecs = np.linalg.eigh(0.5 * (C + C.T))
        eigvals = np.maximum(eigvals, 1e-10)
        sqrt_C = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        invsqrt_C = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        arz = rng.randn(lam, dim)
        arx = np.clip(mean[None, :] + sigma * (arz @ sqrt_C), -4.0, 4.0)
        scores = np.array([evaluate_vector(env, policy, arx[k], seed) for k in range(lam)])
        order = np.argsort(scores)[::-1]

        if scores[order[0]] > best_val:
            best_val = float(scores[order[0]])
            best_vec = arx[order[0]].copy()
        curve.append(best_val)

        x_sel = arx[order[:mu]]
        old_mean = mean.copy()
        mean = weights @ x_sel
        y_w = (mean - old_mean) / max(1e-8, sigma)

        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * (invsqrt_C @ y_w)
        hsig = float(np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - cs) ** 2) / chi_n < 1.4 + 2.0 / (dim + 1.0))
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w

        artmp = (x_sel - old_mean[None, :]) / max(1e-8, sigma)
        C = (
            (1.0 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
            + cmu * (artmp.T @ np.diag(weights) @ artmp)
        )
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)), 0.02, 2.0))

    policy.set_vector(best_vec)
    return policy, curve


def _evaluate_multiobj(env: V2GEnv, policy: LinearControlPolicy, vec: np.ndarray,
                       seed: int) -> Tuple[float, float, float]:
    """返回双目标：(净运营成本 = 电费-备用+违约, SOH 平均损失百分点, 奖励)."""
    policy.set_vector(vec)
    obs = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, done, _ = env.step(policy.act(obs))
    net_op = (
        env.ledger["energy_cost"]
        - env.ledger["reserve_revenue"]
        + env.ledger["departure_penalty"]
        + env.ledger["violation_penalty"]
    )
    soh_loss = float(np.mean([st.damage_pct for st in env.states]))
    return float(net_op), soh_loss, float(env.ledger["reward"])


def _fast_nondominated_sort(objs: np.ndarray) -> List[List[int]]:
    """Deb 等人的快速非支配排序（均越小越好）。"""
    n = len(objs)
    S = [[] for _ in range(n)]
    dom_cnt = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            p_dom_q = bool(np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q]))
            q_dom_p = bool(np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p]))
            if p_dom_q:
                S[p].append(q)
            elif q_dom_p:
                dom_cnt[p] += 1
        if dom_cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                dom_cnt[q] -= 1
                if dom_cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def _crowding_distance(objs: np.ndarray, front: List[int]) -> Dict[int, float]:
    """NSGA-II 拥挤度：目标空间相邻点距离和，维持 Pareto 前沿多样性。"""
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist
    for m in range(objs.shape[1]):
        sf = sorted(front, key=lambda i: objs[i, m])
        dist[sf[0]] = float("inf")
        dist[sf[-1]] = float("inf")
        span = objs[sf[-1], m] - objs[sf[0], m]
        if span <= 1e-12:
            continue
        for k in range(1, len(sf) - 1):
            dist[sf[k]] += (objs[sf[k + 1], m] - objs[sf[k - 1], m]) / span
    return dist


def train_nsga2_pareto(env: V2GEnv, seed: int = 0, pop_size: int = 32,
                       generations: int = 20) -> List[Dict]:
    """NSGA-II 多目标进化：直接进化（净运营成本 vs SOH 寿命损失）非支配 Pareto 前沿。"""
    policy = LinearControlPolicy(name="nsga2")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    prior = health_prior_vector(policy.obs_dim)

    pop = np.zeros((pop_size, dim), dtype=float)
    for i in range(pop_size // 2):
        pop[i] = np.clip(prior + rng.normal(0.0, 0.45 * (i + 1) / pop_size, size=dim), -4.0, 4.0)
    for i in range(pop_size // 2, pop_size):
        pop[i] = rng.uniform(-1.5, 1.5, size=dim)

    def _eval_pop(arr):
        """批量评估种群中每个个体的双目标（成本、老化）。"""
        objs, rews = [], []
        for v in arr:
            op, sl, rw = _evaluate_multiobj(env, policy, v, seed)
            objs.append([op, sl])
            rews.append(rw)
        return np.asarray(objs, dtype=float), np.asarray(rews, dtype=float)

    objs, rews = _eval_pop(pop)

    for _ in range(generations):
        children = []
        while len(children) < pop_size:
            a, b = rng.randint(0, pop_size, size=2)
            p1 = pop[a] if np.all(objs[a] <= objs[b]) else pop[b]
            c_, d = rng.randint(0, pop_size, size=2)
            p2 = pop[c_] if np.all(objs[c_] <= objs[d]) else pop[d]
            alpha = rng.uniform(-0.2, 1.2, size=dim)
            ch = alpha * p1 + (1.0 - alpha) * p2
            mask = rng.rand(dim) < 0.15
            ch[mask] += rng.normal(0.0, 0.3, size=int(mask.sum()))
            children.append(np.clip(ch, -4.0, 4.0))
        ch_arr = np.asarray(children)
        ch_objs, ch_rews = _eval_pop(ch_arr)

        comb_pop = np.vstack([pop, ch_arr])
        comb_objs = np.vstack([objs, ch_objs])
        comb_rews = np.concatenate([rews, ch_rews])

        fronts = _fast_nondominated_sort(comb_objs)
        new_idx = []
        for f in fronts:
            if len(new_idx) + len(f) <= pop_size:
                new_idx.extend(f)
            else:
                cd = _crowding_distance(comb_objs, f)
                f_sorted = sorted(f, key=lambda i: cd[i], reverse=True)
                new_idx.extend(f_sorted[:pop_size - len(new_idx)])
                break
        pop = comb_pop[new_idx]
        objs = comb_objs[new_idx]
        rews = comb_rews[new_idx]

    fronts = _fast_nondominated_sort(objs)
    pareto_pts = []
    for idx in sorted(fronts[0], key=lambda i: objs[i, 1]):
        pareto_pts.append({
            "net_op_cost": round(float(objs[idx, 0]), 3),
            "soh_loss_pct": round(float(objs[idx, 1]), 5),
            "reward": round(float(rews[idx]), 3),
        })
    return pareto_pts


def _eval_robust_fitness(
    env: V2GEnv, policy: LinearControlPolicy, vec: np.ndarray,
    seeds: Sequence[int], cvar_pen: float = 0.20,
) -> float:
    """多验证种子鲁棒适应度（均值 - cvar_pen * 标准差），防止单种子过拟合。"""
    vals = [evaluate_vector(env, policy, vec, int(s)) for s in seeds]
    return float(np.mean(vals) - cvar_pen * np.std(vals))


def train_sa_cma_es_adaptive(
    env: V2GEnv,
    train_seeds: Sequence[int] = (0, 1),
    val_seeds: Sequence[int] = (100, 101),
    pop_size: int = 24,
    max_iters: int = 90,
    sigma0: float = 0.55,
    cvar_pen: float = 0.20,
    seed: int = 0,
):
    """代理预筛 + 多种子 CVaR 正则 + 平台期逃逸自适应 SA-CMA-ES。

    取消固定迭代次数盲停，由 ``PlateauEscapeMonitor`` 基于独立 ``val_seeds``
    动态检测平台期，并触发步长重加热（sigma re-heat）探查二次跃升。
    """
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    policy = LinearControlPolicy(name="sa_cma_es")
    dim = policy.n_param
    rng = np.random.RandomState(seed)

    lam = max(10, int(pop_size))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    mu_eff = 1.0 / np.sum(weights ** 2)
    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    cs = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    mean = health_prior_vector(policy.obs_dim) * 0.4
    sigma = float(sigma0)
    pc = np.zeros(dim, dtype=float)
    ps = np.zeros(dim, dtype=float)
    C = np.eye(dim, dtype=float)

    archive_x: List[np.ndarray] = []
    archive_y: List[float] = []
    best_vec = mean.copy()
    best_train = _eval_robust_fitness(env, policy, best_vec, train_seeds, cvar_pen)
    archive_x.append(best_vec.copy())
    archive_y.append(best_train)

    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=8, max_steps=max_iters, eval_every=4,
        patience_1=3, patience_2=3, min_delta=0.8, max_escapes=2, maximize=True,
    ))
    val0 = float(np.mean([evaluate_vector(env, policy, best_vec, int(s)) for s in val_seeds]))
    mon.update(0, val0, state=best_vec.copy())
    curve = [best_train]

    for it in range(1, max_iters + 1):
        eigvals, eigvecs = np.linalg.eigh(0.5 * (C + C.T))
        eigvals = np.maximum(eigvals, 1e-10)
        sqrt_C = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        invsqrt_C = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        # RBF / kNN 局部代理预筛：生成 2*lam 候选，若归档足够则仅仿真预测最强的 lam 个
        cand_pool = np.clip(mean[None, :] + sigma * (rng.randn(2 * lam, dim) @ sqrt_C), -4.0, 4.0)
        if len(archive_x) >= 24:
            ax = np.asarray(archive_x[-120:])
            ay = np.asarray(archive_y[-120:])
            diffs = cand_pool[:, None, :] - ax[None, :, :]
            d2 = np.sum(diffs ** 2, axis=-1)
            w_knn = np.exp(-d2 / max(1e-3, float(np.median(d2)) * 0.5))
            pred = (w_knn @ ay) / np.maximum(1e-9, np.sum(w_knn, axis=1))
            keep_idx = np.argsort(pred)[::-1][:lam]
            arx = cand_pool[keep_idx]
        else:
            arx = cand_pool[:lam]

        scores = np.array([_eval_robust_fitness(env, policy, arx[k], train_seeds, cvar_pen) for k in range(lam)])
        for k in range(lam):
            archive_x.append(arx[k].copy())
            archive_y.append(float(scores[k]))

        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_train:
            best_train = float(scores[order[0]])
            best_vec = arx[order[0]].copy()
        curve.append(best_train)

        x_sel = arx[order[:mu]]
        old_mean = mean.copy()
        mean = weights @ x_sel
        y_w = (mean - old_mean) / max(1e-8, sigma)
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * (invsqrt_C @ y_w)
        hsig = float(np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - cs) ** 2) / chi_n < 1.4 + 2.0 / (dim + 1.0))
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w
        artmp = (x_sel - old_mean[None, :]) / max(1e-8, sigma)
        C = (
            (1.0 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
            + cmu * (artmp.T @ np.diag(weights) @ artmp)
        )
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)), 0.02, 2.0))

        if it % mon.cfg.eval_every == 0 or it == max_iters:
            val_score = float(np.mean([evaluate_vector(env, policy, best_vec, int(s)) for s in val_seeds]))
            dec = mon.update(it, val_score, state=best_vec.copy())
            if dec.action == "escape":
                sigma = float(min(1.6, max(0.35, sigma * 1.75)))
            elif dec.action == "stop":
                break

    chosen = mon.best_state if mon.best_state is not None else best_vec
    policy.set_vector(chosen)
    return policy, curve, mon.summary()


def train_de_adaptive(
    env: V2GEnv,
    train_seeds: Sequence[int] = (0, 1),
    val_seeds: Sequence[int] = (100, 101),
    pop_size: int = 24,
    max_iters: int = 90,
    f_weight: float = 0.7,
    cr: float = 0.8,
    cvar_pen: float = 0.15,
    seed: int = 0,
):
    """自适应平台期逃逸 DE（供多超参 HPO 对照）。"""
    from .tuning import PlateauEscapeConfig, PlateauEscapeMonitor

    policy = LinearControlPolicy(name="de_adaptive")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    pop = np.clip(rng.normal(0.0, 0.85, size=(pop_size, dim)), -4.0, 4.0)
    pop[0] = np.clip(health_prior_vector(policy.obs_dim), -4.0, 4.0)
    vals = np.array([_eval_robust_fitness(env, policy, pop[i], train_seeds, cvar_pen) for i in range(pop_size)])
    best_idx = int(np.argmax(vals))
    best_vec, best_val = pop[best_idx].copy(), float(vals[best_idx])

    mon = PlateauEscapeMonitor(PlateauEscapeConfig(
        min_steps=8, max_steps=max_iters, eval_every=4,
        patience_1=3, patience_2=3, min_delta=0.8, max_escapes=2, maximize=True,
    ))
    val0 = float(np.mean([evaluate_vector(env, policy, best_vec, int(s)) for s in val_seeds]))
    mon.update(0, val0, state=best_vec.copy())
    curve = [best_val]
    f_cur = float(f_weight)

    for it in range(1, max_iters + 1):
        for i in range(pop_size):
            idxs = [j for j in range(pop_size) if j != i]
            a, b, c = rng.choice(idxs, size=3, replace=False)
            mutant = np.clip(pop[a] + f_cur * (pop[b] - pop[c]), -4.0, 4.0)
            cross = rng.rand(dim) < cr
            cross[rng.randint(dim)] = True
            trial = np.where(cross, mutant, pop[i])
            sc = _eval_robust_fitness(env, policy, trial, train_seeds, cvar_pen)
            if sc > vals[i]:
                pop[i] = trial
                vals[i] = sc
                if sc > best_val:
                    best_val = float(sc)
                    best_vec = trial.copy()
        curve.append(best_val)
        if it % mon.cfg.eval_every == 0 or it == max_iters:
            val_score = float(np.mean([evaluate_vector(env, policy, best_vec, int(s)) for s in val_seeds]))
            dec = mon.update(it, val_score, state=best_vec.copy())
            if dec.action == "escape":
                # 重建后 50% 种群并增强差分步长以试探平台期逃逸
                order = np.argsort(vals)
                half = pop_size // 2
                pop[order[:half]] = np.clip(best_vec[None, :] + rng.normal(0.0, 0.9, size=(half, dim)), -4.0, 4.0)
                vals[order[:half]] = [
                    _eval_robust_fitness(env, policy, pop[idx], train_seeds, cvar_pen)
                    for idx in order[:half]
                ]
                f_cur = min(1.05, f_cur + 0.15)
            elif dec.action == "stop":
                break

    chosen = mon.best_state if mon.best_state is not None else best_vec
    policy.set_vector(chosen)
    return policy, curve, mon.summary()


def train_nsga3_3obj(env: V2GEnv, seed: int = 0, pop_size: int = 36,
                     generations: int = 24, n_div: int = 4) -> List[Dict]:
    """三目标参考点进化 NSGA-III（净运营成本 × SOH 损失 × 馈线最低电压偏移）。"""
    policy = LinearControlPolicy(name="nsga3")
    dim = policy.n_param
    rng = np.random.RandomState(seed)
    prior = health_prior_vector(policy.obs_dim)

    # 生成单纯形 Das-Dennis 3 目标参考点
    refs = []
    for i in range(n_div + 1):
        for j in range(n_div + 1 - i):
            k = n_div - i - j
            refs.append([i / n_div, j / n_div, k / n_div])
    ref_dirs = np.asarray(refs, dtype=float)
    ref_norms = np.maximum(1e-9, np.linalg.norm(ref_dirs, axis=1, keepdims=True))
    ref_dirs = ref_dirs / ref_norms

    def _eval_3obj(arr):
        """批量评估三目标（净成本、SOH 损失、电压偏移）。"""
        objs, rews = [], []
        for v in arr:
            policy.set_vector(v)
            obs = env.reset(seed=seed)
            done = False
            v_mins = []
            while not done:
                obs, _, done, info = env.step(policy.act(obs))
                v_mins.append(float(info["v_min"]))
            net_op = (
                env.ledger["energy_cost"]
                - env.ledger["reserve_revenue"]
                + env.ledger["departure_penalty"]
                + env.ledger["violation_penalty"]
            )
            soh_loss = float(np.mean([st.damage_pct for st in env.states]))
            v_dev = float(max(0.0, 1.0 - min(v_mins))) if v_mins else 0.0
            objs.append([net_op, soh_loss, v_dev])
            rews.append(float(env.ledger["reward"]))
        return np.asarray(objs, dtype=float), np.asarray(rews, dtype=float)

    pop = np.zeros((pop_size, dim), dtype=float)
    for i in range(pop_size // 2):
        pop[i] = np.clip(prior + rng.normal(0.0, 0.45 * (i + 1) / pop_size, size=dim), -4.0, 4.0)
    for i in range(pop_size // 2, pop_size):
        pop[i] = rng.uniform(-1.5, 1.5, size=dim)
    objs, rews = _eval_3obj(pop)

    for _ in range(generations):
        children = []
        while len(children) < pop_size:
            a, b = rng.randint(0, pop_size, size=2)
            p1 = pop[a] if np.all(objs[a] <= objs[b]) else pop[b]
            c_, d = rng.randint(0, pop_size, size=2)
            p2 = pop[c_] if np.all(objs[c_] <= objs[d]) else pop[d]
            alpha = rng.uniform(-0.2, 1.2, size=dim)
            ch = alpha * p1 + (1.0 - alpha) * p2
            mask = rng.rand(dim) < 0.15
            ch[mask] += rng.normal(0.0, 0.3, size=int(mask.sum()))
            children.append(np.clip(ch, -4.0, 4.0))
        ch_arr = np.asarray(children)
        ch_objs, ch_rews = _eval_3obj(ch_arr)
        comb_pop = np.vstack([pop, ch_arr])
        comb_objs = np.vstack([objs, ch_objs])
        comb_rews = np.concatenate([rews, ch_rews])

        fronts = _fast_nondominated_sort(comb_objs)
        z_min = np.min(comb_objs, axis=0)
        z_max = np.maximum(z_min + 1e-6, np.max(comb_objs, axis=0))
        norm_objs = (comb_objs - z_min) / (z_max - z_min)

        new_idx = []
        for f in fronts:
            if len(new_idx) + len(f) <= pop_size:
                new_idx.extend(f)
            else:
                # NSGA-III 参考线垂距关联与小生境均匀填充
                need = pop_size - len(new_idx)
                niche_counts = np.zeros(len(ref_dirs), dtype=int)
                for sel in new_idx:
                    pts = norm_objs[sel]
                    proj = ref_dirs @ pts
                    perp = np.linalg.norm(pts[None, :] - proj[:, None] * ref_dirs, axis=1)
                    niche_counts[int(np.argmin(perp))] += 1
                cand = list(f)
                cand_ref, cand_perp = {}, {}
                for idx in cand:
                    pts = norm_objs[idx]
                    proj = ref_dirs @ pts
                    perp = np.linalg.norm(pts[None, :] - proj[:, None] * ref_dirs, axis=1)
                    r_best = int(np.argmin(perp))
                    cand_ref[idx] = r_best
                    cand_perp[idx] = float(perp[r_best])
                while need > 0 and cand:
                    r_min = int(np.argmin([niche_counts[cand_ref[c]] for c in cand]))
                    target_r = cand_ref[cand[r_min]]
                    matches = [c for c in cand if cand_ref[c] == target_r]
                    pick = min(matches, key=lambda c: cand_perp[c])
                    new_idx.append(pick)
                    cand.remove(pick)
                    niche_counts[target_r] += 1
                    need -= 1
                break
        pop = comb_pop[new_idx]
        objs = comb_objs[new_idx]
        rews = comb_rews[new_idx]

    fronts = _fast_nondominated_sort(objs)
    pts = []
    for idx in sorted(fronts[0], key=lambda i: objs[i, 1]):
        pts.append({
            "net_op_cost": round(float(objs[idx, 0]), 3),
            "soh_loss_pct": round(float(objs[idx, 1]), 5),
            "v_dev_pu": round(float(objs[idx, 2]), 5),
            "reward": round(float(rews[idx]), 3),
        })
    return pts
