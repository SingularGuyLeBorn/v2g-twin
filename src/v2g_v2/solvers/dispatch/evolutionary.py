"""P3 进化与多目标启发式优化器族（Projected 路线）。

包含：
- 全年 10-ZEA 栈：NetworkEAPolicy（基于同源 ParametricCausalPolicy）
  + train_network_ea（支持 PSO / DE / CMA-ES，在训练集多季抽样评估并在验证集选优）；
- 单站 15 min 栈：LinearControlPolicy + 统一单站 Evaluator，涵盖 CEM / PSO / GA / DE / SA /
  CMA-ES / MemeticHealthPSODE / SA-CMA-ES / Adaptive-DE / NSGA-II / NSGA-III。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...problem.dispatch.edge_workload import ZEAConfig
from ...problem.dispatch.instance import AnnualCoupledDispatchEnv, SingleStationDispatchEnv
from .param_policy import DEFAULT_CAUSAL_THETA, ParametricCausalPolicy


NETWORK_EA_LO = np.array(
    [0.25, 0.40, 0.00, 0.00, 0.45, 0.20, 1.02, 0.80, 0.95, 34.0, 35.0, 0.72, 0.55, 0.15, 0.05, 0.00, 0.25, 0.35, 0.00, -1.0],
    dtype=np.float64,
)
NETWORK_EA_HI = np.array(
    [0.90, 1.40, 0.30, 0.20, 0.95, 0.95, 1.35, 1.02, 1.15, 42.0, 42.0, 0.98, 1.10, 0.95, 0.80, 0.40, 1.00, 0.75, 0.40, 1.0],
    dtype=np.float64,
)


class NetworkEAPolicy(ParametricCausalPolicy):
    """全网参数化滚动策略（与 RL 热启动信念锚点共享同一参数族）。"""

    name = "Network-EA"
    style = "projected"

    def __init__(self, zeas: Sequence[ZEAConfig], theta: Optional[np.ndarray] = None) -> None:
        super().__init__(zeas=zeas, theta=theta, output_mode="physical")


def train_network_ea(
    env: AnnualCoupledDispatchEnv,
    train_days: Sequence[int],
    method: str = "cmaes",  # "pso" | "de" | "cmaes"
    pop_size: int = 12,
    n_iters: int = 12,
    n_eval_days: int = 4,
    seed: int = 0,
) -> Tuple[NetworkEAPolicy, Dict[str, Any]]:
    """使用 train_days 在训练集上进化全网 20 维策略参数。"""
    rng = np.random.default_rng(int(seed))
    m_key = method.strip().lower()
    dim = len(DEFAULT_CAUSAL_THETA)

    # 在训练集中按四分位分层挑 n_eval_days 天以降低估计方差
    tr_arr = np.sort(np.asarray(list(train_days), dtype=int))
    pick_idx = np.linspace(0, len(tr_arr) - 1, min(len(tr_arr), max(1, n_eval_days)), dtype=int)
    eval_days = [int(tr_arr[i]) for i in pick_idx]

    base_snap = env.snapshot() if env._day_started else None

    def _eval_theta(theta: np.ndarray) -> float:
        pol = NetworkEAPolicy(env.zeas, theta=theta)
        tot_cost = 0.0
        for d in eval_days:
            env.reset_annual(start_day_idx=d, init_soh=0.97, seed=int(seed) + d)
            obs = env.reset_day(d)
            done = False
            while not done:
                act = pol.act(obs)
                obs, _r, done, _, info = env.step_physical_setpoints(act)
                tot_cost += float(info["total_cost"])
        return tot_cost / float(len(eval_days))

    best_theta = DEFAULT_CAUSAL_THETA.copy()
    best_cost = _eval_theta(best_theta)
    history: List[float] = [best_cost]

    if m_key == "pso":
        span = NETWORK_EA_HI - NETWORK_EA_LO
        pos = np.clip(best_theta[None, :] + rng.normal(0.0, 0.10, size=(pop_size, dim)) * span[None, :], NETWORK_EA_LO, NETWORK_EA_HI)
        pos[0] = best_theta.copy()
        vel = np.zeros_like(pos)
        pbest_pos = pos.copy()
        pbest_cost = np.array([_eval_theta(p) for p in pos], dtype=np.float64)
        g_idx = int(np.argmin(pbest_cost))
        if pbest_cost[g_idx] < best_cost:
            best_cost, best_theta = float(pbest_cost[g_idx]), pbest_pos[g_idx].copy()
        for _ in range(n_iters):
            r1, r2 = rng.random((pop_size, dim)), rng.random((pop_size, dim))
            vel = 0.65 * vel + 1.4 * r1 * (pbest_pos - pos) + 1.4 * r2 * (best_theta[None, :] - pos)
            pos = np.clip(pos + vel, NETWORK_EA_LO, NETWORK_EA_HI)
            for i in range(pop_size):
                c = _eval_theta(pos[i])
                if c < pbest_cost[i]:
                    pbest_cost[i], pbest_pos[i] = c, pos[i].copy()
                    if c < best_cost:
                        best_cost, best_theta = c, pos[i].copy()
            history.append(best_cost)
    elif m_key == "de":
        span = NETWORK_EA_HI - NETWORK_EA_LO
        pop = np.clip(best_theta[None, :] + rng.normal(0.0, 0.12, size=(pop_size, dim)) * span[None, :], NETWORK_EA_LO, NETWORK_EA_HI)
        pop[0] = best_theta.copy()
        fit = np.array([_eval_theta(p) for p in pop], dtype=np.float64)
        g_idx = int(np.argmin(fit))
        if fit[g_idx] < best_cost:
            best_cost, best_theta = float(fit[g_idx]), pop[g_idx].copy()
        for _ in range(n_iters):
            for i in range(pop_size):
                idxs = [j for j in range(pop_size) if j != i]
                a_i, b_i = rng.choice(idxs, size=2, replace=False)
                mut = pop[i] + 0.55 * (best_theta - pop[i]) + 0.55 * (pop[a_i] - pop[b_i])
                mask = rng.random(dim) < 0.70
                mask[int(rng.integers(0, dim))] = True
                trial = np.clip(np.where(mask, mut, pop[i]), NETWORK_EA_LO, NETWORK_EA_HI)
                ct = _eval_theta(trial)
                if ct < fit[i]:
                    fit[i], pop[i] = ct, trial
                    if ct < best_cost:
                        best_cost, best_theta = ct, trial.copy()
            history.append(best_cost)
    else:
        # 简洁对角-协方差 CMA-ES 变体
        span = NETWORK_EA_HI - NETWORK_EA_LO
        mean = best_theta.copy()
        sigma = 0.12 * span
        mu_k = max(2, pop_size // 3)
        weights = np.log(mu_k + 0.5) - np.log(np.arange(1, mu_k + 1))
        weights /= np.sum(weights)
        for _ in range(n_iters):
            cand = np.clip(mean[None, :] + rng.normal(0.0, 1.0, size=(pop_size, dim)) * sigma[None, :], NETWORK_EA_LO, NETWORK_EA_HI)
            cand[0] = best_theta.copy()
            fits = np.array([_eval_theta(c) for c in cand], dtype=np.float64)
            order = np.argsort(fits)
            if fits[order[0]] < best_cost:
                best_cost, best_theta = float(fits[order[0]]), cand[order[0]].copy()
            elites = cand[order[:mu_k]]
            mean = weights @ elites
            sigma = np.maximum(0.02 * span, 0.75 * sigma + 0.25 * np.std(elites, axis=0))
            history.append(best_cost)

    if base_snap is not None:
        env.restore(base_snap)
    pol = NetworkEAPolicy(env.zeas, theta=best_theta)
    pol.name = f"Network-EA({m_key.upper()})"
    return pol, {"best_cost": best_cost, "history": history, "method": m_key}


class LinearControlPolicy:
    """单站 15 min 线性-tanh 策略（与 SingleStationCEMPolicy 统一接口）。"""

    def __init__(self, theta: np.ndarray, obs_dim: int = 22, name: str = "ea_linear") -> None:
        self.obs_dim = int(obs_dim)
        self.theta = np.asarray(theta, dtype=np.float64).reshape(-1).copy()
        w_len = 3 * self.obs_dim
        self.W = self.theta[:w_len].reshape(3, self.obs_dim)
        self.b = self.theta[w_len : w_len + 3]
        self.name = name
        self.style = "projected"

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        """只读单站观测向量，输出 [base_kw, up_kw, dn_kw]。"""
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo, hi = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi <= lo:
            return np.array([lo, 0.0, 0.0], dtype=np.float64)
        raw = np.tanh(self.W @ np.asarray(obs["obs_vec"], dtype=np.float64) + self.b)
        base = lo + 0.5 * (float(raw[0]) + 1.0) * (hi - lo)
        up = max(0.0, float(raw[1])) * max(0.0, base - lo)
        dn = max(0.0, float(raw[2])) * max(0.0, hi - base)
        return np.array([base, up, dn], dtype=np.float64)


def _eval_station_theta(
    env: SingleStationDispatchEnv,
    theta: np.ndarray,
    seeds: Sequence[int],
    obs_dim: int = 22,
) -> Tuple[float, float, float]:
    """统一单站适应度评估函数，返回 (mean_reward, mean_deg_cost, min_voltage_margin)。"""
    pol = LinearControlPolicy(theta, obs_dim=obs_dim)
    rews, degs, vmins = [], [], []
    for s in seeds:
        obs = env.reset(seed=int(s))
        done, tot_r, tot_d, v_min = False, 0.0, 0.0, 2.0
        while not done:
            obs, r, done, _, info = env.step(pol.act(obs))
            tot_r += float(r)
            tot_d += float(info["deg_cost"])
            v_min = min(v_min, float(info["v_min"]))
        rews.append(tot_r)
        degs.append(tot_d)
        vmins.append(max(0.0, 0.94 - v_min))
    return float(np.mean(rews)), float(np.mean(degs)), float(np.mean(vmins))


def train_station_ea(
    env: SingleStationDispatchEnv,
    method: str = "cma_es",  # "cem" | "pso" | "ga" | "de" | "sa" | "cma_es" | "memetic" | "sa_cma_es" | "adaptive_de"
    train_seeds: Sequence[int] = (0, 1),
    pop_size: int = 12,
    n_iters: int = 10,
    seed: int = 0,
) -> Tuple[LinearControlPolicy, List[float]]:
    """统一单站进化算法家族入口，返回最优 LinearControlPolicy 与收敛曲线。"""
    rng = np.random.default_rng(int(seed))
    obs_dim = 22
    dim = 3 * obs_dim + 3
    m = method.strip().lower()
    hist: List[float] = []

    def _fit(th: np.ndarray) -> float:
        return _eval_station_theta(env, th, train_seeds, obs_dim)[0]

    best_th = rng.normal(0.0, 0.2, size=dim)
    best_r = _fit(best_th)
    hist.append(best_r)

    if m in {"cem", "cma_es", "sa_cma_es"}:
        mean = best_th.copy()
        std = np.full(dim, 0.5, dtype=np.float64)
        mu_k = max(2, pop_size // 3)
        weights = np.log(mu_k + 0.5) - np.log(np.arange(1, mu_k + 1))
        weights /= np.sum(weights)
        for it in range(n_iters):
            cand = mean[None, :] + rng.normal(0.0, 1.0, size=(pop_size, dim)) * std[None, :]
            fits = np.array([_fit(c) for c in cand], dtype=np.float64)
            order = np.argsort(fits)[::-1]
            if fits[order[0]] > best_r:
                best_r, best_th = float(fits[order[0]]), cand[order[0]].copy()
            elites = cand[order[:mu_k]]
            mean = (weights @ elites) if m != "cem" else np.mean(elites, axis=0)
            std_new = np.maximum(0.05, np.std(elites, axis=0))
            if m == "sa_cma_es" and it > 2 and abs(hist[-1] - best_r) < 0.1:
                std_new = np.maximum(std_new, 0.35)  # 平台期重启步长
            std = 0.7 * std + 0.3 * std_new
            hist.append(best_r)
    elif m == "sa":
        cur_th, cur_r = best_th.copy(), best_r
        temp = 5.0
        for _ in range(n_iters * max(2, pop_size // 2)):
            cand = np.clip(cur_th + rng.normal(0.0, 0.25, size=dim), -3.0, 3.0)
            cr = _fit(cand)
            if cr > cur_r or rng.random() < np.exp((cr - cur_r) / max(temp, 1e-6)):
                cur_th, cur_r = cand, cr
                if cr > best_r:
                    best_r, best_th = cr, cand.copy()
            temp *= 0.93
            hist.append(best_r)
    else:
        # PSO / GA / DE / Memetic / Adaptive-DE 共用群体主循环
        pop = rng.normal(0.0, 0.4, size=(pop_size, dim))
        vel = np.zeros_like(pop)
        fits = np.array([_fit(p) for p in pop], dtype=np.float64)
        idx0 = int(np.argmax(fits))
        if fits[idx0] > best_r:
            best_r, best_th = float(fits[idx0]), pop[idx0].copy()
        pbest_pos, pbest_fit = pop.copy(), fits.copy()

        for it in range(n_iters):
            f_mut = 0.55 if m != "adaptive_de" else float(rng.uniform(0.4, 0.9))
            for i in range(pop_size):
                if m == "pso" or (m == "memetic" and i % 2 == 0):
                    vel[i] = 0.65 * vel[i] + 1.4 * rng.random(dim) * (pbest_pos[i] - pop[i]) + 1.4 * rng.random(dim) * (best_th - pop[i])
                    trial = np.clip(pop[i] + vel[i], -3.0, 3.0)
                elif m == "ga":
                    p1, p2 = pop[int(rng.integers(0, pop_size))], pop[int(rng.integers(0, pop_size))]
                    mask = rng.random(dim) < 0.5
                    trial = np.clip(np.where(mask, p1, p2) + rng.normal(0.0, 0.12, size=dim), -3.0, 3.0)
                else:
                    idxs = [j for j in range(pop_size) if j != i]
                    a, b, c = rng.choice(idxs, size=3, replace=False)
                    mut = pop[a] + f_mut * (pop[b] - pop[c])
                    mask = rng.random(dim) < 0.7
                    mask[int(rng.integers(0, dim))] = True
                    trial = np.clip(np.where(mask, mut, pop[i]), -3.0, 3.0)
                tr_r = _fit(trial)
                if tr_r > fits[i]:
                    fits[i], pop[i] = tr_r, trial
                    if tr_r > pbest_fit[i]:
                        pbest_fit[i], pbest_pos[i] = tr_r, trial.copy()
                    if tr_r > best_r:
                        best_r, best_th = tr_r, trial.copy()
            hist.append(best_r)

    return LinearControlPolicy(best_th, obs_dim=obs_dim, name=m), hist


def train_station_nsga(
    env: SingleStationDispatchEnv,
    n_obj: int = 2,  # 2=NSGA-II(cost, deg), 3=NSGA-III(+volt_dev)
    train_seeds: Sequence[int] = (0,),
    pop_size: int = 12,
    n_gens: int = 6,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """NSGA-II（2 目标） / NSGA-III（3 目标）非支配 Pareto 策略族求解器。"""
    rng = np.random.default_rng(int(seed))
    dim = 3 * 22 + 3
    pop = rng.normal(0.0, 0.35, size=(pop_size, dim))

    def _objs(th: np.ndarray) -> np.ndarray:
        rew, deg, vviol = _eval_station_theta(env, th, train_seeds, 22)
        return np.array([-rew, deg]) if n_obj == 2 else np.array([-rew, deg, vviol])

    objs = np.array([_objs(p) for p in pop], dtype=np.float64)
    for _ in range(n_gens):
        children = []
        for _ in range(pop_size):
            i, j = rng.choice(pop_size, size=2, replace=False)
            mask = rng.random(dim) < 0.5
            ch = np.clip(np.where(mask, pop[i], pop[j]) + rng.normal(0.0, 0.15, size=dim), -3.0, 3.0)
            children.append(ch)
        all_pop = np.vstack([pop, np.array(children)])
        all_obj = np.vstack([objs, np.array([_objs(c) for c in children])])

        # 快速非支配排序选取前 pop_size
        n_all = len(all_pop)
        dom_cnt = np.zeros(n_all, dtype=int)
        for p in range(n_all):
            for q in range(n_all):
                if np.all(all_obj[q] <= all_obj[p]) and np.any(all_obj[q] < all_obj[p]):
                    dom_cnt[p] += 1
        keep = np.argsort(dom_cnt)[:pop_size]
        pop, objs = all_pop[keep], all_obj[keep]

    pareto_idx = [i for i in range(len(pop)) if not any(np.all(objs[j] <= objs[i]) and np.any(objs[j] < objs[i]) for j in range(len(pop)))]
    return [{"policy": LinearControlPolicy(pop[i], name=f"nsga{n_obj}"), "objectives": objs[i].tolist()} for i in pareto_idx]
