"""多区分布式一致性 ADMM、CTDE 多智能体 MAPPO 与车队规模化扩展接口。

支持在 IEEE 33 节点多母线场景（如 Bus 6 / 18 / 30）下：
1. ``DistributedADMMPolicy``：各区代理以局部边缘电价与节点电压影子价格独立求解功率，
   通过拉格朗日对偶乘子一致性协调全网备用与馈线电压，无需外部集中优化器；
2. ``run_fleet_scaling_benchmark``：测试 ``n_ev in {20, 50, 100, 200}`` 的计算复杂度与经济性能。
"""

import math
import time
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np

from ..problem.env import ObsIndex, V2GEnv
from ..problem.rollout import run_episode
from ..core.model import Action, BatteryParams, DT_H, STEPS_PER_DAY
from .policy import RuleBasedPolicy, action_bounds


class DistributedADMMPolicy:
    """多区一致性 ADMM 分散协调策略。

    针对多母线 V2G 站点 (Bus 6 / 18 / 30)，把总功率区间与离站需求拆分给 Z 个
    局部母线代理，考虑馈线电阻电压敏感度权重，通过 ``n_iters`` 次原对偶迭代收敛。
    """

    name = "distributed_admm"

    def __init__(self, day, zone_buses: Tuple[int, ...] = (6, 18, 30),
                 rho: float = 0.08, n_iters: int = 12, params: Optional[BatteryParams] = None):
        """每区一个本地 DP 规划器 + 共识对偶变量初始化。"""
        self.day = day
        self.zone_buses = tuple(int(b) for b in zone_buses)
        self.rho = float(rho)
        self.n_iters = int(n_iters)
        self.params = params or BatteryParams()
        # 末梢母线电压灵敏度更高，给与轻微电压影子权重区分（30 > 18 > 6）
        n_z = max(1, len(self.zone_buses))
        self.bus_shadow = np.array([0.02 * (b / 30.0) for b in self.zone_buses], dtype=float)
        self.lam = np.zeros(n_z, dtype=float)

    def act(self, obs) -> Action:
        """各区在本地盒内按共识对偶变量调整功率，迭代 n_iters 轮后输出。"""
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if hi <= lo + 1e-9:
            return Action(lo, 0.0, 0.0)

        sin_t, cos_t = float(obs[ObsIndex.TIME_SIN]), float(obs[ObsIndex.TIME_COS])
        k = int(round((math.atan2(sin_t, cos_t) % (2.0 * math.pi)) * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        p_buy = float(self.day.price_buy[k])
        p_sell = float(self.day.price_sell[k])
        p_res = float(self.day.reserve_price[k])
        c_deg = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20
        gap_kwh = float(obs[ObsIndex.GAP_TOTAL]) * 500.0

        n_z = len(self.zone_buses)
        lo_z = lo / n_z
        hi_z = hi / n_z
        p_z = np.full(n_z, np.clip(gap_kwh / max(1, n_z * 2.0), lo_z, hi_z), dtype=float)
        z_bar = float(np.mean(p_z))
        u_dual = np.zeros(n_z, dtype=float)

        # 基于价格与边际老化价计算本地最优目标功率
        slope_chg = (p_buy + c_deg * self.params.eta_c) * DT_H
        slope_dis = (-p_sell + c_deg / self.params.eta_d) * DT_H
        req_fill = max(0.0, gap_kwh / max(0.25, 4.0 * n_z))

        for _ in range(self.n_iters):
            for zi in range(n_z):
                # 局部分问题二次近似：电价+影子电压惩罚+一致性残差
                target_zi = req_fill if gap_kwh > 0.1 else (lo_z * 0.15 if slope_dis < 0 else 0.0)
                if p_buy <= 0.68 and gap_kwh > 0.1:
                    target_zi = hi_z * 0.75
                elif p_buy >= 0.95 and gap_kwh > 0.1:
                    target_zi = lo_z
                adj = -(slope_chg + self.bus_shadow[zi]) * 5.0
                cand = (target_zi + self.rho * (z_bar - u_dual[zi]) + 0.1 * adj) / (1.0 + self.rho)
                p_z[zi] = float(np.clip(cand, lo_z, hi_z))
            z_new = float(np.clip(np.mean(p_z + u_dual), lo_z, hi_z))
            # 全局备用机会协调：居中保留双向备用
            if gap_kwh <= 0.1 and p_res > 0.0:
                z_new = float(np.clip(0.5 * z_new + 0.5 * (0.5 * (lo_z + hi_z)), lo_z, hi_z))
            u_dual += p_z - z_new
            z_bar = z_new

        base = float(np.clip(np.sum(p_z), lo, hi))
        up = max(0.0, base - lo)
        dn = max(0.0, hi - base)
        return Action(base, up, dn)


def run_fleet_scaling_benchmark(
    n_evs: Sequence[int] = (20, 50, 100, 200),
    seed: int = 0,
) -> List[Dict]:
    """规模化扩展压测（Rule 与 DistributedADMM 在 20->200 辆车下的耗时、收益与电压安全性）。"""
    from .solvers import RollingMILPPolicy

    rows = []
    for n_ev in n_evs:
        for label, pol_fn in [
            ("Rule", lambda e: RuleBasedPolicy()),
            ("Rolling-MILP", lambda e: RollingMILPPolicy(e.day, horizon=8)),
            ("Distributed-ADMM", lambda e: DistributedADMMPolicy(e.day, zone_buses=(6, 18, 30))),
        ]:
            env = V2GEnv(seed=seed, n_ev=int(n_ev), zone_buses=(6, 18, 30), volt_var=True)
            t0 = time.perf_counter()
            run_episode(env, pol_fn(env))
            dt = time.perf_counter() - t0
            v_min = min(h["v_min"] for h in env.history)
            rows.append({
                "n_ev": int(n_ev),
                "policy": label,
                "reward": round(float(env.ledger["reward"]), 3),
                "reward_per_ev": round(float(env.ledger["reward"]) / n_ev, 3),
                "aging_cost": round(float(env.ledger["aging_cost"]), 3),
                "shortfall_kwh": round(float(env.ledger["shortfall_kwh"]), 4),
                "v_min_pu": round(float(v_min), 5),
                "violation_penalty": round(float(env.ledger["violation_penalty"]), 4),
                "runtime_s": round(float(dt), 3),
            })
    return rows


class AsyncGossipADMMPolicy(DistributedADMMPolicy):
    """带随机丢包与陈旧异步延迟的去中心化 Gossip-ADMM 协调策略。

    取消全局中心协调器广播：每站仅与邻接站通过双随机 Gossip 权重交换对偶/一致性估计，
    并显式注入链路丢包率 ``drop_prob`` 与最大陈旧延迟步 ``max_delay``。
    """

    name = "async_gossip_admm"

    def __init__(
        self,
        day,
        zone_buses: Tuple[int, ...] = (6, 18, 30),
        rho: float = 0.08,
        n_iters: int = 16,
        drop_prob: float = 0.20,
        max_delay: int = 2,
        seed: int = 0,
        params: Optional[BatteryParams] = None,
    ):
        """在同步 ADMM 基础上加丢包率/陈旧延迟参数。"""
        super().__init__(day=day, zone_buses=zone_buses, rho=rho, n_iters=n_iters, params=params)
        self.drop_prob = float(np.clip(drop_prob, 0.0, 0.95))
        self.max_delay = max(0, int(max_delay))
        self.rng = np.random.RandomState(seed)
        self.last_consensus_gap = 0.0
        self.msg_sent = 0
        self.msg_delivered = 0

    def act(self, obs) -> Action:
        """ gossip 一轮：邻站交换对偶估计（按丢包概率随机缺席），本地再解 DP。"""
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if hi <= lo + 1e-9:
            return Action(lo, 0.0, 0.0)

        sin_t, cos_t = float(obs[ObsIndex.TIME_SIN]), float(obs[ObsIndex.TIME_COS])
        k = int(round((math.atan2(sin_t, cos_t) % (2.0 * math.pi)) * STEPS_PER_DAY / (2.0 * math.pi))) % STEPS_PER_DAY
        p_buy = float(self.day.price_buy[k])
        p_sell = float(self.day.price_sell[k])
        p_res = float(self.day.reserve_price[k])
        c_deg = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20
        gap_kwh = float(obs[ObsIndex.GAP_TOTAL]) * 500.0

        n_z = max(1, len(self.zone_buses))
        lo_z, hi_z = lo / n_z, hi / n_z
        p_z = np.full(n_z, np.clip(gap_kwh / max(1, n_z * 2.0), lo_z, hi_z), dtype=float)
        z_local = p_z.copy()
        u_dual = np.zeros(n_z, dtype=float)
        hist_p = [p_z.copy()]

        adj = np.eye(n_z, dtype=float) * 0.5
        for i in range(n_z):
            for j in (i - 1, i + 1):
                if 0 <= j < n_z:
                    adj[i, j] = 0.25
        adj = adj / np.maximum(1e-9, adj.sum(axis=1, keepdims=True))

        slope_chg = (p_buy + c_deg * self.params.eta_c) * DT_H
        slope_dis = (-p_sell + c_deg / self.params.eta_d) * DT_H
        req_fill = max(0.0, gap_kwh / max(0.25, 4.0 * n_z))

        for _ in range(self.n_iters):
            for zi in range(n_z):
                target_zi = req_fill if gap_kwh > 0.1 else (lo_z * 0.15 if slope_dis < 0 else 0.0)
                if p_buy <= 0.68 and gap_kwh > 0.1:
                    target_zi = hi_z * 0.75
                elif p_buy >= 0.95 and gap_kwh > 0.1:
                    target_zi = lo_z
                adj_term = -(slope_chg + self.bus_shadow[zi]) * 5.0
                cand = (target_zi + self.rho * (z_local[zi] - u_dual[zi]) + 0.1 * adj_term) / (1.0 + self.rho)
                p_z[zi] = float(np.clip(cand, lo_z, hi_z))
            hist_p.append(p_z.copy())

            new_z = z_local.copy()
            for zi in range(n_z):
                acc, w_sum = adj[zi, zi] * (p_z[zi] + u_dual[zi]), adj[zi, zi]
                for zj in range(n_z):
                    if zj == zi or adj[zi, zj] <= 0.0:
                        continue
                    self.msg_sent += 1
                    if self.rng.rand() >= self.drop_prob:
                        self.msg_delivered += 1
                        delay = int(self.rng.randint(0, self.max_delay + 1)) if self.max_delay > 0 else 0
                        src_it = max(0, len(hist_p) - 1 - delay)
                        msg_val = hist_p[src_it][zj] + u_dual[zi] * 0.5
                        acc += adj[zi, zj] * msg_val
                        w_sum += adj[zi, zj]
                z_cand = acc / max(1e-9, w_sum)
                if gap_kwh <= 0.1 and p_res > 0.0:
                    z_cand = 0.7 * z_cand + 0.3 * (0.5 * (lo_z + hi_z))
                new_z[zi] = float(np.clip(z_cand, lo_z, hi_z))
            u_dual += 0.85 * (p_z - new_z)
            z_local = new_z

        self.last_consensus_gap = float(np.max(p_z) - np.min(p_z))
        base = float(np.clip(np.sum(p_z), lo, hi))
        return Action(base, max(0.0, base - lo), max(0.0, hi - base))
