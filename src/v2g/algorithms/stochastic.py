"""两阶段随机规划近似：第一阶段定基础功率，第二阶段按场景激活备用。

场景只扰动公开日曲线（电价、AGC），电池状态仍只来自观测。每步在
聚合能量上做场景加权 DP；风险项用场景成本的 CVaR 下尾。执行时只取
第一个基础功率，备用按盒空间的一半申报，下一步用新观测重算。
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..problem.env import DayProfile, ObsIndex
from ..core.model import Action, BatteryParams, DT_H
from .policy import action_bounds


@dataclass
class Scenario:
    """一条不确定场景：扰动后的日曲线 + 发生概率权重。"""

    price_buy: np.ndarray   # 场景购电价序列（96 步）
    price_sell: np.ndarray  # 场景售电价序列
    agc: np.ndarray         # 场景 AGC 信号序列
    weight: float           # 场景概率（所有场景权重和为 1）


def make_scenarios(day: DayProfile, n: int = 5, seed: int = 0,
                   price_sigma: float = 0.12,
                   agc_sigma: float = 0.15):
    """以名义日曲线为中心生成乘性电价与加性 AGC 场景。"""
    rng = np.random.RandomState(seed)
    scenarios = [Scenario(
        price_buy=day.price_buy.copy(),
        price_sell=day.price_sell.copy(),
        agc=day.agc.copy(),
        weight=0.2,
    )]
    for _ in range(n):
        # 电价扰动：小时级对数正态乘性块（块内 4 步同因子，模拟日内价格粘滞）
        block = np.repeat(rng.lognormal(0.0, price_sigma, size=24), 4)
        scenarios.append(Scenario(
            price_buy=day.price_buy * block,
            price_sell=day.price_sell * block,
            agc=np.clip(day.agc + rng.normal(0.0, agc_sigma, 96), -1.0, 1.0),
            weight=0.8 / n,
        ))
    total = sum(s.weight for s in scenarios)
    for s in scenarios:
        s.weight /= total
    return scenarios


class StochasticPlanner:
    """场景 DP 的两阶段近似；``risk_weight`` 为 CVaR 下尾权重。"""

    name = "stochastic"

    def __init__(self, day: DayProfile, scenarios, horizon: int = 6,
                 n_energy: int = 21, n_power: int = 15,
                 risk_weight: float = 0.0, cvar_fraction: float = 0.4,
                 params: Optional[BatteryParams] = None):
        self.day = day
        self.scenarios = scenarios
        self.horizon = int(horizon)
        self.n_energy = int(n_energy)
        self.n_power = int(n_power)
        self.risk_weight = float(np.clip(risk_weight, 0.0, 1.0))
        self.cvar_fraction = float(np.clip(cvar_fraction, 0.05, 1.0))
        self.params = params or BatteryParams()
        self.terminal_penalty = 100.0

    def _step_from_obs(self, obs) -> int:
        """从观测时间编码反解当前步号（与 MPC 同一约定）。"""
        angle = math.atan2(
            float(obs[ObsIndex.TIME_SIN]), float(obs[ObsIndex.TIME_COS])
        ) % (2.0 * math.pi)
        return int(round(angle * 96.0 / (2.0 * math.pi))) % 96

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if hi <= lo + 1e-9:
            return Action(lo, 0.0, 0.0)

        k = self._step_from_obs(obs)
        e_now = float(obs[ObsIndex.E_NOW]) * 500.0
        e_target = float(obs[ObsIndex.E_TARGET]) * 500.0
        cap = float(obs[ObsIndex.CAP]) * 1000.0
        c_deg = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20
        if float(obs[ObsIndex.GAP_TOTAL]) * 500.0 > 0.1:
            lo = max(lo, 0.0)
            if hi <= lo:
                return Action(lo, 0.0, 0.0)

        e_target += 0.01 * cap
        e_min = cap * self.params.soc_min
        e_max = cap * self.params.soc_max
        e_lo = max(e_min, e_now + lo * DT_H * self.horizon)
        e_hi = min(e_max, e_now + hi * DT_H * self.horizon)
        if e_hi <= e_lo:
            return Action(lo, 0.0, 0.0)

        grid = np.linspace(e_lo, e_hi, self.n_energy)
        power = np.linspace(lo, hi, self.n_power)
        value = self.terminal_penalty * np.maximum(0.0, e_target - grid)
        choices = np.zeros((self.horizon, self.n_energy), dtype=int)

        for j in range(self.horizon - 1, -1, -1):
            stage = self._stage_cost(k + j, power, lo, hi, c_deg)
            nxt = grid[:, None] + power[None, :] * DT_H
            cont = np.interp(nxt.ravel(), grid, value).reshape(nxt.shape)
            outside = (nxt < e_min - 1e-9) | (nxt > e_max + 1e-9)
            total = stage[None, :] + cont + 1e9 * outside
            choices[j] = np.argmin(total, axis=1)
            value = np.min(total, axis=1)

        energy = e_now
        first = float(lo)
        for j in range(self.horizon):
            idx = int(np.argmin(np.abs(grid - energy)))
            p = float(power[choices[j, idx]])
            if j == 0:
                first = p
            energy += p * DT_H

        base = min(max(first, lo), hi)
        return Action(base, 0.5 * (base - lo), 0.5 * (hi - base))

    def _stage_cost(self, step: int, power, lo, hi, c_deg):
        """场景加权阶段成本 + CVaR 下尾；备用按半空间激活。"""
        costs = []
        for s in self.scenarios:
            buy = float(s.price_buy[min(step, 95)])
            sell = float(s.price_sell[min(step, 95)])
            agc = float(s.agc[min(step, 95)])
            up = 0.5 * (power - lo)
            dn = 0.5 * (hi - power)
            if agc >= 0.0:
                actual = power - agc * up
            else:
                actual = power + (-agc) * dn
            energy_cost = np.where(
                actual >= 0.0, buy * actual, -sell * (-actual)
            ) * DT_H
            reserve = -float(self.day.reserve_price[min(step, 95)]) * (up + dn) * DT_H
            aging = c_deg * np.abs(actual) * DT_H
            costs.append(energy_cost + reserve + aging)
        costs = np.vstack(costs)
        weights = np.array([s.weight for s in self.scenarios])
        mean = weights @ costs
        k = max(1, int(self.cvar_fraction * costs.shape[0]))
        order = np.argsort(costs, axis=0)
        tail = np.take_along_axis(costs, order[-k:], axis=0).mean(axis=0)
        return (1.0 - self.risk_weight) * mean + self.risk_weight * tail
