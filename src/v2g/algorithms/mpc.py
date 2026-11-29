"""滚动时域 MPC 基线：聚合能量上的确定性动态规划。

模型是控制器可见的降阶模型：总能量 ``E``、总容量 ``C``、当前聚合功率盒
``[lo, hi]``。未来价格、光伏和负荷来自公开日曲线，电池状态只来自观测。
每步在 8 步时域上做能量网格 DP，执行第一个功率，下一步用新观测重算。
"""

import math
from typing import Optional

import numpy as np

from ..problem.env import ObsIndex
from ..core.model import Action, BatteryParams, DT_H
from .policy import action_bounds


class MPCPolicy:
    """8 步滚动时域、能量网格 DP；备用按当前盒的剩余空间满报。"""

    name = "mpc"

    def __init__(self, day, horizon: int = 8, n_energy: int = 31,
                 n_power: int = 21, params: Optional[BatteryParams] = None):
        self.day = day
        self.horizon = int(horizon)
        self.n_energy = int(n_energy)
        self.n_power = int(n_power)
        self.params = params or BatteryParams()
        self.soc_min = self.params.soc_min
        self.soc_max = self.params.soc_max
        self.terminal_penalty = 100.0

    def _step_from_obs(self, obs) -> int:
        """从观测的 sin/cos 时间编码反解当前步号（策略不直接读环境时钟）。"""
        sin_t = float(obs[ObsIndex.TIME_SIN])
        cos_t = float(obs[ObsIndex.TIME_COS])
        angle = math.atan2(sin_t, cos_t) % (2.0 * math.pi)
        return int(round(angle * 96.0 / (2.0 * math.pi))) % 96

    def _forecast(self, k: int, price_buy, price_sell):
        """取未来 horizon 步的公开电价；越过日末用最后值平推。"""
        idx = min(k + self.horizon, 96)
        n = idx - k
        buy = np.full(self.horizon, price_buy[-1])
        sell = np.full(self.horizon, price_sell[-1])
        buy[:n] = price_buy[k:idx]
        sell[:n] = price_sell[k:idx]
        return buy, sell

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
        # 1% 容量裕度吸收 SOC 估计误差；还有缺口时不主动放电。
        e_target = e_target + 0.01 * cap
        if float(obs[ObsIndex.GAP_TOTAL]) * 500.0 > 0.1:
            lo = max(lo, 0.0)
            if hi <= lo:
                return Action(lo, 0.0, 0.0)

        e_min = cap * self.soc_min
        e_max = cap * self.soc_max
        e_lo = max(e_min, e_now + lo * DT_H * self.horizon)
        e_hi = min(e_max, e_now + hi * DT_H * self.horizon)
        if e_hi <= e_lo:
            return Action(lo, 0.0, 0.0)

        grid = np.linspace(e_lo, e_hi, self.n_energy)
        power = np.linspace(lo, hi, self.n_power)
        buy, sell = self._forecast(k, self.day.price_buy, self.day.price_sell)

        # 后向值迭代：V_H(E) = 终端缺口罚；V_j(E) = min_p [ 当步成本 + V_{j+1}(E+p·dt) ]
        # 当步成本 = 购/售电费用 + 边际老化价 × 吞吐
        value = self.terminal_penalty * np.maximum(0.0, e_target - grid)
        choices = np.zeros((self.horizon, self.n_energy), dtype=int)
        for j in range(self.horizon - 1, -1, -1):
            stage = np.where(
                power >= 0.0,
                buy[j] * power,
                -sell[j] * (-power),
            ) * DT_H + c_deg * np.abs(power) * DT_H
            nxt = grid[:, None] + power[None, :] * DT_H
            cont = np.interp(nxt.ravel(), grid, value).reshape(nxt.shape)
            outside = (nxt < e_min - 1e-9) | (nxt > e_max + 1e-9)
            total = stage[None, :] + cont + 1e9 * outside
            choices[j] = np.argmin(total, axis=1)
            value = np.min(total, axis=1)

        # 前向回放 DP 决策链，取第一步功率作为本步动作（MPC 滚动含义所在）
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
