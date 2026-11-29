"""策略层：只读观测向量，输出 ``Action``；不读取环境真值。"""

import numpy as np

from ..problem.env import OBS_DIM, ObsIndex
from ..core.model import Action


def action_bounds(obs):
    """读取环境给出的唯一控制区间；无车时返回 ``None``。

    所有策略共用的第一原则：动作只在观测给出的 [LO, HI] 内取，
    区间由环境的柔性包络 + 电网可行域交集算出（观测值除以过 100 kW）。
    """
    if obs[ObsIndex.N_PRESENT] <= 0.0:
        return None
    lo = obs[ObsIndex.LO] * 100.0
    hi = obs[ObsIndex.HI] * 100.0
    if hi <= lo:
        return lo, lo
    return lo, hi


class RuleBasedPolicy:
    """先保离站，再低价充、高价放，剩余空间按比例申报备用。

    观测里的功率已经除以 100 kW、价格已经归一化；这里只做反变换和规则
    判断，真正的越限裁剪由环境的安全层完成。
    """

    name = "rule"

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if hi <= lo:
            return Action(lo, 0.0, 0.0)

        price = float(obs[ObsIndex.PRICE])
        gap = float(obs[ObsIndex.MAX_GAP]) * 10.0  # kWh，取最缺的那辆车
        c_deg = float(obs[ObsIndex.MARGINAL_PRICE]) * 0.20  # 元/kWh

        if gap > 0.1:
            # 还有离站缺口：优先充电，但高价时不主动放电。
            base = hi if price < 0.80 else max(0.0, lo)
        elif price < 0.30:
            base = hi          # 低价且不缺电：尽量充
        elif price > 0.80 and c_deg < 0.10:
            base = lo          # 高价且老化不贵：尽量放
        else:
            base = min(max(0.0, lo), hi)

        up = 0.5 * (base - lo)
        dn = 0.5 * (hi - base)
        return Action(base, up, dn)


class CEMPolicy:
    """线性策略，用 CEM 训练；执行时同样只读观测。

    参数化：``raw = tanh(W @ obs + b)``，再把 raw 映射到功率和备用区间。
    训练循环放在 ``v2g.train``，本类只负责执行和参数存取。
    """

    name = "cem"

    def __init__(self, obs_dim: int = OBS_DIM, seed: int = 0):
        self.obs_dim = int(obs_dim)
        self.W = np.zeros((3, self.obs_dim))
        self.b = np.zeros(3)
        self.rng = np.random.RandomState(seed)

    def set_params(self, W, b):
        W = np.asarray(W, dtype=float)
        b = np.asarray(b, dtype=float)
        if W.shape != (3, self.obs_dim) or b.shape != (3,):
            raise ValueError("CEM 参数形状不匹配")
        self.W = W
        self.b = b

    def act(self, obs) -> Action:
        bounds = action_bounds(obs)
        if bounds is None:
            return Action(0.0, 0.0, 0.0)
        lo, hi = bounds
        if hi <= lo:
            return Action(lo, 0.0, 0.0)

        # tanh 输出 [-1,1]³：raw[0] 线性映射到功率区间，raw[1]/raw[2] 是备用比例
        raw = np.tanh(self.W @ np.asarray(obs, dtype=float) + self.b)
        base = lo + 0.5 * (raw[0] + 1.0) * (hi - lo)
        up = max(0.0, float(raw[1])) * (base - lo)
        dn = max(0.0, float(raw[2])) * (hi - base)
        return Action(float(base), float(up), float(dn))
