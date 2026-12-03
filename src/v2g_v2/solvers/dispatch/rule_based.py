"""P3 经典规则、开环、线性卡尔曼滚动（KF-Rolling）、随机追索（SSD）与自适应鲁棒（ARO）基准。

全部策略实现 core.protocols.Policy 协议，消费因果 Observation 契约。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...problem.dispatch.edge_workload import ZEAConfig
from ...problem.dispatch.information_contracts import Observation
from ..estimation.kalman_filters import KalmanBeliefFilterParams


@dataclass
class KFRollingGainParams(KalmanBeliefFilterParams):
    """线性卡尔曼滚动基线的反馈增益系数（围绕日前状态锚点做线性纠偏）。"""

    gain_ev_residual: float = 0.72
    gain_sv_bdl: float = 0.65
    gain_sv_idl: float = 0.55
    gain_mig_idl: float = 0.35
    gain_vfc_bdl: float = 0.18
    gain_vfc_idl: float = 0.22


class OpenLoopStaticPolicy:
    """Abl-1：纯开环静态跟踪日前参考曲线，关闭一切实时滚动纠偏。"""

    name = "OpenLoop"
    style = "projected"

    def __init__(self, n_zones: int = 10) -> None:
        self.n_zones = int(n_zones)

    def act(self, obs: Observation) -> np.ndarray:
        """返回当日日前参考充放功率与算力速率 (Z, 4)。"""
        da = obs.day_ahead_slot
        return np.column_stack([
            da["p_ref_ch"].copy(),
            da["s_ref"].copy(),
            0.20 * da["b_mig_bar"],
            np.zeros(self.n_zones, dtype=np.float64),
        ])


class KFRollingPolicy:
    """KF-Rolling：卡尔曼信念状态 + 固定线性反馈增益滚动控制基线。"""

    name = "KF-Rolling"
    style = "projected"

    def __init__(
        self,
        zeas: Sequence[ZEAConfig],
        params: Optional[KFRollingGainParams] = None,
        use_kalman_filter: bool = True,
    ) -> None:
        self.zeas: List[ZEAConfig] = list(zeas)
        self.params = params or KFRollingGainParams()
        self.use_kalman_filter = bool(use_kalman_filter)
        self._svc_scale = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._ev_scale = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._vfc_cap = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)

    def act(self, obs: Observation) -> np.ndarray:
        """根据信念状态相对日前锚点的偏差输出物理设定点 (Z, 4)。"""
        da = obs.day_ahead_slot
        anchor = da["x_bar_da"]
        if self.use_kalman_filter:
            dev = obs.belief_state - anchor
        else:
            raw = obs.raw_telemetry_norm
            proxy = np.stack([raw[:, 0], raw[:, 2], raw[:, 1] * 0.4, raw[:, 4]], axis=1)
            dev = proxy - anchor

        p = self.params
        ev_kw = da["p_ref_ch"] + p.gain_ev_residual * dev[:, 0] * self._ev_scale
        sv_unit = da["s_ref"] + (p.gain_sv_bdl * dev[:, 1] + p.gain_sv_idl * dev[:, 2]) * self._svc_scale
        mig_unit = np.clip(
            0.25 * da["b_mig_bar"] + p.gain_mig_idl * np.maximum(dev[:, 2], 0.0) * self._svc_scale,
            0.0,
            da["b_mig_bar"],
        )
        vfc_unit = np.clip(
            (p.gain_vfc_bdl * np.maximum(dev[:, 1], 0.0) + p.gain_vfc_idl * np.maximum(dev[:, 2], 0.0))
            * self._svc_scale,
            0.0,
            self._vfc_cap,
        )
        return np.column_stack([ev_kw, sv_unit, mig_unit, vfc_unit]).astype(np.float64)


class StochasticDispatchPolicy:
    """SSD：情景随机规划期望追索调度（风险中性、无滤波与电池老化感知）。"""

    name = "SSD"
    style = "projected"

    def __init__(self, zeas: Sequence[ZEAConfig]) -> None:
        self.zeas = list(zeas)
        self._ev_cap = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._sv_cap = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._vfc_cap = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)

    def act(self, obs: Observation) -> np.ndarray:
        """按含噪实时观测期望代理做加权追索 (Z, 4)。"""
        da = obs.day_ahead_slot
        ev_est = obs.raw_telemetry_norm[:, 0] * self._ev_cap
        sv_est = obs.raw_telemetry_norm[:, 1] * self._sv_cap
        bdl_est = obs.raw_telemetry_norm[:, 2] * self._sv_cap

        ev_kw = 0.55 * da["p_ref_ch"] + 0.45 * ev_est
        sv_unit = 0.50 * da["s_ref"] + 0.50 * (0.82 * sv_est + 0.35 * bdl_est)
        mig_unit = np.clip(0.32 * np.maximum(sv_est - sv_unit, 0.0), 0.0, da["b_mig_bar"])
        vfc_unit = np.clip(0.18 * np.maximum(sv_est + bdl_est - sv_unit - mig_unit, 0.0), 0.0, self._vfc_cap)
        return np.column_stack([ev_kw, sv_unit, mig_unit, vfc_unit]).astype(np.float64)


class AdaptiveRobustPolicy:
    """ARO：自适应鲁棒盒式对冲调度（按最坏上界冗余备载并主动回避 V2G 放电）。"""

    name = "ARO"
    style = "projected"

    def __init__(self, zeas: Sequence[ZEAConfig]) -> None:
        self.zeas = list(zeas)
        self._ev_cap = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._sv_cap = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._vfc_cap = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)

    def act(self, obs: Observation) -> np.ndarray:
        """按不确定盒上界对冲需求波动，输出保守物理设定点 (Z, 4)。"""
        da = obs.day_ahead_slot
        ev_hedge = 1.14 * obs.belief_state[:, 0] * self._ev_cap
        sv_hedge = 1.12 * obs.raw_telemetry_norm[:, 1] * self._sv_cap
        bdl_est = obs.belief_state[:, 1] * self._sv_cap

        ev_kw = np.maximum(0.0, np.maximum(da["p_ref_ch"], np.minimum(ev_hedge, da["p_ref_ch"] + 0.85 * da["r_up_ch"])))
        sv_unit = np.maximum(
            da["s_ref"],
            np.minimum(0.90 * sv_hedge + 0.45 * bdl_est, da["s_ref"] + 0.85 * da["r_up_sv"]),
        )
        mig_unit = np.clip(0.50 * da["b_mig_bar"], 0.0, da["b_mig_bar"])
        vfc_unit = np.clip(0.35 * np.maximum(sv_hedge - sv_unit, 0.0), 0.0, self._vfc_cap)
        return np.column_stack([ev_kw, sv_unit, mig_unit, vfc_unit]).astype(np.float64)


class SingleStationRulePolicy:
    """单站 15 min 规则基线策略：先保离站，再低价充、高价放。"""

    name = "rule"
    style = "projected"

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        """只读单站因果观测字典，输出 [base_kw, up_kw, dn_kw]。"""
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo, hi = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi <= lo:
            return np.array([lo, 0.0, 0.0], dtype=np.float64)

        vec = obs["obs_vec"]
        price = float(vec[2])
        max_gap = float(vec[9]) * 10.0
        c_deg = float(obs["c_deg"])

        if max_gap > 0.1:
            base = hi if price < 0.80 else max(0.0, lo)
        elif price < 0.30:
            base = hi
        elif price > 0.80 and c_deg < 0.10:
            base = lo
        else:
            base = min(max(0.0, lo), hi)

        up = 0.5 * max(0.0, base - lo)
        dn = 0.5 * max(0.0, hi - base)
        return np.array([base, up, dn], dtype=np.float64)


class SingleStationCEMPolicy:
    """单站 15 min 线性参数化策略（供 CEM/EA 优化，raw = tanh(W @ obs + b)）。"""

    name = "cem"
    style = "projected"

    def __init__(self, obs_dim: int = 22) -> None:
        self.obs_dim = int(obs_dim)
        self.W = np.zeros((3, self.obs_dim), dtype=np.float64)
        self.b = np.zeros(3, dtype=np.float64)

    def set_params(self, W: np.ndarray, b: np.ndarray) -> None:
        """写入策略权重矩阵与偏置。"""
        W_arr = np.asarray(W, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        if W_arr.shape != (3, self.obs_dim) or b_arr.shape != (3,):
            raise ValueError("参数形状不匹配")
        self.W = W_arr.copy()
        self.b = b_arr.copy()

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
