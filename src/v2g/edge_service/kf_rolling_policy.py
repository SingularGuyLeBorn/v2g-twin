"""线性卡尔曼滤波滚动控制基线策略（KF-Rolling）。

本模块仅实现基于固定线性反馈增益的实时滚动纠偏基线控制器，
供 Case A–D 作为经典状态滤波滚动对照，不混入环境物理或安全投影代码。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .safety_shield_and_filter import KalmanBeliefFilterParams, ZEAKalmanBeliefFilter
from .zea_workload import ZEAConfig


@dataclass
class KFRollingGainParams(KalmanBeliefFilterParams):
    """线性卡尔曼滚动基线的反馈增益系数（围绕日前状态锚点做线性纠偏）。"""

    gain_ev_residual: float = 0.72    # 充电功率对充电残余偏差的比例增益
    gain_sv_bdl: float = 0.65         # 本地算力对 BDL 积压偏差的增益
    gain_sv_idl: float = 0.55         # 本地算力对 IDL 压力偏差的增益
    gain_mig_idl: float = 0.35        # 跨区迁移对 IDL 压力偏差的增益
    gain_vfc_bdl: float = 0.18        # 辅助算力 VFC 对 BDL 偏差的增益
    gain_vfc_idl: float = 0.22        # 辅助算力 VFC 对 IDL 偏差的增益


class KFRollingLinearController(ZEAKalmanBeliefFilter):
    """KF-Rolling 线性反馈滚动控制器（经典状态滤波 + 固定线性纠偏律）。"""

    def __init__(self, zeas: List[ZEAConfig], params: Optional[KFRollingGainParams] = None):
        self.gain_params = params or KFRollingGainParams()
        self.service_scale = np.array([z.max_local_service_unit for z in zeas], dtype=float)
        self.ev_power_scale = np.array([z.max_ev_charge_kw for z in zeas], dtype=float)
        self.vfc_cap = np.array([z.max_vfc_support_unit for z in zeas], dtype=float)
        super().__init__(zeas, params=self.gain_params)

    def compute_linear_correction(
        self,
        belief_state: np.ndarray,
        day_ahead_anchor: np.ndarray,
        day_ahead_slot: Dict[str, np.ndarray],
        use_kalman_filter: bool = True,
        raw_obs_norm: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """根据信念状态相对日前锚点的偏差，输出未投影的原始修正设定点。"""
        if use_kalman_filter:
            state_dev = belief_state - day_ahead_anchor
        else:
            # 无滤波消融：直接对含噪原始量测做反馈
            assert raw_obs_norm is not None
            raw_proxy = np.stack(
                [raw_obs_norm[:, 0], raw_obs_norm[:, 2], raw_obs_norm[:, 1] * 0.4, raw_obs_norm[:, 4]],
                axis=1,
            )
            state_dev = raw_proxy - day_ahead_anchor

        ref_ev = day_ahead_slot["p_ref_ch"]
        ref_sv = day_ahead_slot["s_ref"]
        mig_budget = day_ahead_slot["b_mig_bar"]

        raw_ev_kw = ref_ev + self.gain_params.gain_ev_residual * state_dev[:, 0] * self.ev_power_scale
        raw_sv_unit = ref_sv + (
            self.gain_params.gain_sv_bdl * state_dev[:, 1]
            + self.gain_params.gain_sv_idl * state_dev[:, 2]
        ) * self.service_scale
        raw_mig_unit = np.clip(
            0.25 * mig_budget + self.gain_params.gain_mig_idl * np.maximum(state_dev[:, 2], 0.0) * self.service_scale,
            0.0,
            mig_budget,
        )
        raw_vfc_unit = np.clip(
            (
                self.gain_params.gain_vfc_bdl * np.maximum(state_dev[:, 1], 0.0)
                + self.gain_params.gain_vfc_idl * np.maximum(state_dev[:, 2], 0.0)
            )
            * self.service_scale,
            0.0,
            self.vfc_cap,
        )
        return raw_ev_kw, raw_sv_unit, raw_mig_unit, raw_vfc_unit
