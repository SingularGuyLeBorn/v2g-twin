"""P1 外部传感器量测模型：噪声注入、偏置、通信延迟队列与丢包保持。

本模块是物理真相与外部观测之间的唯一边界：
- 输入: BatteryStepResult 的端电压、电流、表面温度等物理端面信号；
- 输出: BatteryMeasurement（严格屏蔽 soc / soh / v_rc / s_hys / t_core / r0 / q_lat）。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Literal, Optional

import numpy as np

from ...core.timebase import DT_15MIN_HOURS
from .battery_contracts import BatteryMeasurement, BatteryStepResult


@dataclass(frozen=True)
class MeasurementNoiseSpec:
    """BMS 与充电桩量测通道误差及 ICT 通信受损规格。"""

    sigma_v_v: float = 0.5            # 端电压高斯测量噪声标准差（V）[文献典型值: 整包 ADC 精度]
    sigma_i_a: float = 0.0            # 电流高斯测量噪声标准差（A，默认 0 以兼容 v1 对拍）
    sigma_t_surf_c: float = 0.0       # 表面温度测量噪声标准差（°C，默认 0 以兼容 v1 对拍）
    voltage_bias_v: float = 0.0       # 端电压系统偏置（V，用于传感器漂移压力测试）
    current_bias_a: float = 0.0       # 电流系统偏置（A，用于安时积分漂移压力测试）
    packet_drop_rate: float = 0.0     # 云-边通信丢包率（0.0 .. 1.0，丢包时保持上一拍陈旧量测）
    comm_delay_steps: int = 0         # 固定通信延迟步数（>= 0，FIFO 环形队列实现）

    def __post_init__(self) -> None:
        if self.sigma_v_v < 0.0 or self.sigma_i_a < 0.0 or self.sigma_t_surf_c < 0.0:
            raise ValueError("传感器噪声标准差不能为负数")
        if not (0.0 <= self.packet_drop_rate <= 1.0):
            raise ValueError(f"packet_drop_rate 必须在 [0, 1] 内，当前为 {self.packet_drop_rate}")
        if self.comm_delay_steps < 0:
            raise ValueError(f"comm_delay_steps 不能为负数，当前为 {self.comm_delay_steps}")


def _draw_normal(rng: object, std: float, size: int) -> np.ndarray:
    """兼容 np.random.RandomState 与 np.random.Generator 的零均值高斯采样。

    当 size==1 时调用标量 rng.normal(0.0, std)，保持确定的 RNG 状态步进序列。
    """
    if std <= 0.0:
        return np.zeros(size, dtype=np.float64)
    if size == 1:
        return np.array([float(rng.normal(0.0, std))], dtype=np.float64)
    return np.asarray(rng.normal(0.0, std, size=size), dtype=np.float64)


def _draw_uniform(rng: object, size: int) -> np.ndarray:
    """兼容 RandomState 与 Generator 的 [0, 1) 均匀分布采样。"""
    return np.asarray(rng.uniform(0.0, 1.0, size=size), dtype=np.float64)


def observe_single_battery_measurement(
    unit_id: int,
    p_ac_kw: float,
    step_result: BatteryStepResult,
    ambient_c: float,
    noise_spec: MeasurementNoiseSpec,
    rng: object,
    step_idx: int = 0,
    dt_hours: float = DT_15MIN_HOURS,
    hi_features: Optional[np.ndarray] = None,
    cycle_index: Optional[float] = None,
    seq_hi_features: Optional[np.ndarray] = None,
    seq_cycle_indices: Optional[np.ndarray] = None,
    include_age_days: bool = True,
) -> BatteryMeasurement:
    """无状态单步单车量测构造（仅含高斯噪声与偏置；sigma_i/sigma_t=0 时仅消耗 1 次 RNG 采样）。"""
    v_noise = _draw_normal(rng, noise_spec.sigma_v_v, 1)[0]
    i_noise = _draw_normal(rng, noise_spec.sigma_i_a, 1)[0]
    t_noise = _draw_normal(rng, noise_spec.sigma_t_surf_c, 1)[0]

    v_meas = float(step_result.u_true_v) + noise_spec.voltage_bias_v + v_noise
    i_meas = float(step_result.i_true_a) + noise_spec.current_bias_a + i_noise
    t_surf_meas = float(step_result.next_state.t_surf_c) + t_noise

    return BatteryMeasurement(
        unit_ids=np.array([int(unit_id)], dtype=np.int64),
        p_ac_kw=np.array([float(p_ac_kw)], dtype=np.float64),
        i_pack_a=np.array([i_meas], dtype=np.float64),
        v_term_v=np.array([v_meas], dtype=np.float64),
        t_surf_c=np.array([t_surf_meas], dtype=np.float64),
        t_amb_c=np.array([float(ambient_c)], dtype=np.float64),
        dt_hours=float(dt_hours),
        step_idx=int(step_idx),
        packet_dropped=np.array([False], dtype=bool),
        comm_delay_steps=np.array([0], dtype=np.int64),
        hi_features=None if hi_features is None else np.asarray(hi_features, dtype=np.float64).reshape(1, 16),
        cycle_index=None if cycle_index is None else np.array([float(cycle_index)], dtype=np.float64),
        seq_hi_features=(
            None if seq_hi_features is None else np.asarray(seq_hi_features, dtype=np.float64)[None, :, :]
        ),
        seq_cycle_indices=(
            None if seq_cycle_indices is None else np.asarray(seq_cycle_indices, dtype=np.float64)[None, :]
        ),
        age_days=(
            np.array([float(step_result.next_state.age_days)], dtype=np.float64)
            if include_age_days
            else None
        ),
        fidelity="per_ev",
    )


class BatterySensorChannel:
    """带 FIFO 通信延迟队列与逐单元丢包保持的有状态量测通道。"""

    def __init__(
        self,
        noise_spec: Optional[MeasurementNoiseSpec] = None,
        fidelity: Literal["per_ev", "aggregate"] = "per_ev",
    ) -> None:
        self.noise_spec = noise_spec or MeasurementNoiseSpec()
        self.fidelity: Literal["per_ev", "aggregate"] = fidelity
        self._delay_queue: Deque[BatteryMeasurement] = deque()
        self._last_delivered: Optional[BatteryMeasurement] = None

    def reset(self) -> None:
        """清空延迟队列与上一拍保持缓存。"""
        self._delay_queue.clear()
        self._last_delivered = None

    def sample(
        self,
        unit_ids: np.ndarray,
        p_ac_kw: np.ndarray,
        u_true_v: np.ndarray,
        i_true_a: np.ndarray,
        t_surf_true_c: np.ndarray,
        t_amb_c: np.ndarray,
        rng: object,
        step_idx: int = 0,
        dt_hours: float = DT_15MIN_HOURS,
        hi_features: Optional[np.ndarray] = None,
        cycle_index: Optional[np.ndarray] = None,
        seq_hi_features: Optional[np.ndarray] = None,
        seq_cycle_indices: Optional[np.ndarray] = None,
        age_days: Optional[np.ndarray] = None,
    ) -> BatteryMeasurement:
        """对当前物理端面信号施加噪声、偏置、延迟队列与丢包保持，输出 BatteryMeasurement。"""
        uid = np.asarray(unit_ids, dtype=np.int64).reshape(-1)
        m = uid.shape[0]
        spec = self.noise_spec

        v_raw = np.asarray(u_true_v, dtype=np.float64).reshape(m) + spec.voltage_bias_v + _draw_normal(rng, spec.sigma_v_v, m)
        i_raw = np.asarray(i_true_a, dtype=np.float64).reshape(m) + spec.current_bias_a + _draw_normal(rng, spec.sigma_i_a, m)
        t_raw = np.asarray(t_surf_true_c, dtype=np.float64).reshape(m) + _draw_normal(rng, spec.sigma_t_surf_c, m)
        p_arr = np.asarray(p_ac_kw, dtype=np.float64).reshape(m)
        amb_arr = np.asarray(t_amb_c, dtype=np.float64).reshape(m)

        fresh = BatteryMeasurement(
            unit_ids=uid,
            p_ac_kw=p_arr,
            i_pack_a=i_raw,
            v_term_v=v_raw,
            t_surf_c=t_raw,
            t_amb_c=amb_arr,
            dt_hours=float(dt_hours),
            step_idx=int(step_idx),
            packet_dropped=np.zeros(m, dtype=bool),
            comm_delay_steps=np.full(m, spec.comm_delay_steps, dtype=np.int64),
            hi_features=hi_features,
            cycle_index=cycle_index,
            seq_hi_features=seq_hi_features,
            seq_cycle_indices=seq_cycle_indices,
            age_days=age_days,
            fidelity=self.fidelity,
        )

        # 1. FIFO 通信延迟：队列未满时重复最早可用帧，记录实际有效延迟步数
        if spec.comm_delay_steps > 0:
            self._delay_queue.append(fresh)
            if len(self._delay_queue) > spec.comm_delay_steps:
                delayed = self._delay_queue.popleft()
                eff_delay = spec.comm_delay_steps
            else:
                delayed = self._delay_queue[0]
                eff_delay = max(0, int(step_idx) - int(delayed.step_idx))
        else:
            delayed = fresh
            eff_delay = 0

        # 2. 逐单元丢包：丢包单元沿用上一拍已送达的端电压/电流/表面温度
        if spec.packet_drop_rate > 0.0 and self._last_delivered is not None and self._last_delivered.n_units == m:
            drop_mask = _draw_uniform(rng, m) < spec.packet_drop_rate
            v_out = np.where(drop_mask, self._last_delivered.v_term_v, delayed.v_term_v)
            i_out = np.where(drop_mask, self._last_delivered.i_pack_a, delayed.i_pack_a)
            t_out = np.where(drop_mask, self._last_delivered.t_surf_c, delayed.t_surf_c)
        else:
            drop_mask = np.zeros(m, dtype=bool)
            v_out = delayed.v_term_v
            i_out = delayed.i_pack_a
            t_out = delayed.t_surf_c

        delivered = BatteryMeasurement(
            unit_ids=uid,
            p_ac_kw=p_arr,  # 已下发的本地功率指令本身已知
            i_pack_a=i_out,
            v_term_v=v_out,
            t_surf_c=t_out,
            t_amb_c=delayed.t_amb_c,
            dt_hours=float(dt_hours),
            step_idx=int(step_idx),
            packet_dropped=drop_mask,
            comm_delay_steps=np.full(m, eff_delay, dtype=np.int64),
            hi_features=delayed.hi_features,
            cycle_index=delayed.cycle_index,
            seq_hi_features=delayed.seq_hi_features,
            seq_cycle_indices=delayed.seq_cycle_indices,
            age_days=delayed.age_days,
            fidelity=self.fidelity,
        )
        self._last_delivered = delivered
        return delivered
