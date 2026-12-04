"""P1 统一观测器族：消费外部可观测 BatteryMeasurement 并输出 BatteryStateSohEstimate。

信息边界：
- 在线观测器（EKF / Dual-EKF / PINN / Mamba / TTA / 在线波形）仅消费 BatteryMeasurement；
- OracleTruthObserver 与 OracleNoisyBiasedTruthObserver 通过显式 provide_truth() 接收真值，
  其输出标记 is_oracle=True，用于上界与敏感性基准对照。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...problem.battery.battery_contracts import (
    BatteryMeasurement,
    BatteryStateSohEstimate,
    BatteryStateTrue,
)
from ...problem.battery.battery_spec import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryThermalSpec,
    EVBatteryUnitSpec,
)
from ...problem.battery.cycle_and_calendar_aging import (
    CalendarAgingLaw,
    compute_aggregate_cycle_and_calendar_aging,
    compute_cycle_damage_step,
    marginal_degradation_price_cny_kwh,
)
from ...problem.battery.electro_thermal_dynamics import (
    ac_to_dc_power_kw,
    ac_to_dc_power_kw_array,
    compute_effective_resistances,
    predict_ecm_1rc,
    step_thermal_core_surface_2node,
)
from .conformal_uncertainty import OnlineHIExtractor, SplitConformalCalibrator
from .continual_tta_adapter import ContinualTTAMambaAdapter
from .kalman_filters import (
    KalmanNoiseSpec,
    KalmanTwinState,
    dual_ekf_step,
    ekf_step,
    initial_kalman_twin_state,
)
from .pinn_soh_estimator import PinnSohEstimator
from .sequence_soh_models import build_sequence_input, load_mamba_checkpoint

import torch


def _assemble_estimate(
    method: str,
    soh: np.ndarray,
    unc: np.ndarray,
    r0: np.ndarray,
    temp: np.ndarray,
    soc: np.ndarray,
    aging_spec: BatteryAgingSpec,
    calendar_law: CalendarAgingLaw,
    age_days: np.ndarray,
    chemistry: str,
    fidelity: str,
    is_oracle: bool = False,
    v_rc1: Optional[np.ndarray] = None,
    v_rc2: Optional[np.ndarray] = None,
    s_hys: Optional[np.ndarray] = None,
) -> BatteryStateSohEstimate:
    """由 (SOH, 不确定度, R0, 温度, SOC) 派生边际折寿价与日历速率并装配契约对象。"""
    c_deg = np.array([marginal_degradation_price_cny_kwh(float(s), aging_spec, float(t))
                      for s, t in zip(soc, temp)])
    cal = np.array([calendar_law.rate_pct_per_hour(float(s), float(t), float(a))
                    for s, t, a in zip(soc, temp, age_days)])
    return BatteryStateSohEstimate(
        soh_est=np.clip(soh, 0.0, 1.2), soh_uncertainty=unc, r0_est_ohm=r0, temp_est_c=temp,
        soc_est=soc, marginal_aging_cny_kwh=c_deg, calendar_rate_pct_h=cal,
        v_rc1_est_v=v_rc1, v_rc2_est_v=v_rc2, s_hys_est=s_hys,
        method=method, chemistry=chemistry, fidelity=fidelity, is_oracle=is_oracle,  # type: ignore[arg-type]
    )


class OracleTruthObserver:
    """Oracle 观测器：直接读取 BatteryStateTrue，仅作性能上界，输出 is_oracle=True。"""

    method = "ground_truth"

    def __init__(self, aging_spec: Optional[BatteryAgingSpec] = None,
                 calendar_law: Optional[CalendarAgingLaw] = None, chemistry: str = "NMC") -> None:
        self.aging_spec = aging_spec or BatteryAgingSpec()
        self.calendar_law = calendar_law or CalendarAgingLaw(chemistry)
        self.chemistry = chemistry
        self._truth: Optional[BatteryStateTrue] = None

    def reset(self, context: Any = None) -> None:
        self._truth = None

    def provide_truth(self, truth: BatteryStateTrue) -> None:
        """显式注入真值（仅 Oracle 类允许存在此入口）。"""
        self._truth = truth

    def _perturb(self, soh: np.ndarray) -> np.ndarray:
        return soh

    def estimate(self, measurement: BatteryMeasurement) -> BatteryStateSohEstimate:
        if self._truth is None:
            raise RuntimeError("Oracle 观测器需先调用 provide_truth()")
        t = self._truth
        a = lambda x: np.atleast_1d(np.asarray(x, dtype=np.float64))  # noqa: E731
        soh = self._perturb(a(t.soh))
        n = soh.shape[0]
        return _assemble_estimate(
            self.method, soh, np.zeros(n), a(t.r0_eff_ohm) * np.ones(n), a(t.t_surf_c) * np.ones(n),
            a(t.soc) * np.ones(n), self.aging_spec, self.calendar_law,
            np.full(n, float(t.age_days)), self.chemistry, t.fidelity, is_oracle=True,
            v_rc1=a(t.v_rc1) * np.ones(n), v_rc2=a(t.v_rc2) * np.ones(n), s_hys=a(t.s_hys) * np.ones(n))


class OracleNoisyBiasedTruthObserver(OracleTruthObserver):
    """真值 + 乘性偏差 + 加性噪声的 SOH 误差敏感性对照（Oracle 派生，非可部署算法）。"""

    method = "noisy_biased_truth"

    def __init__(self, bias: float = 0.0, noise_std: float = 0.0, rng: Optional[object] = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.bias = float(bias)
        self.noise_std = float(noise_std)
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def _perturb(self, soh: np.ndarray) -> np.ndarray:
        out = soh * (1.0 + self.bias)
        if self.noise_std > 0.0:
            out = out + np.array([float(self.rng.normal(0.0, self.noise_std)) for _ in range(out.shape[0])])
        return np.clip(out, 0.0, 1.0)


class _FilterBackedObserver:
    """带逐车 SOC/极化滤波与自洽损伤推进的非 Oracle 观测器基类。"""

    method = "base"
    uses_dual_ekf = False

    def __init__(
        self,
        units: Sequence[EVBatteryUnitSpec],
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        aging_spec: Optional[BatteryAgingSpec] = None,
        calendar_law: Optional[CalendarAgingLaw] = None,
        kalman_noise: Optional[KalmanNoiseSpec] = None,
        soh_prior: float = 0.95,
        default_uncertainty: float = 0.025,
        rng: Optional[object] = None,
        chemistry: str = "NMC",
    ) -> None:
        self.units = list(units)
        self._pos = {u.index: i for i, u in enumerate(self.units)}
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.a_spec = aging_spec or BatteryAgingSpec()
        self.calendar_law = calendar_law or CalendarAgingLaw(chemistry)
        self.k_noise = kalman_noise or KalmanNoiseSpec()
        self.soh_prior = float(soh_prior)
        self.default_uncertainty = float(default_uncertainty)
        self.rng = rng if rng is not None else np.random.RandomState(0)
        self.chemistry = chemistry
        self.reset()

    def reset(self, context: Any = None) -> None:
        self.twins: List[KalmanTwinState] = []
        for u in self.units:
            tw = initial_kalman_twin_state(u, self.rng, self.e_spec, self.k_noise)
            tw.h_cap_hat = self.soh_prior
            self.twins.append(tw)
        self.h_est = np.full(len(self.units), self.soh_prior)
        self.unc = np.full(len(self.units), self.default_uncertainty)
        self._r0 = np.full(len(self.units), self.e_spec.r0_ohm)

    # ---- 子类钩子 ----
    def _soh_update(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        """更新 self.h_est[pos] 与 self.unc[pos]（默认：沿用损伤推进值）。"""

    def _post_filter(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        """滤波后钩子（在线波形观测器用）。"""

    def estimate(self, measurement: BatteryMeasurement) -> BatteryStateSohEstimate:
        m = measurement
        n = m.n_units
        soh = np.zeros(n); unc = np.zeros(n); r0 = np.zeros(n)
        temp = np.zeros(n); soc = np.zeros(n); v1 = np.zeros(n); v2 = np.zeros(n); sh = np.zeros(n)
        age = np.full(n, 365.0) if m.age_days is None else np.asarray(m.age_days, dtype=float)
        for k in range(n):
            pos = self._pos[int(m.unit_ids[k])]
            unit, tw = self.units[pos], self.twins[pos]
            p_ac = float(m.p_ac_kw[k])
            t_surf = float(m.t_surf_c[k])
            if bool(m.packet_dropped[k]):
                z, v, _, _, _, _ = predict_ecm_1rc(unit.e_nom_kwh, tw.z_hat, tw.v_rc1_hat, p_ac,
                                                  self.h_est[pos], self.e_spec, m.dt_hours)
                tw.z_hat, tw.v_rc1_hat = float(np.clip(z, 0.0, 1.0)), float(v)
            elif self.uses_dual_ekf:
                self.twins[pos] = tw = self._step_filter(
                    pos, unit, tw, p_ac, float(m.v_term_v[k]), t_surf, m.dt_hours,
                    i_pack_a=float(m.i_pack_a[k]), t_amb_c=float(m.t_amb_c[k]),
                )
            else:
                self.twins[pos] = tw = ekf_step(unit, tw, p_ac, self.h_est[pos], float(m.v_term_v[k]),
                                               self.e_spec, self.k_noise, m.dt_hours)
            # 自洽损伤推进：基于估计 SOC、量测温度与已执行功率递推 SOH 退化
            p_dc = ac_to_dc_power_kw(p_ac, self.e_spec)
            dmg, *_ = compute_cycle_damage_step(
                tw.z_hat, p_dc * m.dt_hours, self.a_spec, m.dt_hours, t_surf)
            self.h_est[pos] = float(np.clip(self.h_est[pos] - dmg * 0.01, 0.0, 1.0))
            self._post_filter(pos, k, m)
            self._soh_update(pos, k, m)
            if self.uses_dual_ekf:
                self._r0[pos] = tw.r0_hat_ohm
            else:
                self._r0[pos] = compute_effective_resistances(self.h_est[pos], t_surf, self.e_spec)[0]
            soh[k], unc[k], r0[k] = self.h_est[pos], self.unc[pos], self._r0[pos]
            temp[k], soc[k] = t_surf, tw.z_hat
            v1[k], v2[k], sh[k] = tw.v_rc1_hat, tw.v_rc2_hat, tw.s_hys_hat
        return _assemble_estimate(self.method, soh, unc, r0, temp, soc, self.a_spec, self.calendar_law,
                                  age, self.chemistry, m.fidelity, False, v1, v2, sh)


class EKFVoltageObserver(_FilterBackedObserver):
    """1RC EKF 观测器：SOC/极化由 EKF 估计，SOH 由自洽损伤推进。"""

    method = "ekf"


class DualEKFVoltageObserver(_FilterBackedObserver):
    """Dual-EKF 观测器：在线联合估计 SOC、[R0, 有效容量] 与因果核心温度，R0 同步耦合 Rp1/Rp2。"""

    method = "dual_ekf"
    uses_dual_ekf = True

    def __init__(self, units: Sequence[EVBatteryUnitSpec], thermal_spec: Optional[BatteryThermalSpec] = None,
                 kalman_noise: Optional[KalmanNoiseSpec] = None, **kw: Any) -> None:
        self.t_spec = thermal_spec or BatteryThermalSpec()
        if kalman_noise is None:
            kalman_noise = KalmanNoiseSpec(
                h_eff_blend_cap=1.0,
                h_pull_cap=1.0,
                dual_q_theta_diag=(8e-7, 2e-4),
                init_theta_cov=(4e-3, 1e-2),
            )
        super().__init__(units, kalman_noise=kalman_noise, **kw)

    def reset(self, context: Any = None) -> None:
        super().reset(context)
        self._t_core_est = np.full(len(self.units), 25.0)
        self._t_init_done = np.zeros(len(self.units), dtype=bool)

    def _step_filter(self, pos: int, unit: EVBatteryUnitSpec, tw: KalmanTwinState,
                     p_ac: float, v_term: float, t_surf: float, dt_hours: float,
                     i_pack_a: float = 0.0, t_amb_c: float = 25.0) -> KalmanTwinState:
        # 因果核心温度观测：基于可观测电流、表面/环境温度量测与 R0 估计推进双节点热方程
        if not self._t_init_done[pos]:
            self._t_core_est[pos] = t_surf
            self._t_init_done[pos] = True
            self.twins[pos].r0_hat_ohm = compute_effective_resistances(tw.h_cap_hat, t_surf, self.e_spec)[0]
            tw = self.twins[pos]
        t_core = float(self._t_core_est[pos])
        r0_base, rp1_b, rp2_b = compute_effective_resistances(tw.h_cap_hat, t_core, self.e_spec)
        sc = float(np.clip(tw.r0_hat_ohm / max(1e-4, r0_base), 0.4, 3.0))
        r_heat = max(self.t_spec.thermal_r_ohm * sc, tw.r0_hat_ohm + (rp1_b + rp2_b) * sc)
        _, t_core_next, _ = step_thermal_core_surface_2node(
            t_core, t_surf, (i_pack_a ** 2) * r_heat, t_amb_c, self.t_spec, dt_hours=dt_hours
        )
        self._t_core_est[pos] = t_core_next
        e_use = self.e_spec if abs(sc - 1.0) < 1e-6 else BatteryElectricalSpec(
            **{**self.e_spec.__dict__, "rp_ohm": self.e_spec.rp_ohm * sc, "rp2_ohm": self.e_spec.rp2_ohm * sc}
        )
        return dual_ekf_step(unit, tw, p_ac, self.h_est[pos], v_term, e_use, self.k_noise,
                             t_core_est_c=t_core_next, dt_hours=dt_hours)

    def _soh_update(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        self.h_est[pos] = self.twins[pos].h_cap_hat


class PinnHiFeatureObserver(_FilterBackedObserver):
    """PINN 观测器：使用量测中的 16 维 HI 与循环序号；无 HI 时沿用损伤推进。"""

    method = "pinn"

    def __init__(self, units: Sequence[EVBatteryUnitSpec], model: Optional[PinnSohEstimator] = None,
                 calibrator: Optional[SplitConformalCalibrator] = None, **kw: Any) -> None:
        self.model = model or PinnSohEstimator()
        self.calibrator = calibrator or SplitConformalCalibrator()
        super().__init__(units, **kw)

    def _soh_update(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        if m.hi_features is not None and m.cycle_index is not None:
            self.h_est[pos] = float(np.clip(self.model.predict(m.hi_features[k], float(m.cycle_index[k])), 0.0, 1.0))
        self.unc[pos] = self.calibrator.q_hat


class MambaHiSequenceObserver(_FilterBackedObserver):
    """多循环序列 Mamba / PG-Mamba 观测器（可选因果单调非增包络保护）。"""

    method = "mamba"

    def __init__(self, units: Sequence[EVBatteryUnitSpec], ckpt_path: Optional[str] = None,
                 device: str = "cpu", calibrator: Optional[SplitConformalCalibrator] = None,
                 enforce_causal_monotone: bool = False, monotone_slack: float = 0.0, **kw: Any) -> None:
        self.net, meta = load_mamba_checkpoint(ckpt_path, device)
        self.meta = meta
        self.device = device
        self.calibrator = calibrator or SplitConformalCalibrator(q_hat=0.015)
        self.enforce_causal_monotone = bool(enforce_causal_monotone)
        self.monotone_slack = float(monotone_slack)
        super().__init__(units, **kw)

    def reset(self, context: Any = None) -> None:
        super().reset(context)
        self._mono_cap = np.full(len(self.units), np.inf)

    def predict_sequence(self, seq_features: np.ndarray, seq_cycles: np.ndarray) -> float:
        xt = build_sequence_input(seq_features, seq_cycles, self.meta["seq_len"], self.meta["feat_mean"],
                                  self.meta["feat_std"], self.meta["t_max"])
        with torch.no_grad():
            out = self.net(torch.tensor(xt, dtype=torch.float32, device=self.device))
        return float(np.clip(out.item(), 0.0, 1.2))

    def _soh_update(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        if m.seq_hi_features is not None and m.seq_cycle_indices is not None:
            raw = float(np.clip(self.predict_sequence(m.seq_hi_features[k], m.seq_cycle_indices[k]), 0.0, 1.0))
            if self.enforce_causal_monotone:
                raw = min(raw, float(self._mono_cap[pos]) + self.monotone_slack)
                self._mono_cap[pos] = raw
            self.h_est[pos] = raw
        self.unc[pos] = self.calibrator.q_hat


class TTAMambaHiSequenceObserver(_FilterBackedObserver):
    """持续 TTA 观测器：estimate 为纯预测；标签到达后调用 adapt_with_label 在线适配。"""

    method = "mamba_tta"

    def __init__(self, units: Sequence[EVBatteryUnitSpec], adapter: Optional[ContinualTTAMambaAdapter] = None,
                 **kw: Any) -> None:
        self.adapter = adapter or ContinualTTAMambaAdapter()
        super().__init__(units, **kw)

    def _soh_update(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        if m.seq_hi_features is not None and m.seq_cycle_indices is not None:
            self.h_est[pos] = float(np.clip(self.adapter.predict(m.seq_hi_features[k], m.seq_cycle_indices[k]), 0.0, 1.0))
        self.unc[pos] = self.adapter.aci.q_hat

    def adapt_with_label(self, measurement: BatteryMeasurement, soh_labels: np.ndarray) -> List[Dict[str, float]]:
        """延迟到达的实验室标签：对每个单元执行一次先验预测→ACI→微调。"""
        if measurement.seq_hi_features is None or measurement.seq_cycle_indices is None:
            raise ValueError("适配需要 seq_hi_features 与 seq_cycle_indices")
        return [self.adapter.adapt(measurement.seq_hi_features[k], measurement.seq_cycle_indices[k], float(y))
                for k, y in enumerate(np.asarray(soh_labels).reshape(-1))]


class WaveformR0VoltageObserver(_FilterBackedObserver):
    """闭环在线观测器：基于阶跃压降回归在线提取 R0 并将内阻增长映射为 SOH 估计。"""

    method = "online_waveform"

    def __init__(self, units: Sequence[EVBatteryUnitSpec], calibrator: Optional[SplitConformalCalibrator] = None,
                 min_points_for_update: int = 6, r0_to_soh_slope: float = 0.12,
                 blend_prior: float = 0.95, soh_floor: float = 0.70, **kw: Any) -> None:
        self.calibrator = calibrator or SplitConformalCalibrator(alpha=0.10, q_hat=0.015)
        self.min_points = int(min_points_for_update)
        self.r0_slope = float(r0_to_soh_slope)     # 内阻每增长 100% 对应 SOH 下修 [工程整定]
        self.blend_prior = float(blend_prior)
        self.soh_floor = float(soh_floor)
        super().__init__(units, **kw)
        self.extractor = OnlineHIExtractor(self.e_spec, r0_ref_ohm=self.e_spec.r0_ohm)

    def reset(self, context: Any = None) -> None:
        super().reset(context)
        if hasattr(self, "extractor"):
            self.extractor.reset()

    def _post_filter(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        tw = self.twins[pos]
        self._hi = self.extractor.record(int(m.unit_ids[k]), float(m.i_pack_a[k]), float(m.v_term_v[k]),
                                         tw.z_hat, tw.v_rc1_hat)

    def _soh_update(self, pos: int, k: int, m: BatteryMeasurement) -> None:
        hi = self._hi
        if hi["n_pts"] >= self.min_points:
            h_r0 = float(np.clip(1.0 - self.r0_slope * max(0.0, hi["r0_ratio"] - 1.0), self.soh_floor, 1.0))
            self.h_est[pos] = float(np.clip(self.blend_prior * self.h_est[pos] + (1 - self.blend_prior) * h_r0, 0.5, 1.0))
        self.unc[pos] = self.calibrator.q_hat


class AggregateFleetBatteryObserver:
    """区域聚合车队观测器（向量化 Z 维，消费 BatteryMeasurement）。

    通过库仑计数与 OCV 电压校正更新 SOC，通过欧姆压降在线辨识 R0，
    并借助因果退化模型递推 SOH 与共形不确定度区间。
    """

    method = "agg_kf"
    is_oracle = False

    def __init__(
        self,
        n_zones: int,
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        aging_spec: Optional[BatteryAgingSpec] = None,
        calendar_law: Optional[CalendarAgingLaw] = None,
        chemistry: str = "NMC",
        init_soc: float = 0.56,
        init_soh: float = 0.97,
        init_unc: float = 0.015,
        soc_gain: float = 0.15,
        r0_ema: float = 0.10,
    ) -> None:
        self.n_zones = int(n_zones)
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.a_spec = aging_spec or BatteryAgingSpec()
        self.calendar_law = calendar_law or CalendarAgingLaw(chemistry)
        self.chemistry = chemistry
        self._init_soc = float(init_soc)
        self._init_soh = float(init_soh)
        self._init_unc = float(init_unc)
        self._soc_gain = float(soc_gain)
        self._r0_ema = float(r0_ema)
        self.reset()

    def reset(self, context: Any = None) -> None:
        """重置聚合车队估计状态（从 context 字典读取初始 SOC/SOH 先验）。"""
        init_soc = self._init_soc
        init_soh = self._init_soh
        ev_cnt = np.ones(self.n_zones, dtype=np.float64)
        if isinstance(context, dict):
            init_soc = float(context.get("init_soc", init_soc))
            init_soh = float(context.get("init_soh", init_soh))
            if "equiv_ev_count" in context and context["equiv_ev_count"] is not None:
                ev_cnt = np.maximum(np.asarray(context["equiv_ev_count"], dtype=np.float64), 1.0)
        self._equiv_ev_count = ev_cnt
        self.soc_est = np.full(self.n_zones, init_soc, dtype=np.float64)
        self.soh_est = np.full(self.n_zones, init_soh, dtype=np.float64)
        self.r0_est = np.full(self.n_zones, self.e_spec.agg_r0_nominal_ohm, dtype=np.float64)
        self.unc_est = np.full(self.n_zones, self._init_unc, dtype=np.float64)

    def snapshot(self) -> Dict[str, Any]:
        """导出可恢复的内部估计快照。"""
        return {
            "soc_est": self.soc_est.copy(),
            "soh_est": self.soh_est.copy(),
            "r0_est": self.r0_est.copy(),
            "unc_est": self.unc_est.copy(),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        """从快照精确恢复内部估计状态。"""
        self.soc_est = np.asarray(snap["soc_est"], dtype=np.float64).copy()
        self.soh_est = np.asarray(snap["soh_est"], dtype=np.float64).copy()
        self.r0_est = np.asarray(snap["r0_est"], dtype=np.float64).copy()
        self.unc_est = np.asarray(snap["unc_est"], dtype=np.float64).copy()

    def estimate(self, measurement: BatteryMeasurement) -> BatteryStateSohEstimate:
        """基于外部量测推进聚合车队状态估计并输出标准契约。"""
        p_ac = np.asarray(measurement.p_ac_kw, dtype=np.float64)
        i_a = np.asarray(measurement.i_pack_a, dtype=np.float64)
        v_term = np.asarray(measurement.v_term_v, dtype=np.float64)
        t_surf = np.asarray(measurement.t_surf_c, dtype=np.float64)
        dt_h = float(measurement.dt_hours)
        ev_cnt = self._equiv_ev_count
        age = (
            np.asarray(measurement.age_days, dtype=np.float64)
            if measurement.age_days is not None
            else np.full(self.n_zones, 365.0, dtype=np.float64)
        )

        # 1. 库仑计数先验 + 端电压 OCV 因果校正
        eta_c = np.full(self.n_zones, self.e_spec.eta_c, dtype=np.float64)
        eta_d = np.full(self.n_zones, self.e_spec.eta_d, dtype=np.float64)
        p_dc_net, p_dc_abs = ac_to_dc_power_kw_array(p_ac, eta_c, eta_d)
        cap_kwh = np.maximum(
            ev_cnt * self.a_spec.agg_pack_energy_kwh * self.soh_est * self.a_spec.agg_active_to_total_fleet_mult,
            1.0,
        )
        soc_pred = np.clip(
            self.soc_est + (p_dc_net * dt_h) / cap_kwh,
            self.e_spec.soc_min,
            self.e_spec.soc_max,
        )
        v_pred = np.asarray(self.e_spec.ocv(soc_pred), dtype=np.float64) - self.r0_est * i_a
        dv = v_term - v_pred
        # 粗略 dOCV/dSOC ≈ 100 V（360V→440V 跨度），仅在非丢包且电流非极大时微调
        valid = ~np.asarray(measurement.packet_dropped, dtype=bool)
        soc_corr = np.where(valid, self._soc_gain * np.clip(dv / 100.0, -0.05, 0.05), 0.0)
        self.soc_est = np.clip(soc_pred + soc_corr, self.e_spec.soc_min, self.e_spec.soc_max)

        # 2. 在线 R0 更新（仅在有足够电流且未丢包时根据压降更新）
        active_i = valid & (np.abs(i_a) >= 2.0)
        v_ocv_est = np.asarray(self.e_spec.ocv(self.soc_est), dtype=np.float64)
        r0_obs = np.where(active_i, np.clip((v_ocv_est - v_term) / np.where(active_i, i_a, 1.0), 0.01, 0.30), self.r0_est)
        self.r0_est = np.where(active_i, (1.0 - self._r0_ema) * self.r0_est + self._r0_ema * r0_obs, self.r0_est)

        # 3. 因果循环 + 日历损伤推进 SOH 估计
        d_cyc, d_cal, _ = compute_aggregate_cycle_and_calendar_aging(
            self.soc_est, t_surf, self.r0_est, p_dc_abs * dt_h, ev_cnt,
            float(np.mean(age)), dt_h, self.e_spec, self.a_spec, self.calendar_law,
        )
        self.soh_est = np.maximum(self.a_spec.agg_soh_floor, self.soh_est - (d_cyc + d_cal) * 0.01)

        return _assemble_estimate(
            self.method, self.soh_est.copy(), self.unc_est.copy(), self.r0_est.copy(),
            t_surf.copy(), self.soc_est.copy(), self.a_spec, self.calendar_law,
            age, self.chemistry, "aggregate", False,
        )


class FieldPartialChargeObserver:
    """实车无 OCV 依赖局充健康观测器：直接由局部电压窗多模态特征与 ACI 导出 BatteryStateSohEstimate。

    设计遵循严密信息边界：不读 Oracle 真值、不依赖车企保密 OCV 查表及漂移的 BMS SOC，
    既可直接消费 FieldChargingSegment 实车充电切片，也兼容标准 BatteryMeasurement 闭环接口。
    """

    method = "field_partial_multimodal"

    def __init__(
        self,
        n_zones: int = 10,
        q_ref_ah: float = 38.0,
        tta_adapter: Optional[Any] = None,
        alpha_target: float = 0.10,
        gamma_aci: float = 0.05,
        init_unc: float = 0.015,
        use_mono_filter: bool = True,
        chemistry: str = "NMC",
    ) -> None:
        self.n_zones = int(n_zones)
        self.q_ref_ah = max(1.0, float(q_ref_ah))
        self.tta_adapter = tta_adapter
        self.use_mono_filter = bool(use_mono_filter)
        self.chemistry = chemistry
        self.e_spec = BatteryElectricalSpec()
        self.a_spec = BatteryAgingSpec()
        self.calendar_law = CalendarAgingLaw(chemistry)
        from .conformal_uncertainty import AdaptiveConformalCalibrator
        from .multimodal_soh_models import CausalMonotoneFilter

        self._aci = AdaptiveConformalCalibrator(
            alpha_target=alpha_target, gamma_aci=gamma_aci, window_len=48, init_q_hat=float(init_unc)
        )
        self._mono_filters = [CausalMonotoneFilter(alpha_ema=0.35, max_rebound=0.0) for _ in range(self.n_zones)]
        self._fallback = AggregateFleetBatteryObserver(
            n_zones=self.n_zones,
            electrical_spec=self.e_spec,
            aging_spec=self.a_spec,
            calendar_law=self.calendar_law,
            chemistry=chemistry,
            init_unc=init_unc,
        )
        self.last_cell_spread_v = np.zeros(self.n_zones, dtype=np.float64)
        self.reset()

    def reset(self, context: Any = None) -> None:
        self._fallback.reset(context)
        self.soh_est = self._fallback.soh_est.copy()
        self.unc_est = self._fallback.unc_est.copy()
        self.last_cell_spread_v = np.zeros(self.n_zones, dtype=np.float64)
        for flt in self._mono_filters:
            flt.reset(float(self.soh_est[0]))

    def snapshot(self) -> Dict[str, Any]:
        return {
            "fallback": self._fallback.snapshot(),
            "soh_est": self.soh_est.copy(),
            "unc_est": self.unc_est.copy(),
            "spread": self.last_cell_spread_v.copy(),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self._fallback.restore(snap["fallback"])
        self.soh_est = np.asarray(snap["soh_est"], dtype=np.float64).copy()
        self.unc_est = np.asarray(snap["unc_est"], dtype=np.float64).copy()
        self.last_cell_spread_v = np.asarray(snap["spread"], dtype=np.float64).copy()

    def observe_field_segment(
        self,
        segment: Any,
        zone_idx: int = 0,
        revealed_q_ah: Optional[float] = None,
    ) -> BatteryStateSohEstimate:
        """从实车局充切片提取无 OCV 健康度、ACI 安全半径，并同步记录单体最大压差。"""
        z = int(np.clip(zone_idx, 0, self.n_zones - 1))
        x2d = np.asarray(segment.map_2d, dtype=np.float32)[None, ...]
        x1d = np.asarray(segment.seq_1d, dtype=np.float32)[None, ...]
        xpt = np.asarray(segment.point_15, dtype=np.float32)[None, ...]

        if self.tta_adapter is not None:
            q_pred_ah = float(self.tta_adapter.predict(x2d, x1d, xpt))
            soh_raw = float(np.clip(q_pred_ah / self.q_ref_ah, 0.55, 1.05))
            unc_soh = float(np.clip(self.tta_adapter.aci.q_hat / self.q_ref_ah, 0.005, 0.15))
            if revealed_q_ah is not None:
                self.tta_adapter.adapt(x2d, x1d, xpt, float(revealed_q_ah))
        else:
            # 无外部 PyTorch 权重时，退化采用无 OCV 压窗增量电荷代理回归估算
            dq_partial = float(segment.point_15[5])
            soh_raw = float(np.clip(dq_partial / (0.65 * self.q_ref_ah), 0.55, 1.05))
            unc_soh = float(self._aci.q_hat)
            if revealed_q_ah is not None:
                self._aci.update(float(revealed_q_ah / self.q_ref_ah), soh_raw)

        soh_val = self._mono_filters[z].update(soh_raw) if self.use_mono_filter else soh_raw
        self.soh_est[z] = float(np.clip(soh_val, self.a_spec.agg_soh_floor, 1.05))
        self.unc_est[z] = float(unc_soh)
        self.last_cell_spread_v[z] = float(getattr(segment, "cell_spread_v", 0.0))

        t_est = np.full(self.n_zones, float(segment.point_15[1]), dtype=np.float64)
        soc_est = np.clip(self._fallback.soc_est.copy(), self.e_spec.soc_min, self.e_spec.soc_max)
        age_days = np.full(self.n_zones, 365.0, dtype=np.float64)
        return _assemble_estimate(
            self.method,
            self.soh_est.copy(),
            self.unc_est.copy(),
            self._fallback.r0_est.copy(),
            t_est,
            soc_est,
            self.a_spec,
            self.calendar_law,
            age_days,
            self.chemistry,
            "aggregate",
            False,
        )

    def estimate(self, measurement: BatteryMeasurement) -> BatteryStateSohEstimate:
        """标准 P3 闭环观测接口：滤波估计并返回聚合契约（叠加 ACI 安全半径）。"""
        est = self._fallback.estimate(measurement)
        self.soh_est = est.soh_est.copy()
        self.unc_est = np.maximum(est.soh_uncertainty, float(self._aci.q_hat))
        return BatteryStateSohEstimate(
            soh_est=est.soh_est,
            soh_uncertainty=self.unc_est,
            r0_est_ohm=est.r0_est_ohm,
            temp_est_c=est.temp_est_c,
            soc_est=est.soc_est,
            marginal_aging_cny_kwh=est.marginal_aging_cny_kwh,
            calendar_rate_pct_h=est.calendar_rate_pct_h,
            v_rc1_est_v=est.v_rc1_est_v,
            v_rc2_est_v=est.v_rc2_est_v,
            s_hys_est=est.s_hys_est,
            method=self.method,
            chemistry=est.chemistry,
            fidelity=est.fidelity,
            is_oracle=False,
        )
