"""P3 调度环境统一实例（Aggregate 10-ZEA 365 天 + Per-EV 单站 15 min）。

架构规范：
- 本模块位于 problem/dispatch/，仅依赖 core/、problem/battery/、problem/flexibility/ 与同级模块；
- 所有求解器（馈线潮流、电池观测器、柔性盒求解器、安全护盾、信念滤波器、日前包络合成器、
  AC 事后审计器）均通过构造函数依赖注入。

运行语义：
- legacy_soc_drain=False 时按电池实际净充放电能量更新车队 SOC；
- continuous_across_days=True 时跨日保持电池 SOC/SOH/温度/队列连续演化；
- 护盾干预惩罚统一在环境 reward 内按 -cost(a_exec) - λ*||a_raw - a_exec||² 结算；
- 在线控制与柔性计算统一消费 P1 Observer 输出的 BatteryStateSohEstimate；
- GlobalObs / PerZoneObs 使用显式 ClockTick 与因果 7 日滑动光伏预测 ForecastWindow。
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ...core.protocols import FlexSolver, Observer, Projection, ProjectionResult
from ...core.timebase import ClockTick, DT_15MIN_HOURS, DT_1H_HOURS
from ..battery.battery_contracts import (
    BatteryMeasurement,
    BatteryStateSohEstimate,
    BatteryStateTrue,
)
from ..battery.battery_spec import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryFidelityConfig,
    BatteryThermalSpec,
    EVBatteryUnitSpec,
    make_default_ev_fleet,
)
from ..battery.cycle_and_calendar_aging import CalendarAgingLaw
from ..battery.electro_thermal_dynamics import (
    create_initial_aggregate_battery_state_true,
    create_initial_battery_state_true,
    step_battery_true_aggregate,
    step_battery_true_per_ev,
)
from ..battery.sensor_measurement_model import (
    BatterySensorChannel,
    MeasurementNoiseSpec,
    observe_single_battery_measurement,
)
from ..flexibility.flex_contracts import DayAheadEnvelope, FlexBox, ServiceFlexBox
from ..flexibility.flex_definition import FlexSpec, is_ev_present
from .agc_and_bess import compute_pjm_performance_score, make_synthetic_agc_signal, step_4s_agc_replay, step_4s_agc_replay
from .annual_data_loader import AnnualDataset
from .edge_workload import (
    ZEAConfig,
    build_scaled_zea_configs,
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
    step_edge_service_queues,
)
from .grid_model import ACResult, FeederSolverProtocol, GridFeederSpec, GridResult
from .information_contracts import (
    DispatchAction,
    ForecastWindow,
    GridObservation,
    Observation,
    PrivilegedContext,
)
from .markets import TwoStageMarketSpec, activate_agc_reserve, settle_two_stage_energy
from .problem_spec import ProblemSpec


class AnnualCoupledDispatchEnv:
    """10-ZEA 全年耦合数字孪生调度环境（严格依赖注入、因果隔离、支持 snapshot/clone）。"""

    def __init__(
        self,
        dataset: AnnualDataset,
        spec: ProblemSpec,
        feeder: GridFeederSpec,
        feeder_solver: FeederSolverProtocol,
        battery_observer: Observer,
        flex_solver: FlexSolver,
        envelope_fn: Callable[[AnnualDataset, int, GridFeederSpec, np.ndarray], DayAheadEnvelope],
        belief_filter: Optional[Any] = None,
        shield: Optional[Projection] = None,
        ac_auditor: Optional[Callable[..., ACResult]] = None,
        zeas: Optional[Sequence[ZEAConfig]] = None,
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        thermal_spec: Optional[BatteryThermalSpec] = None,
        aging_spec: Optional[BatteryAgingSpec] = None,
        calendar_law: Optional[CalendarAgingLaw] = None,
        noise_spec: Optional[MeasurementNoiseSpec] = None,
    ) -> None:
        self.dataset = dataset
        self.spec = spec
        self.feeder = feeder
        self.feeder_solver = feeder_solver
        self.battery_observer = battery_observer
        self.flex_solver = flex_solver
        self.envelope_fn = envelope_fn
        self.belief_filter = belief_filter
        self.shield = shield
        self.ac_auditor = ac_auditor

        self.zeas: List[ZEAConfig] = list(zeas) if zeas is not None else build_scaled_zea_configs(spec.n_zones)
        self.n_zones = len(self.zeas)
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.t_spec = thermal_spec or BatteryThermalSpec()
        self.a_spec = aging_spec or BatteryAgingSpec()
        self.calendar_law = calendar_law or CalendarAgingLaw("NMC")
        self.sensor_channel = BatterySensorChannel(
            noise_spec or MeasurementNoiseSpec(
                sigma_v_v=0.18 * spec.obs_noise_scale,
                sigma_i_a=0.40 * spec.obs_noise_scale,
                sigma_t_surf_c=0.25 * spec.obs_noise_scale,
                packet_drop_rate=spec.packet_drop_rate,
            ),
            fidelity="aggregate",
        )

        self._zea_buses = np.array([z.feeder_bus_idx for z in self.zeas], dtype=int)
        self._max_ev_charge_kw = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._max_ev_v2g_kw = np.array([z.max_ev_v2g_kw for z in self.zeas], dtype=np.float64)
        self._max_sv_rate = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._vfc_cap = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)
        self._vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in self.zeas], dtype=np.float64)
        self._equiv_ev_count = np.array([z.equiv_ev_fleet_size for z in self.zeas], dtype=np.float64)
        self._eta_c = np.full(self.n_zones, self.e_spec.eta_c, dtype=np.float64)
        self._eta_d = np.full(self.n_zones, self.e_spec.eta_d, dtype=np.float64)
        self._shared_cap_kw = np.array([z.shared_access_limit_kw for z in self.zeas], dtype=np.float64)

        self._rng = np.random.default_rng(int(spec.seed))
        self._battery_true: Optional[BatteryStateTrue] = None
        self._last_battery_est: Optional[BatteryStateSohEstimate] = None
        self._last_flex: Optional[FlexBox] = None
        self._da_envelope: Optional[DayAheadEnvelope] = None
        self._day_started = False
        self._day_idx = 0
        self._hour_idx = 0
        self._global_step = 0

        self._bdl_backlog = np.zeros(self.n_zones, dtype=np.float64)
        self._ev_residual_kwh = np.zeros(self.n_zones, dtype=np.float64)
        self._p_ev_prev = np.zeros(self.n_zones, dtype=np.float64)
        self._s_sv_prev = np.zeros(self.n_zones, dtype=np.float64)
        self._prev_v_min = 0.99
        self._prev_v_max = 1.01
        self._prev_max_loading = 0.20
        self.zea_graph_adj = self._build_feeder_zea_adjacency()

    def _build_feeder_zea_adjacency(self) -> np.ndarray:
        """按 IEEE 33 节点树最短跳数计算指数衰减归一化区域图邻接矩阵 (Z, Z)。"""
        n_bus = self.feeder.n_bus
        tree_adj = np.zeros((n_bus, n_bus), dtype=np.float64)
        for br in self.feeder.branches:
            u, v = br.from_bus - 1, br.to_bus - 1
            tree_adj[u, v] = tree_adj[v, u] = 1.0
        hop_dist = np.full((n_bus, n_bus), 99, dtype=int)
        for src in range(n_bus):
            hop_dist[src, src] = 0
            queue = [src]
            while queue:
                u = queue.pop(0)
                for v in np.where(tree_adj[u] > 0)[0]:
                    if hop_dist[src, v] > hop_dist[src, u] + 1:
                        hop_dist[src, v] = hop_dist[src, u] + 1
                        queue.append(int(v))
        weights = np.zeros((self.n_zones, self.n_zones), dtype=np.float64)
        for i in range(self.n_zones):
            for j in range(self.n_zones):
                weights[i, j] = math.exp(-0.28 * hop_dist[self._zea_buses[i], self._zea_buses[j]])
        return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)

    def reset_annual(self, start_day_idx: int = 0, init_soh: float = 0.97, seed: Optional[int] = None) -> Observation:
        """初始化全年运行状态并启动首日。"""
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._battery_true = create_initial_aggregate_battery_state_true(
            self.n_zones, init_soh=init_soh, init_soc=0.56, init_temp_c=22.0,
            age_days=365.0 + float(start_day_idx), electrical_spec=self.e_spec,
        )
        self.battery_observer.reset({"init_soc": 0.56, "init_soh": init_soh, "equiv_ev_count": self._equiv_ev_count})
        if self.belief_filter is not None and hasattr(self.belief_filter, "reset"):
            self.belief_filter.reset()

        self._bdl_backlog = np.zeros(self.n_zones, dtype=np.float64)
        self._ev_residual_kwh = np.zeros(self.n_zones, dtype=np.float64)
        self._p_ev_prev = np.zeros(self.n_zones, dtype=np.float64)
        self._s_sv_prev = np.zeros(self.n_zones, dtype=np.float64)
        self._global_step = 0
        self._day_started = False
        return self.reset_day(start_day_idx)

    def reset_day(self, day_idx: int) -> Observation:
        """进入指定交易日：连续模式下跨日保持车队与队列状态连续演化。"""
        if self._battery_true is None:
            return self.reset_annual(start_day_idx=day_idx)

        self._day_idx = int(day_idx)
        self._hour_idx = 0

        if self._day_started and not self.spec.constraints.continuous_across_days:
            # 显式选择非连续模式时在午夜重置队列与 SOC
            self._bdl_backlog = np.zeros(self.n_zones, dtype=np.float64)
            self._ev_residual_kwh = np.zeros(self.n_zones, dtype=np.float64)
            self._battery_true.soc = np.full(self.n_zones, 0.56, dtype=np.float64)
            self.battery_observer.reset({
                "init_soc": 0.56,
                "init_soh": float(np.mean(self._last_battery_est.soh_est)) if self._last_battery_est else 0.97,
                "equiv_ev_count": self._equiv_ev_count,
            })

        if self.belief_filter is not None and hasattr(self.belief_filter, "reset"):
            self.belief_filter.reset()

        # 日前包络基于因果已知的 SOH 估计先验生成
        soh_prior = (
            self._last_battery_est.soh_est.copy()
            if self._last_battery_est is not None
            else np.full(self.n_zones, 0.97, dtype=np.float64)
        )
        self._da_envelope = self.envelope_fn(self.dataset, self._day_idx, self.feeder, soh_prior)
        self._day_started = True

        # 通过零功率观测步获取初始 BatteryStateSohEstimate 与 FlexBox
        meas0 = self._sample_measurement(np.zeros(self.n_zones, dtype=np.float64))
        self._last_battery_est = self.battery_observer.estimate(meas0)
        self._last_flex = self.flex_solver.compute(self._last_battery_est, self.spec)

        # 初拍馈线遥测基线
        grid0 = self.feeder_solver.solve_multi(
            p_by_bus={},
            load_mult=float(self.dataset.feeder_load_mult[self._day_idx, 0]),
            pv_kw=float(self.dataset.pv_output_kw[self._day_idx, 0]),
        )
        self._prev_v_min = float(grid0.v_min)
        self._prev_v_max = float(grid0.v_max)
        self._prev_max_loading = float(grid0.max_loading)
        return self._build_observation()

    def _sample_measurement(self, p_ac_kw: np.ndarray) -> BatteryMeasurement:
        """从物理状态构造外部可观测量测契约 BatteryMeasurement。"""
        assert self._battery_true is not None
        d = self._day_idx
        h = min(self._hour_idx, 23)
        t_amb = float(self.dataset.ambient_temp_c[d, h])
        # 由电流与端电压真值加噪生成量测
        u_true = np.asarray(self.e_spec.ocv(np.asarray(self._battery_true.soc, dtype=np.float64)), dtype=np.float64)
        i_true = -(p_ac_kw / np.maximum(self._equiv_ev_count, 1.0)) * 1000.0 / self.e_spec.agg_v_nom_v
        u_true = u_true - np.asarray(self._battery_true.r0_eff_ohm, dtype=np.float64) * i_true
        return self.sensor_channel.sample(
            unit_ids=np.arange(self.n_zones, dtype=int),
            p_ac_kw=p_ac_kw,
            u_true_v=u_true,
            i_true_a=i_true,
            t_surf_true_c=np.asarray(self._battery_true.t_surf_c, dtype=np.float64),
            t_amb_c=np.full(self.n_zones, t_amb, dtype=np.float64),
            rng=self._rng,
            step_idx=self._global_step,
            dt_hours=DT_1H_HOURS,
            age_days=np.full(self.n_zones, self._battery_true.age_days, dtype=np.float64),
        )

    def _day_ahead_slot_dict(self) -> Dict[str, np.ndarray]:
        assert self._da_envelope is not None
        h = min(self._hour_idx, 23)
        return {
            "p_ref_ch": self._da_envelope.p_ref_ch[h],
            "s_ref": self._da_envelope.s_ref[h],
            "r_up_ch": self._da_envelope.r_up_ch[h],
            "r_down_ch": self._da_envelope.r_down_ch[h],
            "r_up_sv": self._da_envelope.r_up_sv[h],
            "r_down_sv": self._da_envelope.r_down_sv[h],
            "u_ch_lo": self._da_envelope.u_ch_lo[h],
            "u_ch_hi": self._da_envelope.u_ch_hi[h],
            "u_sv_hi": self._da_envelope.u_sv_hi[h],
            "u_tot": self._da_envelope.u_tot[h],
            "b_mig_bar": self._da_envelope.b_mig_bar[h],
            "x_bar_da": self._da_envelope.x_bar_da[h],
        }

    def _build_observation(self) -> Observation:
        """装配完全因果、无未来泄漏与无真值泄漏的 Observation。"""
        assert self._last_battery_est is not None and self._last_flex is not None
        d = self._day_idx
        h = min(self._hour_idx, 23)
        Z = self.n_zones
        da_slot = self._day_ahead_slot_dict()

        # 当前时刻含噪可观测外部遥测（仅当日到达的量测 + 估计队列）
        raw_tel = np.column_stack([
            self.dataset.ev_arrival_kwh[d, h] / 180.0,
            self.dataset.fdl_arrival_unit[d, h] / 60.0,
            self.dataset.bdl_arrival_unit[d, h] / 60.0,
            self.dataset.idl_arrival_unit[d, h] / 60.0,
            self.dataset.zonal_bg_load_kw[d, h] / 120.0,
        ])
        if self.spec.obs_noise_scale > 0:
            raw_tel = raw_tel + self._rng.normal(0.0, 0.02 * self.spec.obs_noise_scale, size=raw_tel.shape)

        if self.belief_filter is not None and hasattr(self.belief_filter, "step"):
            belief_mat = np.asarray(self.belief_filter.step(raw_tel), dtype=np.float64)
        else:
            belief_mat = raw_tel[:, :4].copy()

        # 构造前瞻预测窗（光伏使用因果前 7 日滑动平均预测 pv_forecast_kw）
        t = d * 24 + h
        n_total_h = self.dataset.n_days * 24
        t_end = min(n_total_h, t + 6)
        sl = slice(t, t_end)
        forecast = ForecastWindow(
            ev_arrival_forecast_kwh=self.dataset.ev_arrival_kwh.reshape(n_total_h, Z)[sl],
            fdl_forecast_unit=self.dataset.fdl_arrival_unit.reshape(n_total_h, Z)[sl],
            bdl_forecast_unit=self.dataset.bdl_arrival_unit.reshape(n_total_h, Z)[sl],
            idl_forecast_unit=self.dataset.idl_arrival_unit.reshape(n_total_h, Z)[sl],
            feeder_load_forecast=self.dataset.feeder_load_mult.reshape(n_total_h)[sl],
            pv_forecast_kw=self.dataset.pv_forecast_kw.reshape(n_total_h)[sl],
            buy_price_cny_kwh=self.dataset.buy_price_cny_kwh.reshape(n_total_h)[sl],
            sell_price_cny_kwh=self.dataset.sell_price_cny_kwh.reshape(n_total_h)[sl],
            ambient_temp_c=self.dataset.ambient_temp_c.reshape(n_total_h)[sl],
        )

        # (Z, 18) 分布式局部观测矩阵（全部基于 P1/P2 估计量与因果量测）
        est = self._last_battery_est
        flx = self._last_flex
        per_zone = np.column_stack([
            est.soc_est,
            est.soh_est,
            np.clip(est.temp_est_c / 50.0, 0.0, 1.5),
            self._bdl_backlog / 150.0,
            self._ev_residual_kwh / 250.0,
            da_slot["p_ref_ch"] / np.maximum(self._max_ev_charge_kw, 1.0),
            da_slot["s_ref"] / np.maximum(self._max_sv_rate, 1.0),
            flx.lo_kw / np.maximum(self._max_ev_charge_kw, 1.0),
            flx.hi_kw / np.maximum(self._max_ev_charge_kw, 1.0),
            est.marginal_aging_cny_kwh,
            belief_mat[:, 0],
            belief_mat[:, 1],
            belief_mat[:, 2],
            belief_mat[:, 3],
            raw_tel[:, 4],
            np.full(Z, self.dataset.buy_price_cny_kwh[d, h] / 1.5),
            np.full(Z, self.dataset.sell_price_cny_kwh[d, h] / 1.5),
            np.full(Z, self._prev_v_min),
        ]).astype(np.float64)

        # 集中式全局向量 (10*Z + 12,)
        global_parts = [
            est.soc_est,
            est.soh_est,
            np.clip(est.temp_est_c / 50.0, 0.0, 1.5),
            self._bdl_backlog / 150.0,
            self._ev_residual_kwh / 250.0,
            da_slot["p_ref_ch"] / np.maximum(self._max_ev_charge_kw, 1.0),
            da_slot["s_ref"] / np.maximum(self._max_sv_rate, 1.0),
            flx.lo_kw / np.maximum(self._max_ev_charge_kw, 1.0),
            flx.hi_kw / np.maximum(self._max_ev_charge_kw, 1.0),
            belief_mat[:, 0],
            np.array([
                float(h) / 23.0,
                float(self._day_idx) / max(1.0, float(self.spec.horizon_days - 1)),
                float(self.dataset.buy_price_cny_kwh[d, h]) / 1.5,
                float(self.dataset.sell_price_cny_kwh[d, h]) / 1.5,
                float(self.dataset.pv_forecast_kw[d, h]) / 500.0,
                float(self.dataset.feeder_load_mult[d, h]),
                float(self.dataset.ambient_temp_c[d, h]) / 45.0,
                float(self._prev_v_min),
                float(self._prev_v_max),
                float(self._prev_max_loading),
                float(np.mean(est.soh_uncertainty)),
                float(np.mean(est.marginal_aging_cny_kwh)),
            ], dtype=np.float64),
        ]
        global_vec = np.concatenate(global_parts).astype(np.float64)

        svc_flex = ServiceFlexBox(
            s_lo_unit=np.zeros(Z, dtype=np.float64),
            s_hi_unit=self._max_sv_rate.copy(),
            mig_hi_unit=da_slot["b_mig_bar"].copy(),
            vfc_hi_unit=self._vfc_cap.copy(),
            marginal_kw_per_unit=compute_marginal_service_power_kw_per_unit(self._s_sv_prev, self.zeas),
        )
        return Observation(
            clock=ClockTick(
                day_idx=self._day_idx,
                slot_idx=h,
                step_idx=self._global_step,
                dt_hours=DT_1H_HOURS,
                steps_per_day=24,
            ),
            global_vec=global_vec,
            per_zone_mat=per_zone,
            battery_est=est,
            battery_flex=flx,
            service_flex=svc_flex,
            grid_obs=GridObservation(
                prev_v_min_pu=self._prev_v_min,
                prev_v_max_pu=self._prev_v_max,
                prev_max_loading=self._prev_max_loading,
            ),
            day_ahead_slot=da_slot,
            belief_state=belief_mat,
            raw_telemetry_norm=raw_tel,
            forecast_window=forecast,
        )

    def step_physical_setpoints(
        self, action: Union[DispatchAction, np.ndarray]
    ) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]:
        """执行物理设定点动作：安全护盾投影 -> 边缘算力推进 -> 馈线潮流 -> 真实电池退化 -> 观测器更新。"""
        assert self._battery_true is not None and self._last_flex is not None and self._da_envelope is not None
        d = self._day_idx
        h = self._hour_idx
        Z = self.n_zones
        led = self.spec.ledger
        con = self.spec.constraints

        if isinstance(action, DispatchAction):
            a_raw = np.column_stack([action.ev_kw, action.service_unit, action.idl_mig_unit, action.vfc_unit])
        else:
            a_raw = np.asarray(action, dtype=np.float64).reshape(Z, 4)

        da_slot = self._day_ahead_slot_dict()
        fdl_arr = self.dataset.fdl_arrival_unit[d, h]
        bdl_arr = self.dataset.bdl_arrival_unit[d, h]
        idl_arr = self.dataset.idl_arrival_unit[d, h]
        bg_load_kw = self.dataset.zonal_bg_load_kw[d, h]
        ev_arr_kwh = self.dataset.ev_arrival_kwh[d, h]
        load_mult = float(self.dataset.feeder_load_mult[d, h])
        pv_kw = float(self.dataset.pv_output_kw[d, h])

        if self.shield is not None and con.use_safety_shield:
            proj: ProjectionResult = self.shield.project(
                a_raw,
                self._last_flex,
                {
                    "day_ahead_slot": da_slot,
                    "zonal_bg_load_kw": bg_load_kw,
                    "load_mult": load_mult,
                    "pv_kw": pv_kw,
                    "fdl_arrival_unit": fdl_arr,
                },
            )
            a_exec = np.asarray(proj.a_exec, dtype=np.float64).reshape(Z, 4)
            inv_norm = float(proj.intervention_norm)
            s_trig = bool(proj.triggered)
            s1_trig = bool(proj.stage1_triggered)
            s2_trig = bool(proj.stage2_triggered)
        else:
            ev_lo_clip = -self._max_ev_v2g_kw if con.allow_v2g else np.zeros(Z, dtype=np.float64)
            a_exec = np.column_stack([
                np.clip(a_raw[:, 0], ev_lo_clip, self._max_ev_charge_kw),
                np.clip(a_raw[:, 1], 0.0, self._max_sv_rate),
                np.clip(a_raw[:, 2], 0.0, idl_arr),
                np.clip(a_raw[:, 3], 0.0, self._vfc_cap),
            ])
            inv_norm = float(np.linalg.norm(a_exec - a_raw))
            s_trig = False
            s1_trig = False
            s2_trig = False

        ev_kw, sv_unit, mig_unit, vfc_unit = a_exec[:, 0], a_exec[:, 1], a_exec[:, 2], a_exec[:, 3]

        # 1. 边缘算力队列与功率
        edge_res = step_edge_service_queues(
            fdl_arr, bdl_arr, idl_arr, self._bdl_backlog, sv_unit, mig_unit, vfc_unit
        )
        self._bdl_backlog = edge_res["next_bdl_backlog"]
        sv_kw = compute_service_power_kw(sv_unit, self.zeas)
        vfc_kw = self._vfc_kw_coef * vfc_unit
        ctrl_inj_kw = ev_kw + sv_kw + vfc_kw

        # 2. 馈线潮流求解与可选 AC 事后审计
        bus_inj_map = {z.feeder_bus_idx: float(ctrl_inj_kw[i]) for i, z in enumerate(self.zeas)}
        grid_res: GridResult = self.feeder_solver.solve_multi(
            p_by_bus=bus_inj_map, load_mult=load_mult, pv_kw=pv_kw
        )
        self._prev_v_min = float(grid_res.v_min)
        self._prev_v_max = float(grid_res.v_max)
        self._prev_max_loading = float(grid_res.max_loading)

        ac_res: Optional[ACResult] = None
        if con.audit_ac_power_flow and self.ac_auditor is not None:
            ac_res = self.ac_auditor(self.feeder, bus_inj_map, load_mult, pv_kw)

        # 3. 真实物理电池推进（默认仅按实际电功率推进 SOC）
        soc_drain_ratio = 0.94 if con.legacy_soc_drain else 0.0
        ev_arr_for_soc = ev_arr_kwh if con.legacy_soc_drain else np.zeros(Z, dtype=np.float64)
        batt_step = step_battery_true_aggregate(
            self._battery_true,
            p_ac_kw=ev_kw,
            ev_arrival_energy_kwh=ev_arr_for_soc,
            equiv_ev_count=self._equiv_ev_count,
            eta_charge=self._eta_c,
            eta_discharge=self._eta_d,
            ambient_temp_c=float(self.dataset.ambient_temp_c[d, h]),
            electrical_spec=self.e_spec,
            thermal_spec=self.t_spec,
            aging_spec=self.a_spec,
            calendar_law=self.calendar_law,
            dt_hours=DT_1H_HOURS,
            arrival_soc_drain_ratio=soc_drain_ratio,
        )
        self._battery_true = batt_step.next_state

        # 4. 构造外部量测 -> 运行 P1 Observer -> 更新 P2 FlexBox
        meas = self._sample_measurement(ev_kw)
        self._last_battery_est = self.battery_observer.estimate(meas)
        self._last_flex = self.flex_solver.compute(self._last_battery_est, self.spec)

        # 5. 事后真值账本结算
        buy_p = float(self.dataset.buy_price_cny_kwh[d, h])
        sell_p = float(self.dataset.sell_price_cny_kwh[d, h])
        ev_pos = np.maximum(ev_kw, 0.0)
        ev_neg = np.maximum(-ev_kw, 0.0)
        elec_cost = float(np.sum((ev_pos + sv_kw + vfc_kw) * buy_p - ev_neg * sell_p))

        # 真实退化成本（元）= 总损失百分点 * 等效包折算 (equiv_ev_count * 2.5) * 单包折寿估值 * 归属系数
        deg_cost = float(
            np.sum(batt_step.damage_pct * (self._equiv_ev_count * 2.5) * led.v_loss_cny_per_pt)
            * led.deg_cost_allocation_factor
        )
        dev_cost = float(
            np.sum(np.abs(ev_kw - da_slot["p_ref_ch"])) * led.c_dev_ev_cny_kwh
            + np.sum(np.abs(sv_unit - da_slot["s_ref"])) * led.c_dev_sv_cny_unit
        )
        edge_cost = float(
            np.sum(self._bdl_backlog) * led.c_bdl_backlog_cny
            + np.sum(edge_res["effective_idl_mig"]) * led.c_idl_migration_cny
            + np.sum(vfc_unit) * led.c_vfc_support_cny
            + np.sum(edge_res["missed_fdl"]) * led.c_fdl_miss_cny
            + np.sum(edge_res["missed_idl"]) * led.c_idl_miss_cny
        )
        ev_demand = ev_arr_kwh + self._ev_residual_kwh
        ev_unserved = np.maximum(ev_demand - np.maximum(ev_kw, 0.0), 0.0)
        self._ev_residual_kwh = np.minimum(
            ev_unserved * led.ev_residual_carry_ratio,
            self._max_ev_charge_kw * led.ev_residual_cap_mult,
        )
        ev_unserved_cost = float(np.sum(ev_unserved * led.ev_unserved_drop_ratio) * led.c_ev_unserved_cny_kwh)

        v_viol = max(0.0, con.v_min_pu - float(grid_res.v_min)) + max(0.0, float(grid_res.v_max) - con.v_max_pu)
        l_viol = max(0.0, float(grid_res.max_loading) - con.max_branch_loading)
        feeder_viol_cost = float(
            led.c_feeder_viol_cny * (led.feeder_volt_viol_mult * v_viol + led.feeder_load_viol_mult * l_viol)
        )

        total_cost = elec_cost + deg_cost + dev_cost + edge_cost + ev_unserved_cost + feeder_viol_cost
        # 统一内置护盾 MDP 奖励语义
        reward = -total_cost - float(self.spec.projection.intervention_price_lambda) * (inv_norm ** 2)

        self._p_ev_prev = ev_kw.copy()
        self._s_sv_prev = sv_unit.copy()
        self._hour_idx += 1
        self._global_step += 1

        terminated = self._hour_idx >= 24
        if terminated:
            self._battery_true.age_days += 1.0

        fdl_arr_sum = max(float(np.sum(fdl_arr)), 1e-6)
        ac_diff = float(ac_res.ldf_ac_gap) if ac_res is not None else 0.0
        ac_v_min = float(np.min(ac_res.v_pu)) if ac_res is not None else 1.0
        ac_v_max = float(np.max(ac_res.v_pu)) if ac_res is not None else 1.0
        ac_viol = bool(ac_res is not None and (ac_v_min < con.v_min_pu or ac_v_max > con.v_max_pu))

        info: Dict[str, Any] = {
            "day_idx": self._day_idx,
            "hour_idx": self._hour_idx - 1,
            "a_raw": a_raw,
            "a_exec": a_exec,
            "intervention_norm": inv_norm,
            "shield_triggered": s_trig,
            "stage1_triggered": s1_trig,
            "stage2_triggered": s2_trig,
            "elec_cost": elec_cost,
            "deg_cost": deg_cost,
            "dev_cost": dev_cost,
            "edge_cost": edge_cost,
            "ev_unserved_cost": ev_unserved_cost,
            "feeder_viol_cost": feeder_viol_cost,
            "total_cost": total_cost,
            "ev_unserved_kwh": float(np.sum(ev_unserved)),
            "ev_req_kw": float(np.sum(ev_arr_kwh)),
            "ev_served_kw": float(np.sum(ev_pos)),
            "ev_v2g_kw": float(np.sum(ev_neg)),
            "svc_req_unit": float(np.sum(fdl_arr + bdl_arr + idl_arr)),
            "svc_served_unit": float(np.sum(edge_res["served_fdl"] + edge_res["served_bdl"] + edge_res["served_idl_local"])),
            "fdl_miss_rate": float(np.sum(edge_res["missed_fdl"])) / fdl_arr_sum,
            "bdl_backlog": float(np.sum(self._bdl_backlog)),
            "idl_mig_unit": float(np.sum(edge_res["effective_idl_mig"])),
            "vfc_unit": float(np.sum(vfc_unit)),
            "soh_cycle_fade_pt": float(np.mean(batt_step.cycle_damage_pct)),
            "soh_cal_fade_pt": float(np.mean(batt_step.calendar_damage_pct)),
            "v_min": float(grid_res.v_min),
            "v_max": float(grid_res.v_max),
            "max_loading": float(grid_res.max_loading),
            "feeder_violation": bool(v_viol > 1e-6 or l_viol > 1e-6),
            "p_inj_per_zone": (ctrl_inj_kw + bg_load_kw).copy(),
            "soh_mean_true": float(np.mean(self._battery_true.soh)),
            "soc_mean_true": float(np.mean(self._battery_true.soc)),
            "delta_e_kwh": batt_step.delta_e_kwh.copy(),
            "ac_result": ac_res,
            "ac_max_diff": ac_diff,
            "ac_viol": float(ac_viol),
        }
        next_obs = self._build_observation() if not terminated else self._build_terminal_observation()
        return next_obs, float(reward), terminated, False, info

    def _build_terminal_observation(self) -> Observation:
        """日末终态占位观测（slot_idx 钳位到 23）。"""
        saved_h = self._hour_idx
        self._hour_idx = 23
        obs = self._build_observation()
        self._hour_idx = saved_h
        return obs

    def step_rl_action(self, normalized_action: np.ndarray) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]:
        """将 [-1, 1]^(Z, 4) 归一化动作映射为物理设定点后执行单步推进。"""
        a = np.clip(np.asarray(normalized_action, dtype=np.float64).reshape(self.n_zones, 4), -1.0, 1.0)
        da_slot = self._day_ahead_slot_dict()
        d = self._day_idx
        h = self._hour_idx
        ev_kw = np.where(
            a[:, 0] >= 0.0,
            da_slot["p_ref_ch"] + a[:, 0] * da_slot["r_up_ch"],
            da_slot["p_ref_ch"] + a[:, 0] * da_slot["r_down_ch"],
        )
        sv_unit = np.where(
            a[:, 1] >= 0.0,
            da_slot["s_ref"] + a[:, 1] * da_slot["r_up_sv"],
            da_slot["s_ref"] + a[:, 1] * da_slot["r_down_sv"],
        )
        mig_unit = 0.5 * (a[:, 2] + 1.0) * np.minimum(da_slot["b_mig_bar"], self.dataset.idl_arrival_unit[d, h])
        vfc_unit = 0.5 * (a[:, 3] + 1.0) * self._vfc_cap
        return self.step_physical_setpoints(np.column_stack([ev_kw, sv_unit, mig_unit, vfc_unit]))

    def privileged_context(self, horizon_slots: int = 6) -> PrivilegedContext:
        """仅训练期/Oracle 上界可用：导出当前真实电池隐状态与未来真值窗口。"""
        assert self._battery_true is not None
        t = self._day_idx * 24 + min(self._hour_idx, 23)
        n_total_h = self.dataset.n_days * 24
        t_end = min(n_total_h, t + max(1, int(horizon_slots)))
        sl = slice(t, t_end)
        return PrivilegedContext(
            battery_true=copy.deepcopy(self._battery_true),
            future_ev_arrival_true=self.dataset.ev_arrival_kwh.reshape(n_total_h, self.n_zones)[sl].copy(),
            future_pv_true=self.dataset.pv_output_kw.reshape(n_total_h)[sl].copy(),
            future_load_true=self.dataset.feeder_load_mult.reshape(n_total_h)[sl].copy(),
            future_fdl_true=self.dataset.fdl_arrival_unit.reshape(n_total_h, self.n_zones)[sl].copy(),
            future_bdl_true=self.dataset.bdl_arrival_unit.reshape(n_total_h, self.n_zones)[sl].copy(),
            future_idl_true=self.dataset.idl_arrival_unit.reshape(n_total_h, self.n_zones)[sl].copy(),
            future_bg_load_true=self.dataset.zonal_bg_load_kw.reshape(n_total_h, self.n_zones)[sl].copy(),
        )

    def snapshot(self) -> Dict[str, Any]:
        """生成环境完整可逆状态快照（供 MPC/MCTS/OPD 克隆与反事实分支用）。"""
        return {
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "battery_true": copy.deepcopy(self._battery_true),
            "last_battery_est": copy.deepcopy(self._last_battery_est),
            "last_flex": copy.deepcopy(self._last_flex),
            "da_envelope": copy.deepcopy(self._da_envelope),
            "observer_snap": self.battery_observer.snapshot() if hasattr(self.battery_observer, "snapshot") else None,
            "belief_snap": self.belief_filter.snapshot() if (self.belief_filter is not None and hasattr(self.belief_filter, "snapshot")) else None,
            "day_started": self._day_started,
            "day_idx": self._day_idx,
            "hour_idx": self._hour_idx,
            "global_step": self._global_step,
            "bdl_backlog": self._bdl_backlog.copy(),
            "ev_residual_kwh": self._ev_residual_kwh.copy(),
            "p_ev_prev": self._p_ev_prev.copy(),
            "s_sv_prev": self._s_sv_prev.copy(),
            "prev_v_min": self._prev_v_min,
            "prev_v_max": self._prev_v_max,
            "prev_max_loading": self._prev_max_loading,
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        """从 snapshot() 返回的字典精确恢复环境状态。"""
        self._rng.bit_generator.state = copy.deepcopy(snap["rng_state"])
        self._battery_true = copy.deepcopy(snap["battery_true"])
        self._last_battery_est = copy.deepcopy(snap["last_battery_est"])
        self._last_flex = copy.deepcopy(snap["last_flex"])
        self._da_envelope = copy.deepcopy(snap["da_envelope"])
        if snap["observer_snap"] is not None and hasattr(self.battery_observer, "restore"):
            self.battery_observer.restore(snap["observer_snap"])
        if snap["belief_snap"] is not None and self.belief_filter is not None and hasattr(self.belief_filter, "restore"):
            self.belief_filter.restore(snap["belief_snap"])
        self._day_started = bool(snap["day_started"])
        self._day_idx = int(snap["day_idx"])
        self._hour_idx = int(snap["hour_idx"])
        self._global_step = int(snap["global_step"])
        self._bdl_backlog = snap["bdl_backlog"].copy()
        self._ev_residual_kwh = snap["ev_residual_kwh"].copy()
        self._p_ev_prev = snap["p_ev_prev"].copy()
        self._s_sv_prev = snap["s_sv_prev"].copy()
        self._prev_v_min = float(snap["prev_v_min"])
        self._prev_v_max = float(snap["prev_v_max"])
        self._prev_max_loading = float(snap["prev_max_loading"])

    def clone(self) -> "AnnualCoupledDispatchEnv":
        """返回与当前环境完全隔离、状态位精确一致的深拷贝克隆。"""
        cloned = AnnualCoupledDispatchEnv(
            dataset=self.dataset,
            spec=self.spec,
            feeder=self.feeder,
            feeder_solver=self.feeder_solver,
            battery_observer=copy.deepcopy(self.battery_observer),
            flex_solver=self.flex_solver,
            envelope_fn=self.envelope_fn,
            belief_filter=copy.deepcopy(self.belief_filter),
            shield=self.shield,
            ac_auditor=self.ac_auditor,
            zeas=self.zeas,
            electrical_spec=self.e_spec,
            thermal_spec=self.t_spec,
            aging_spec=self.a_spec,
            calendar_law=self.calendar_law,
            noise_spec=self.sensor_channel.noise_spec,
        )
        cloned.restore(self.snapshot())
        return cloned


class SingleStationDispatchEnv:
    """15 min 单站逐车（per_ev）调度与两阶段市场环境（支持 snapshot/clone）。"""

    def __init__(
        self,
        spec: ProblemSpec,
        feeder: GridFeederSpec,
        feeder_solver: FeederSolverProtocol,
        battery_observer: Observer,
        flex_fn: Callable[[List[EVBatteryUnitSpec], BatteryStateSohEstimate, int, float], Tuple[float, float, float]],
        reserve_projector: Callable[[float, float, float, float, float, Optional[float], Optional[float]], Tuple[float, float, float]],
        units: Optional[List[EVBatteryUnitSpec]] = None,
        market_spec: Optional[TwoStageMarketSpec] = None,
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        thermal_spec: Optional[BatteryThermalSpec] = None,
        aging_spec: Optional[BatteryAgingSpec] = None,
        calendar_law: Optional[CalendarAgingLaw] = None,
        noise_spec: Optional[MeasurementNoiseSpec] = None,
        use_4s_micro_replay: bool = False,
        ev_ramp_kw_per_s: float = 1e6,
        agc_deadband: float = 0.0,
        bess_power_kw: float = 0.0,
        bess_kwh: float = 0.0,
    ) -> None:
        self.spec = spec
        self.feeder = feeder
        self.feeder_solver = feeder_solver
        self.battery_observer = battery_observer
        self.flex_fn = flex_fn
        self.reserve_projector = reserve_projector
        self.units = list(units) if units is not None else make_default_ev_fleet()
        self.market = market_spec or TwoStageMarketSpec()
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.t_spec = thermal_spec or BatteryThermalSpec()
        self.a_spec = aging_spec or BatteryAgingSpec()
        self.calendar_law = calendar_law or CalendarAgingLaw("NMC")
        self.fidelity_cfg = BatteryFidelityConfig()
        self.noise_spec = noise_spec or MeasurementNoiseSpec()
        self.sensor_channel = BatterySensorChannel(self.noise_spec, fidelity="per_ev")
        self.use_4s_micro_replay = bool(use_4s_micro_replay)
        self.ev_ramp_kw_per_s = float(ev_ramp_kw_per_s)
        self.agc_deadband = float(agc_deadband)
        self.bess_power_kw = float(bess_power_kw)
        self.bess_kwh = float(bess_kwh)
        self._bess_energy_kwh = 0.5 * self.bess_kwh
        self._ev_last_4s_kw = 0.0

        self._rng = np.random.default_rng(int(spec.seed))
        self._n_steps = 96
        self._step_idx = 0
        self._states_true: List[BatteryStateTrue] = []
        self._p_prev = np.zeros(len(self.units), dtype=np.float64)
        self._agc_signal = make_synthetic_agc_signal(self._n_steps * 225, seed=int(spec.seed))
        self._tou_buy = 0.45 + 0.45 * np.sin(np.linspace(0.0, np.pi, self._n_steps)) ** 2
        self._tou_sell = 0.80 * self._tou_buy
        self._res_price = 0.12 + 0.10 * np.sin(np.linspace(0.0, np.pi, self._n_steps)) ** 2
        self._pv_curve = 80.0 * np.maximum(0.0, np.sin(np.linspace(-0.25 * np.pi, 1.25 * np.pi, self._n_steps)))
        self._load_curve = 0.45 + 0.15 * np.sin(np.linspace(0.0, 2.0 * np.pi, self._n_steps)) ** 2
        self._temp_curve = np.full(self._n_steps, 25.0, dtype=np.float64)
        self._prev_agc = 0.0

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """重置单站 24 小时（96 步 × 15 min）仿真状态。"""
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._step_idx = 0
        self._prev_agc = 0.0
        self._bess_energy_kwh = 0.5 * self.bess_kwh
        self._ev_last_4s_kw = 0.0
        self._states_true = [create_initial_battery_state_true(u, electrical_spec=self.e_spec) for u in self.units]
        self._p_prev = np.zeros(len(self.units), dtype=np.float64)
        self.battery_observer.reset(self.units)
        self.sensor_channel.reset()
        self._last_obs = self._observe_step()
        return self._last_obs

    def _observe_step(self) -> Dict[str, Any]:
        k = min(self._step_idx, self._n_steps - 1)
        present_idx = [i for i, u in enumerate(self.units) if is_ev_present(u, self._step_idx)]
        load_mult = float(self._load_curve[k])
        pv_kw = float(self._pv_curve[k])
        if present_idx:
            present_units = [self.units[i] for i in present_idx]
            u_trues = np.array([
                float(self.e_spec.ocv(self._states_true[i].soc)) - float(self._states_true[i].r0_eff_ohm) * (-float(self._p_prev[i]) * 1000.0 / self.e_spec.v_nom_v)
                for i in present_idx
            ], dtype=np.float64)
            i_trues = np.array([
                -float(self._p_prev[i]) * 1000.0 / self.e_spec.v_nom_v
                for i in present_idx
            ], dtype=np.float64)
            t_surfs = np.array([float(self._states_true[i].t_surf_c) for i in present_idx], dtype=np.float64)
            t_ambs = np.full(len(present_idx), float(self._temp_curve[k]), dtype=np.float64)
            meas = self.sensor_channel.sample(
                unit_ids=np.array([u.index for u in present_units], dtype=np.int64),
                p_ac_kw=self._p_prev[present_idx],
                u_true_v=u_trues,
                i_true_a=i_trues,
                t_surf_true_c=t_surfs,
                t_amb_c=t_ambs,
                rng=self._rng,
                step_idx=self._step_idx,
                dt_hours=DT_15MIN_HOURS,
                age_days=np.array([float(self._states_true[i].age_days) for i in present_idx], dtype=np.float64),
            )
            est = self.battery_observer.estimate(meas)
            agg_lo, agg_hi, c_deg = self.flex_fn(present_units, est, self._step_idx, DT_15MIN_HOURS)
            # 电网可行功率上下界二分/扫描估算（通过注入的 feeder_solver）
            grid_lo, grid_hi = float(agg_lo), float(agg_hi)
            g_test = self.feeder_solver.solve_multi(p_by_bus={25: agg_hi}, load_mult=load_mult, pv_kw=pv_kw)
            if g_test.v_min < self.spec.constraints.v_min_pu:
                lo_s, hi_s = min(0.0, agg_lo), agg_hi
                for _ in range(12):
                    mid = 0.5 * (lo_s + hi_s)
                    if self.feeder_solver.solve_multi(p_by_bus={25: mid}, load_mult=load_mult, pv_kw=pv_kw).v_min >= self.spec.constraints.v_min_pu:
                        lo_s = mid
                    else:
                        hi_s = mid
                grid_hi = float(lo_s)
            lo_kw = max(float(agg_lo), float(grid_lo))
            hi_kw = max(lo_kw, min(float(agg_hi), float(grid_hi)))

            e_now_kwh = float(sum(u.e_nom_kwh * float(est.soh_est[j]) * float(est.soc_est[j]) for j, u in enumerate(present_units)))
            # 离站需求随剩余停留时间折算至当前滚动窗（临近离站权重更大，远期需求平滑分摊）
            e_target_kwh = float(sum(u.e_nom_kwh * float(est.soh_est[j]) * float(u.target) for j, u in enumerate(present_units)))
            e_target_near_kwh = float(sum(
                u.e_nom_kwh * float(est.soh_est[j]) * float(u.target)
                for j, u in enumerate(present_units) if (u.dep_step - self._step_idx) <= 12
            ))
            cap_kwh = float(sum(u.e_nom_kwh * float(est.soh_est[j]) for j, u in enumerate(present_units)))
            gaps = [max(0.0, u.e_nom_kwh * float(est.soh_est[j]) * (u.target - float(est.soc_est[j]))) for j, u in enumerate(present_units)]
            gap_kwh = float(sum(gaps))
            mean_soc = float(np.mean(est.soc_est))
            mean_gap = float(np.mean(gaps))
            max_gap = float(np.max(gaps))
        else:
            present_units = []
            est = None
            agg_lo = agg_hi = grid_lo = grid_hi = lo_kw = hi_kw = c_deg = 0.0
            e_now_kwh = e_target_kwh = e_target_near_kwh = cap_kwh = gap_kwh = mean_soc = mean_gap = max_gap = 0.0

        ang = 2.0 * math.pi * float(k) / float(self._n_steps)
        buy_k = float(self._tou_buy[k])
        obs_vec = np.array([
            math.sin(ang),
            math.cos(ang),
            float(np.clip((buy_k - 0.35) / 0.70, 0.0, 1.0)),
            float((load_mult - 0.40) / 0.20),
            pv_kw / 80.0,
            (float(self._temp_curve[k]) - 20.0) / 15.0,
            float(len(present_idx)) / max(1.0, float(len(self.units))),
            mean_soc,
            mean_gap / 10.0,
            max_gap / 10.0,
            agg_lo / 100.0,
            agg_hi / 100.0,
            grid_lo / 100.0,
            grid_hi / 100.0,
            float(self._prev_agc),
            float(c_deg) / 0.20,
            lo_kw / 100.0,
            hi_kw / 100.0,
            e_now_kwh / 500.0,
            e_target_kwh / 500.0,
            cap_kwh / 1000.0,
            gap_kwh / 500.0,
        ], dtype=np.float64)

        return {
            "step_idx": self._step_idx,
            "present_count": len(present_idx),
            "lo_kw": float(lo_kw),
            "hi_kw": float(hi_kw),
            "agg_lo_kw": float(agg_lo),
            "agg_hi_kw": float(agg_hi),
            "c_deg": float(c_deg),
            "e_now_kwh": e_now_kwh,
            "e_target_kwh": e_target_kwh,
            "e_target_near_kwh": e_target_near_kwh,
            "cap_kwh": cap_kwh,
            "gap_kwh": gap_kwh,
            "estimate": est,
            "present_units": present_units,
            "obs_vec": obs_vec,
            "buy_curve": self._tou_buy.copy(),
            "sell_curve": self._tou_sell.copy(),
            "reserve_curve": self._res_price.copy(),
            "load_curve": self._load_curve.copy(),
            "pv_curve": self._pv_curve.copy(),
            "v_min_pu": self.spec.constraints.v_min_pu,
            "eta_c": self.e_spec.eta_c,
            "eta_d": self.e_spec.eta_d,
            "soc_min": self.e_spec.soc_min,
            "soc_max": self.e_spec.soc_max,
        }

    def privileged_context(self) -> Dict[str, Any]:
        """仅训练期/Oracle 上界求解器可用：导出真实单车隐状态与未来 AGC 序列。"""
        return {
            "step_idx": self._step_idx,
            "states_true": copy.deepcopy(self._states_true),
            "agc_signal": self._agc_signal.copy(),
            "units": self.units,
        }

    def step(self, action_3d: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """执行一步 (base_kw, up_kw, dn_kw) 投标并完成物理与市场结算。"""
        a_raw = np.asarray(action_3d, dtype=np.float64).reshape(3)
        obs_cur = self._last_obs if hasattr(self, "_last_obs") else self._observe_step()
        lo_kw, hi_kw = obs_cur["lo_kw"], obs_cur["hi_kw"]
        base_kw, up_kw, dn_kw = self.reserve_projector(
            float(a_raw[0]), float(a_raw[1]), float(a_raw[2]), lo_kw, hi_kw, None, None
        )
        inv_norm = float(np.linalg.norm(np.array([base_kw, up_kw, dn_kw]) - a_raw))

        # 从 4s AGC 信号计算实际调节需求（可选启用 4s 微步爬坡限幅/死区/BESS 混储重放）
        s0, s1 = self._step_idx * 225, (self._step_idx + 1) * 225
        agc_raw = self._agc_signal[s0:s1]
        agc_slice = np.where(np.abs(agc_raw) < self.agc_deadband, 0.0, agc_raw) if self.agc_deadband > 0.0 else agc_raw
        agc_mean = float(np.mean(agc_slice))
        self._prev_agc = agc_mean
        p_req, _, _ = activate_agc_reserve(base_kw, up_kw, dn_kw, agc_mean)
        p_exec_total = float(np.clip(p_req, lo_kw, hi_kw))
        micro_reversals = 0
        ev_4s_throughput_kwh = 0.0
        replay_perf_override: Optional[float] = None
        if self.use_4s_micro_replay:
            scores_4s, self._ev_last_4s_kw, self._bess_energy_kwh, ev_seq_raw = step_4s_agc_replay(
                base_kw=base_kw,
                up_kw=up_kw,
                dn_kw=dn_kw,
                agc_slice=agc_slice,
                ev_prev_kw=self._ev_last_4s_kw,
                ramp_kw_per_s=self.ev_ramp_kw_per_s,
                bess_power_kw=self.bess_power_kw,
                bess_kwh=self.bess_kwh,
                bess_e=self._bess_energy_kwh,
                return_ev_seq=True,
            )
            replay_perf_override = float(scores_4s["perf_score"])
            ev_seq_4s = np.clip(ev_seq_raw, lo_kw, hi_kw)
            ev_4s_throughput_kwh = float(np.sum(np.abs(ev_seq_4s)) * (4.0 / 3600.0))
            signs = np.sign(np.where(np.abs(ev_seq_4s) < 0.5, 0.0, ev_seq_4s))
            micro_reversals = int(np.sum(signs[1:] * signs[:-1] < 0))
            p_exec_total = float(np.clip(np.mean(ev_seq_4s), lo_kw, hi_kw))

        # 均分给在场 EV 并推进真实电热老化状态
        present_idx = [i for i, u in enumerate(self.units) if is_ev_present(u, self._step_idx)]
        deg_cost = 0.0
        if present_idx:
            per_ev_p = p_exec_total / float(len(present_idx))
            for i in present_idx:
                res = step_battery_true_per_ev(
                    self.units[i],
                    self._states_true[i],
                    per_ev_p,
                    self.e_spec,
                    self.t_spec,
                    self.a_spec,
                    self.fidelity_cfg,
                    rng=self._rng,
                    dt_hours=DT_15MIN_HOURS,
                    temp_c=float(self._temp_curve[min(self._step_idx, self._n_steps - 1)]),
                    calendar_law=self.calendar_law,
                )
                self._states_true[i] = res.next_state
                self._p_prev[i] = per_ev_p
                deg_cost += float(res.damage_pct) * (self.units[i].e_nom_kwh * 25.0)
        for i in range(len(self.units)):
            if i not in present_idx:
                self._p_prev[i] = 0.0

        # 馈线潮流校核
        grid_res = self.feeder_solver.solve_multi(p_by_bus={25: p_exec_total}, load_mult=1.0, pv_kw=0.0)
        v_viol = max(0.0, self.spec.constraints.v_min_pu - grid_res.v_min)
        viol_cost = float(v_viol * self.spec.ledger.single_station_feeder_viol_cny_pu)

        # 离站电量缺口违约结算
        shortfall_cost = 0.0
        for i in present_idx:
            if self.units[i].dep_step == self._step_idx + 1:
                req_e = float(self.units[i].e_nom_kwh * float(self._states_true[i].soh) * float(self.units[i].target))
                cur_e = float(self.units[i].e_nom_kwh * float(self._states_true[i].soh) * float(self._states_true[i].soc))
                shortfall_cost += max(0.0, req_e - cur_e) * float(self.spec.ledger.single_station_departure_shortfall_cny_kwh)

        # 市场结算（两阶段能量 + AGC 备用申报收益）
        t = self._step_idx
        mkt_cost = settle_two_stage_energy(
            p_da_kw=np.array([base_kw]),
            p_rt_kw=np.array([p_exec_total]),
            price_da_cny_kwh=np.array([float(self._tou_buy[t])]),
            dt_hours=DT_15MIN_HOURS,
            spec=self.market,
        )
        reserve_rev = float(self._res_price[t]) * (up_kw + dn_kw) * DT_15MIN_HOURS
        perf_dict = compute_pjm_performance_score(
            base_kw + agc_slice * max(up_kw, dn_kw),
            np.full_like(agc_slice, p_exec_total),
            reserve_kw=max(up_kw, dn_kw),
        )
        perf_val = float(replay_perf_override) if replay_perf_override is not None else float(perf_dict["perf_score"])
        total_cost = float(mkt_cost - reserve_rev + deg_cost + viol_cost + shortfall_cost)
        reward = -total_cost - float(self.spec.projection.intervention_price_lambda) * (inv_norm ** 2)

        self._step_idx += 1
        terminated = self._step_idx >= self._n_steps
        next_obs = self._observe_step() if not terminated else {"step_idx": self._step_idx, "present_count": 0, "lo_kw": 0.0, "hi_kw": 0.0, "c_deg": 0.0, "estimate": None, "obs_vec": np.zeros(22, dtype=np.float64)}
        self._last_obs = next_obs
        return next_obs, float(reward), terminated, False, {
            "a_exec": np.array([base_kw, up_kw, dn_kw]),
            "intervention_norm": inv_norm,
            "p_exec_total_kw": p_exec_total,
            "deg_cost": deg_cost,
            "viol_cost": viol_cost,
            "v_min": float(grid_res.v_min),
            "perf_score": perf_val,
            "micro_reversals": micro_reversals,
            "ev_4s_throughput_kwh": ev_4s_throughput_kwh,
        }

    def snapshot(self) -> Dict[str, Any]:
        """生成单站环境完整可逆快照。"""
        return {
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "step_idx": self._step_idx,
            "prev_agc": self._prev_agc,
            "states_true": copy.deepcopy(self._states_true),
            "p_prev": self._p_prev.copy(),
            "last_obs": copy.deepcopy(getattr(self, "_last_obs", None)),
            "observer_snap": self.battery_observer.snapshot() if hasattr(self.battery_observer, "snapshot") else None,
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        """从快照恢复单站环境状态。"""
        self._rng.bit_generator.state = copy.deepcopy(snap["rng_state"])
        self._step_idx = int(snap["step_idx"])
        self._prev_agc = float(snap.get("prev_agc", 0.0))
        self._states_true = copy.deepcopy(snap["states_true"])
        self._p_prev = snap["p_prev"].copy()
        if snap.get("last_obs") is not None:
            self._last_obs = copy.deepcopy(snap["last_obs"])
        if snap["observer_snap"] is not None and hasattr(self.battery_observer, "restore"):
            self.battery_observer.restore(snap["observer_snap"])

    def clone(self) -> "SingleStationDispatchEnv":
        """返回独立克隆的单站环境。"""
        c = SingleStationDispatchEnv(
            spec=self.spec,
            feeder=self.feeder,
            feeder_solver=self.feeder_solver,
            battery_observer=copy.deepcopy(self.battery_observer),
            flex_fn=self.flex_fn,
            reserve_projector=self.reserve_projector,
            units=self.units,
            market_spec=self.market,
            electrical_spec=self.e_spec,
            thermal_spec=self.t_spec,
            aging_spec=self.a_spec,
            calendar_law=self.calendar_law,
            noise_spec=self.noise_spec,
        )
        c.restore(self.snapshot())
        return c
