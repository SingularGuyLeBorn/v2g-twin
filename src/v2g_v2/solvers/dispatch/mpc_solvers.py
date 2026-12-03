"""P3 滚动时域 MPC 求解器族（Embedded 路线）。

包含：
- 全年 10-ZEA 栈：
  * GridAwareMPCPolicy (G-MPC)：按 x_mig <= idl_need 构造因果边缘算力迁移约束；
  * NetworkCoupledMPCPolicy (Net-MPC)：基于因果前 7 日滑动光伏预测执行馈线耦合线性 MPC；
- 单站 15 min 栈：
  * SingleStationMPCPolicy（8 步聚合能量网格 DP）；
  * SingleStationStochasticPlanner（场景加权 DP + CVaR 尾部风险）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, lil_matrix

from ...core.timebase import DT_15MIN_HOURS
from ...problem.battery.battery_spec import BatteryElectricalSpec
from ...problem.dispatch.edge_workload import ZEAConfig, compute_marginal_service_power_kw_per_unit
from ...problem.dispatch.grid_model import GridFeederSpec
from ...problem.dispatch.information_contracts import Observation
from ...problem.dispatch.problem_spec import ProblemSpec
from ..network.lindistflow_solver import LinDistFlowSolver


def _extract_mpc_step_context(obs: Observation, step_h: int) -> Tuple[float, float, float, float, float, float, float]:
    """从因果 ForecastWindow 安全提取未来第 step_h 步电价与负荷/PV 预测。"""
    fw = obs.forecast_window
    if fw is None or fw.buy_price_cny_kwh.size == 0:
        buy_p = float(obs.per_zone_mat[0, 15]) * 1.5
        sell_p = float(obs.per_zone_mat[0, 16]) * 1.5
        return buy_p, sell_p, 1.0, 0.0, 0.0, 0.0, 0.0
    k = min(step_h, fw.buy_price_cny_kwh.shape[0] - 1)
    return (
        float(fw.buy_price_cny_kwh[k]),
        float(fw.sell_price_cny_kwh[k]),
        float(fw.feeder_load_forecast[k]),
        float(fw.pv_forecast_kw[k]),
        float(np.mean(fw.ev_arrival_forecast_kwh[k])),
        float(np.mean(fw.fdl_forecast_unit[k])),
        float(np.mean(fw.bdl_forecast_unit[k])),
    )


class GridAwareMPCPolicy:
    """G-MPC：分区域配电网感知 H 步线性 MPC（满足 mig <= idl_need 的边界约束）。"""

    name = "G-MPC"
    style = "embedded"

    def __init__(
        self,
        zeas: Sequence[ZEAConfig],
        spec: Optional[ProblemSpec] = None,
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        horizon_slots: int = 3,
    ) -> None:
        self.zeas: List[ZEAConfig] = list(zeas)
        self.spec = spec or ProblemSpec()
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.horizon_slots = max(1, int(horizon_slots))
        self._max_ev_kw = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._max_sv_unit = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._max_vfc_unit = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)
        self._vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in self.zeas], dtype=np.float64)

    def act(self, obs: Observation) -> np.ndarray:
        """基于因果 Observation 逐区求解 H 步线性规划，返回首步物理设定点 (Z, 4)。"""
        n_zones = len(self.zeas)
        fw = obs.forecast_window
        avail_h = int(fw.buy_price_cny_kwh.shape[0]) if fw is not None else 1
        horizon = min(self.horizon_slots, max(1, avail_h))

        da_now = obs.day_ahead_slot
        flex = obs.battery_flex
        led = self.spec.ledger

        ev_out = np.zeros(n_zones, dtype=np.float64)
        sv_out = np.zeros(n_zones, dtype=np.float64)
        mig_out = np.zeros(n_zones, dtype=np.float64)
        vfc_out = np.zeros(n_zones, dtype=np.float64)

        ev_now_est = np.clip(0.55 * obs.belief_state[:, 0] + 0.45 * obs.raw_telemetry_norm[:, 0], 0.0, 2.5) * self._max_ev_kw
        bdl_now_est = np.clip(obs.belief_state[:, 1], 0.0, 2.5) * self._max_sv_unit
        svc_now_est = np.clip(obs.raw_telemetry_norm[:, 1], 0.0, 2.5) * self._max_sv_unit
        feeder_tension_price = max(0.0, (0.952 - obs.grid_obs.prev_v_min_pu) * 18.0)

        for zi in range(n_zones):
            n_vars = 8 * horizon
            cost_vec = np.zeros(n_vars, dtype=np.float64)
            var_bounds: List[Tuple[float, Optional[float]]] = []
            a_ub_rows: List[np.ndarray] = []
            b_ub_vals: List[float] = []

            rho_sv = float(compute_marginal_service_power_kw_per_unit(da_now["s_ref"], self.zeas)[zi])
            kv = float(self._vfc_kw_coef[zi])
            bg_now = float(obs.raw_telemetry_norm[zi, 4] * 120.0)
            idle_kw = float(self.zeas[zi].server_idle_kw)

            for step_h in range(horizon):
                off = 8 * step_h
                if fw is not None and fw.buy_price_cny_kwh.size > 0:
                    k_f = min(step_h, fw.buy_price_cny_kwh.shape[0] - 1)
                    buy_p = float(fw.buy_price_cny_kwh[k_f])
                    sell_p = float(fw.sell_price_cny_kwh[k_f])
                    ev_need_h = float(ev_now_est[zi]) if step_h == 0 else float(fw.ev_arrival_forecast_kwh[k_f, zi])
                    fdl_h = float(fw.fdl_forecast_unit[k_f, zi])
                    idl_h = float(fw.idl_forecast_unit[k_f, zi])
                    bdl_h = float(fw.bdl_forecast_unit[k_f, zi])
                else:
                    buy_p, sell_p = 0.65, 0.50
                    ev_need_h = float(ev_now_est[zi])
                    fdl_h, idl_h, bdl_h = float(svc_now_est[zi] * 0.4), float(svc_now_est[zi] * 0.3), float(bdl_now_est[zi])

                c_deg_z = float(flex.c_deg[zi])
                cost_vec[off + 0] = buy_p + c_deg_z * 0.65 + 0.15 * feeder_tension_price
                cost_vec[off + 1] = -sell_p + c_deg_z * 0.95
                cost_vec[off + 2] = buy_p * rho_sv + 0.008
                cost_vec[off + 3] = led.c_idl_migration_cny
                cost_vec[off + 4] = led.c_vfc_support_cny + buy_p * kv
                cost_vec[off + 5] = led.c_ev_unserved_cny_kwh * 0.85
                cost_vec[off + 6] = led.c_bdl_backlog_cny * (1.2 if step_h == horizon - 1 else 1.0)
                cost_vec[off + 7] = led.c_fdl_miss_cny * 0.75

                ev_lo_z = float(max(da_now["u_ch_lo"][zi], da_now["p_ref_ch"][zi] - da_now["r_down_ch"][zi]))
                ev_hi_z = float(min(da_now["u_ch_hi"][zi], da_now["p_ref_ch"][zi] + da_now["r_up_ch"][zi]))
                if step_h == 0:
                    ev_lo_z = max(ev_lo_z, float(flex.lo_kw[zi]))
                    ev_hi_z = min(ev_hi_z, float(flex.hi_kw[zi]))
                ev_lo_z = min(ev_lo_z, ev_hi_z)
                sv_lo_z = float(max(0.0, da_now["s_ref"][zi] - da_now["r_down_sv"][zi]))
                sv_hi_z = float(max(sv_lo_z, min(da_now["u_sv_hi"][zi], da_now["s_ref"][zi] + da_now["r_up_sv"][zi])))

                # x_mig 上界取 b_mig_bar 与本步 IDL 到达量 idl_h 的较小值
                mig_hi_z = min(float(da_now["b_mig_bar"][zi]), max(0.0, idl_h))
                var_bounds.extend([
                    (0.0, max(0.0, ev_hi_z)),
                    (0.0, max(0.0, -ev_lo_z)),
                    (sv_lo_z, sv_hi_z),
                    (0.0, mig_hi_z),
                    (0.0, float(self._max_vfc_unit[zi])),
                    (0.0, None),
                    (0.0, None),
                    (0.0, None),
                ])

                # 约束 1: EV 能量覆盖
                r1 = np.zeros(n_vars, dtype=np.float64)
                r1[off + 0] = -float(self.e_spec.eta_c)
                r1[off + 1] = 1.0 / float(self.e_spec.eta_d)
                r1[off + 5] = -1.0
                if step_h > 0:
                    r1[8 * (step_h - 1) + 5] = led.ev_residual_carry_ratio
                a_ub_rows.append(r1)
                b_ub_vals.append(-ev_need_h)

                # 约束 2: FDL + 本地 IDL 算力即时覆盖
                fi_need = fdl_h + idl_h
                bdl_need = bdl_now_est[zi] + bdl_h if step_h == 0 else bdl_h
                r2 = np.zeros(n_vars, dtype=np.float64)
                r2[off + 2] = -1.0
                r2[off + 3] = -1.0
                r2[off + 4] = -1.0
                r2[off + 7] = -1.0
                a_ub_rows.append(r2)
                b_ub_vals.append(-fi_need)

                # 约束 3: BDL 队列平衡（x_mig 仅在 <= idl_h 时分流 IDL 负载）
                r3 = np.zeros(n_vars, dtype=np.float64)
                r3[off + 2] = -1.0
                r3[off + 3] = -1.0
                r3[off + 4] = -1.0
                r3[off + 6] = -1.0
                if step_h > 0:
                    r3[8 * (step_h - 1) + 6] = 1.0
                a_ub_rows.append(r3)
                b_ub_vals.append(-(fi_need + bdl_need))

                # 约束 4: 共享接入配变红线
                r4 = np.zeros(n_vars, dtype=np.float64)
                r4[off + 0] = 1.0
                r4[off + 1] = -1.0
                r4[off + 2] = rho_sv
                r4[off + 4] = kv
                a_ub_rows.append(r4)
                b_ub_vals.append(float(da_now["u_tot"][zi]) - bg_now - idle_kw)

            lp = linprog(
                c=cost_vec,
                A_ub=np.asarray(a_ub_rows, dtype=np.float64),
                b_ub=np.asarray(b_ub_vals, dtype=np.float64),
                bounds=var_bounds,
                method="highs",
            )
            if lp.success and lp.x is not None:
                ev_out[zi] = float(lp.x[0] - lp.x[1])
                sv_out[zi] = float(lp.x[2])
                mig_out[zi] = float(lp.x[3])
                vfc_out[zi] = float(lp.x[4])
            else:
                ev_out[zi] = float(da_now["p_ref_ch"][zi])
                sv_out[zi] = float(da_now["s_ref"][zi])
                mig_out[zi] = float(0.25 * da_now["b_mig_bar"][zi])
                vfc_out[zi] = 0.0

        return np.column_stack([ev_out, sv_out, mig_out, vfc_out]).astype(np.float64)


class NetworkCoupledMPCPolicy:
    """Net-MPC：全网 33 节点联立稀疏电压灵敏度 LP（消费因果 7 日滑动预测窗口）。"""

    name = "Net-MPC"
    style = "embedded"

    def __init__(
        self,
        zeas: Sequence[ZEAConfig],
        feeder: GridFeederSpec,
        spec: Optional[ProblemSpec] = None,
        electrical_spec: Optional[BatteryElectricalSpec] = None,
        horizon_slots: int = 3,
        voltage_margin_pu: float = 0.001,
    ) -> None:
        self.zeas: List[ZEAConfig] = list(zeas)
        self.feeder = feeder
        self.solver = LinDistFlowSolver(feeder)
        self.spec = spec or ProblemSpec()
        self.e_spec = electrical_spec or BatteryElectricalSpec()
        self.horizon_slots = max(1, int(horizon_slots))
        self.voltage_margin_pu = float(voltage_margin_pu)
        self._max_ev_kw = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._max_sv_unit = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._max_vfc_unit = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)
        self._vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in self.zeas], dtype=np.float64)
        self._zea_buses = np.array([z.feeder_bus_idx for z in self.zeas], dtype=int)
        # 缓存全网非平衡母线 d(V_n^2)/dP_z 灵敏度矩阵 (32, Z)
        sens_cols = [self.solver.compute_voltage_sensitivity_v2_per_kw(b, self._zea_buses) for b in range(1, self.feeder.n_bus)]
        self._sens_full = np.maximum(np.vstack(sens_cols), 0.0)

    def act(self, obs: Observation) -> np.ndarray:
        """联立求解全部 Z 区 × H 步稀疏线性规划，返回首步全网设定点 (Z, 4)。"""
        n_zones = len(self.zeas)
        fw = obs.forecast_window
        avail_h = int(fw.buy_price_cny_kwh.shape[0]) if fw is not None else 1
        horizon = min(self.horizon_slots, max(1, avail_h))

        da_now = obs.day_ahead_slot
        flex = obs.battery_flex
        led = self.spec.ledger

        critical_rows = np.unique(
            np.concatenate([
                np.argsort(self._sens_full.sum(axis=1))[-8:],
                np.array([max(0, b - 1) for b in self._zea_buses], dtype=int),
            ])
        )
        sens_crit = self._sens_full[critical_rows]
        n_crit = len(critical_rows)

        n_zone_vars = 8 * n_zones * horizon
        n_total_vars = n_zone_vars + horizon
        cost_vec = np.zeros(n_total_vars, dtype=np.float64)
        bounds: List[Tuple[float, Optional[float]]] = [(0.0, None)] * n_total_vars

        def _v(h: int, z: int, k: int) -> int:
            return (h * n_zones + z) * 8 + k

        ev_now_est = np.clip(0.55 * obs.belief_state[:, 0] + 0.45 * obs.raw_telemetry_norm[:, 0], 0.0, 2.5) * self._max_ev_kw
        bdl_now_est = np.clip(obs.belief_state[:, 1], 0.0, 2.5) * self._max_sv_unit
        svc_now_est = np.clip(obs.raw_telemetry_norm[:, 1], 0.0, 2.5) * self._max_sv_unit

        n_rows = horizon * (4 * n_zones + n_crit)
        a_ub = lil_matrix((n_rows, n_total_vars), dtype=np.float64)
        b_ub = np.zeros(n_rows, dtype=np.float64)
        row_ptr = 0

        v_min_sq = (self.spec.constraints.v_min_pu + self.voltage_margin_pu) ** 2
        rho_sv_vec = compute_marginal_service_power_kw_per_unit(da_now["s_ref"], self.zeas)
        idle_kw_vec = np.array([z.server_idle_kw for z in self.zeas], dtype=np.float64)

        for step_h in range(horizon):
            if fw is not None and fw.buy_price_cny_kwh.size > 0:
                k_f = min(step_h, fw.buy_price_cny_kwh.shape[0] - 1)
                buy_p = float(fw.buy_price_cny_kwh[k_f])
                sell_p = float(fw.sell_price_cny_kwh[k_f])
                pred_lm = float(fw.feeder_load_forecast[k_f])
                # 消费因果前 7 日滑动光伏预测 pv_forecast_kw
                pred_pv = float(fw.pv_forecast_kw[k_f])
            else:
                buy_p, sell_p, pred_lm, pred_pv = 0.65, 0.50, 1.0, 0.0

            base_grid = self.solver.solve_multi(p_by_bus={}, load_mult=pred_lm, pv_kw=pred_pv)
            v_base_sq_crit = (base_grid.v_pu[1:][critical_rows]) ** 2

            slack_idx = n_zone_vars + step_h
            cost_vec[slack_idx] = led.c_feeder_viol_cny * 45.0
            bounds[slack_idx] = (0.0, None)

            for zi in range(n_zones):
                rho_sv = float(rho_sv_vec[zi])
                kv = float(self._vfc_kw_coef[zi])
                c_deg_z = float(flex.c_deg[zi])

                cost_vec[_v(step_h, zi, 0)] = buy_p + c_deg_z * 0.65
                cost_vec[_v(step_h, zi, 1)] = -sell_p + c_deg_z * 0.95
                cost_vec[_v(step_h, zi, 2)] = buy_p * rho_sv + 0.008
                cost_vec[_v(step_h, zi, 3)] = led.c_idl_migration_cny
                cost_vec[_v(step_h, zi, 4)] = led.c_vfc_support_cny + buy_p * kv
                cost_vec[_v(step_h, zi, 5)] = led.c_ev_unserved_cny_kwh * 0.85
                cost_vec[_v(step_h, zi, 6)] = led.c_bdl_backlog_cny * (1.2 if step_h == horizon - 1 else 1.0)
                cost_vec[_v(step_h, zi, 7)] = led.c_fdl_miss_cny * 0.75

                ev_lo_z = float(max(da_now["u_ch_lo"][zi], da_now["p_ref_ch"][zi] - da_now["r_down_ch"][zi]))
                ev_hi_z = float(min(da_now["u_ch_hi"][zi], da_now["p_ref_ch"][zi] + da_now["r_up_ch"][zi]))
                if step_h == 0:
                    ev_lo_z = max(ev_lo_z, float(flex.lo_kw[zi]))
                    ev_hi_z = min(ev_hi_z, float(flex.hi_kw[zi]))
                ev_lo_z = min(ev_lo_z, ev_hi_z)
                sv_lo_z = float(max(0.0, da_now["s_ref"][zi] - da_now["r_down_sv"][zi]))
                sv_hi_z = float(max(sv_lo_z, min(da_now["u_sv_hi"][zi], da_now["s_ref"][zi] + da_now["r_up_sv"][zi])))

                if fw is not None and fw.buy_price_cny_kwh.size > 0:
                    k_f = min(step_h, fw.buy_price_cny_kwh.shape[0] - 1)
                    ev_need = float(ev_now_est[zi]) if step_h == 0 else float(fw.ev_arrival_forecast_kwh[k_f, zi])
                    fdl_h = float(fw.fdl_forecast_unit[k_f, zi])
                    idl_h = float(fw.idl_forecast_unit[k_f, zi])
                    bdl_h = float(fw.bdl_forecast_unit[k_f, zi])
                else:
                    ev_need = float(ev_now_est[zi])
                    fdl_h, idl_h, bdl_h = float(svc_now_est[zi] * 0.4), float(svc_now_est[zi] * 0.3), float(bdl_now_est[zi])

                mig_hi_z = min(float(da_now["b_mig_bar"][zi]), max(0.0, idl_h))
                bounds[_v(step_h, zi, 0)] = (0.0, max(0.0, ev_hi_z))
                bounds[_v(step_h, zi, 1)] = (0.0, max(0.0, -ev_lo_z))
                bounds[_v(step_h, zi, 2)] = (sv_lo_z, sv_hi_z)
                bounds[_v(step_h, zi, 3)] = (0.0, mig_hi_z)
                bounds[_v(step_h, zi, 4)] = (0.0, float(self._max_vfc_unit[zi]))
                bounds[_v(step_h, zi, 5)] = (0.0, None)
                bounds[_v(step_h, zi, 6)] = (0.0, None)
                bounds[_v(step_h, zi, 7)] = (0.0, None)

                a_ub[row_ptr, _v(step_h, zi, 0)] = -float(self.e_spec.eta_c)
                a_ub[row_ptr, _v(step_h, zi, 1)] = 1.0 / float(self.e_spec.eta_d)
                a_ub[row_ptr, _v(step_h, zi, 5)] = -1.0
                if step_h > 0:
                    a_ub[row_ptr, _v(step_h - 1, zi, 5)] = led.ev_residual_carry_ratio
                b_ub[row_ptr] = -ev_need
                row_ptr += 1

                fi_need = fdl_h + idl_h
                bdl_need = (bdl_now_est[zi] + bdl_h) if step_h == 0 else bdl_h
                a_ub[row_ptr, _v(step_h, zi, 2)] = -1.0
                a_ub[row_ptr, _v(step_h, zi, 3)] = -1.0
                a_ub[row_ptr, _v(step_h, zi, 4)] = -1.0
                a_ub[row_ptr, _v(step_h, zi, 7)] = -1.0
                b_ub[row_ptr] = -fi_need
                row_ptr += 1

                a_ub[row_ptr, _v(step_h, zi, 2)] = -1.0
                a_ub[row_ptr, _v(step_h, zi, 3)] = -1.0
                a_ub[row_ptr, _v(step_h, zi, 4)] = -1.0
                a_ub[row_ptr, _v(step_h, zi, 6)] = -1.0
                if step_h > 0:
                    a_ub[row_ptr, _v(step_h - 1, zi, 6)] = 1.0
                b_ub[row_ptr] = -(fi_need + bdl_need)
                row_ptr += 1

                bg_kw = float(obs.raw_telemetry_norm[zi, 4] * 120.0)
                a_ub[row_ptr, _v(step_h, zi, 0)] = 1.0
                a_ub[row_ptr, _v(step_h, zi, 1)] = -1.0
                a_ub[row_ptr, _v(step_h, zi, 2)] = rho_sv
                a_ub[row_ptr, _v(step_h, zi, 4)] = kv
                b_ub[row_ptr] = float(da_now["u_tot"][zi]) - bg_kw - float(idle_kw_vec[zi])
                row_ptr += 1

            for ci in range(n_crit):
                sens_row = sens_crit[ci]
                idle_v2_drop = float(np.dot(sens_row, idle_kw_vec))
                for zi in range(n_zones):
                    s_nz = float(sens_row[zi])
                    if s_nz <= 1e-12:
                        continue
                    a_ub[row_ptr, _v(step_h, zi, 0)] = s_nz
                    a_ub[row_ptr, _v(step_h, zi, 1)] = -s_nz
                    a_ub[row_ptr, _v(step_h, zi, 2)] = s_nz * float(rho_sv_vec[zi])
                    a_ub[row_ptr, _v(step_h, zi, 4)] = s_nz * float(self._vfc_kw_coef[zi])
                a_ub[row_ptr, slack_idx] = -1.0
                b_ub[row_ptr] = float(v_base_sq_crit[ci] - v_min_sq - idle_v2_drop)
                row_ptr += 1

        lp = linprog(
            c=cost_vec,
            A_ub=csc_matrix(a_ub),
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options={"time_limit": 0.45},
        )
        if lp.success and lp.x is not None:
            sol = lp.x[:n_zone_vars].reshape(horizon, n_zones, 8)[0]
            return np.column_stack([sol[:, 0] - sol[:, 1], sol[:, 2], sol[:, 3], sol[:, 4]]).astype(np.float64)

        return np.column_stack([
            da_now["p_ref_ch"].copy(),
            da_now["s_ref"].copy(),
            0.20 * da_now["b_mig_bar"],
            np.zeros(n_zones, dtype=np.float64),
        ])


class SingleStationMPCPolicy:
    """单站 15 min 8 步滚动时域确定性能量网格 DP。"""

    name = "mpc"
    style = "embedded"

    def __init__(self, horizon: int = 8, n_energy: int = 31, n_power: int = 21) -> None:
        self.horizon = int(horizon)
        self.n_energy = int(n_energy)
        self.n_power = int(n_power)
        self.terminal_penalty = 100.0

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        """在单站聚合能量网格上做后向值迭代 DP 并返回 [base_kw, up_kw, dn_kw]。"""
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo, hi = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi <= lo + 1e-9:
            return np.array([lo, 0.0, 0.0], dtype=np.float64)

        k = int(obs["step_idx"])
        e_now = float(obs["e_now_kwh"])
        cap = max(1e-6, float(obs["cap_kwh"]))
        e_target = float(obs["e_target_kwh"]) + 0.01 * cap
        c_deg = float(obs["c_deg"])
        if float(obs["gap_kwh"]) > 0.1:
            lo = max(lo, 0.0)
            if hi <= lo:
                return np.array([lo, 0.0, 0.0], dtype=np.float64)

        e_min = cap * float(obs["soc_min"])
        e_max = cap * float(obs["soc_max"])
        e_lo = max(e_min, e_now + lo * DT_15MIN_HOURS * self.horizon)
        e_hi = min(e_max, e_now + hi * DT_15MIN_HOURS * self.horizon)
        if e_hi <= e_lo:
            return np.array([lo, 0.0, 0.0], dtype=np.float64)

        grid = np.linspace(e_lo, e_hi, self.n_energy)
        power = np.linspace(lo, hi, self.n_power)
        buy_curve = obs["buy_curve"]
        sell_curve = obs["sell_curve"]
        idx_end = min(k + self.horizon, len(buy_curve))
        buy = np.full(self.horizon, float(buy_curve[-1]))
        sell = np.full(self.horizon, float(sell_curve[-1]))
        n_cp = idx_end - k
        if n_cp > 0:
            buy[:n_cp] = buy_curve[k:idx_end]
            sell[:n_cp] = sell_curve[k:idx_end]

        value = self.terminal_penalty * np.maximum(0.0, e_target - grid)
        choices = np.zeros((self.horizon, self.n_energy), dtype=int)
        for j in range(self.horizon - 1, -1, -1):
            stage = np.where(power >= 0.0, buy[j] * power, -sell[j] * (-power)) * DT_15MIN_HOURS + c_deg * np.abs(power) * DT_15MIN_HOURS
            nxt = grid[:, None] + power[None, :] * DT_15MIN_HOURS
            cont = np.interp(nxt.ravel(), grid, value).reshape(nxt.shape)
            outside = (nxt < e_min - 1e-9) | (nxt > e_max + 1e-9)
            tot = stage[None, :] + cont + 1e9 * outside
            choices[j] = np.argmin(tot, axis=1)
            value = np.min(tot, axis=1)

        first = float(power[choices[0, int(np.argmin(np.abs(grid - e_now)))]])
        base = min(max(first, lo), hi)
        return np.array([base, 0.5 * max(0.0, base - lo), 0.5 * max(0.0, hi - base)], dtype=np.float64)


@dataclass
class Scenario:
    """不确定场景：电价、AGC 与概率权重。"""

    price_buy: np.ndarray
    price_sell: np.ndarray
    agc: np.ndarray
    weight: float


def make_scenarios(buy_curve: np.ndarray, sell_curve: np.ndarray, n: int = 5, seed: int = 0) -> List[Scenario]:
    """生成带块状电价扰动与零均值 AGC 噪声的场景集合。"""
    rng = np.random.default_rng(int(seed))
    m = len(buy_curve)
    scenarios = [Scenario(buy_curve.copy(), sell_curve.copy(), np.zeros(m), 0.2)]
    for _ in range(n):
        blk = np.repeat(rng.lognormal(0.0, 0.12, size=max(1, m // 4)), 4)[:m]
        scenarios.append(
            Scenario(buy_curve * blk, sell_curve * blk, np.clip(rng.normal(0.0, 0.25, size=m), -1.0, 1.0), 0.8 / n)
        )
    tot = sum(s.weight for s in scenarios)
    for s in scenarios:
        s.weight /= tot
    return scenarios


class SingleStationStochasticPlanner:
    """单站 15 min 两阶段随机场景 DP（支持风险中性与 CVaR 尾部加权）。"""

    name = "stochastic"
    style = "embedded"

    def __init__(
        self,
        scenarios: Optional[List[Scenario]] = None,
        horizon: int = 6,
        n_energy: int = 21,
        n_power: int = 15,
        risk_weight: float = 0.25,
        cvar_fraction: float = 0.4,
    ) -> None:
        self.scenarios = scenarios
        self.horizon = int(horizon)
        self.n_energy = int(n_energy)
        self.n_power = int(n_power)
        self.risk_weight = float(np.clip(risk_weight, 0.0, 1.0))
        self.cvar_fraction = float(np.clip(cvar_fraction, 0.05, 1.0))
        self.terminal_penalty = 100.0

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        """在场景期望与 CVaR 尾部风险加权目标下求解 6 步 DP。"""
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo, hi = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi <= lo + 1e-9:
            return np.array([lo, 0.0, 0.0], dtype=np.float64)
        if self.scenarios is None:
            self.scenarios = make_scenarios(obs["buy_curve"], obs["sell_curve"])

        k = int(obs["step_idx"])
        e_now = float(obs["e_now_kwh"])
        cap = max(1e-6, float(obs["cap_kwh"]))
        e_target = float(obs["e_target_kwh"]) + 0.01 * cap
        c_deg = float(obs["c_deg"])
        if float(obs["gap_kwh"]) > 0.1:
            lo = max(lo, 0.0)
            if hi <= lo:
                return np.array([lo, 0.0, 0.0], dtype=np.float64)

        e_min = cap * float(obs["soc_min"])
        e_max = cap * float(obs["soc_max"])
        e_lo = max(e_min, e_now + lo * DT_15MIN_HOURS * self.horizon)
        e_hi = min(e_max, e_now + hi * DT_15MIN_HOURS * self.horizon)
        if e_hi <= e_lo:
            return np.array([lo, 0.0, 0.0], dtype=np.float64)

        grid = np.linspace(e_lo, e_hi, self.n_energy)
        power = np.linspace(lo, hi, self.n_power)
        res_curve = obs["reserve_curve"]
        value = self.terminal_penalty * np.maximum(0.0, e_target - grid)
        choices = np.zeros((self.horizon, self.n_energy), dtype=int)
        weights = np.array([s.weight for s in self.scenarios], dtype=np.float64)

        for j in range(self.horizon - 1, -1, -1):
            step = min(k + j, len(res_curve) - 1)
            up = 0.5 * (power - lo)
            dn = 0.5 * (hi - power)
            sc_costs = []
            for s in self.scenarios:
                agc = float(s.agc[step])
                actual = power - agc * up if agc >= 0.0 else power + (-agc) * dn
                e_c = np.where(actual >= 0.0, s.price_buy[step] * actual, -s.price_sell[step] * (-actual)) * DT_15MIN_HOURS
                r_rev = -float(res_curve[step]) * (up + dn) * DT_15MIN_HOURS
                sc_costs.append(e_c + r_rev + c_deg * np.abs(actual) * DT_15MIN_HOURS)
            cmat = np.vstack(sc_costs)
            mean_c = weights @ cmat
            tail_k = max(1, int(self.cvar_fraction * cmat.shape[0]))
            tail_c = np.take_along_axis(cmat, np.argsort(cmat, axis=0)[-tail_k:], axis=0).mean(axis=0)
            stage = (1.0 - self.risk_weight) * mean_c + self.risk_weight * tail_c

            nxt = grid[:, None] + power[None, :] * DT_15MIN_HOURS
            cont = np.interp(nxt.ravel(), grid, value).reshape(nxt.shape)
            outside = (nxt < e_min - 1e-9) | (nxt > e_max + 1e-9)
            tot = stage[None, :] + cont + 1e9 * outside
            choices[j] = np.argmin(tot, axis=1)
            value = np.min(tot, axis=1)

        first = float(power[choices[0, int(np.argmin(np.abs(grid - e_now)))]])
        base = min(max(first, lo), hi)
        return np.array([base, 0.5 * max(0.0, base - lo), 0.5 * max(0.0, hi - base)], dtype=np.float64)
