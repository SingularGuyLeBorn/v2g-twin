"""车–算耦合边缘负载物理、卡尔曼信念滤波与两级硬安全层单元测试。"""

import unittest
import numpy as np

from v2g.edge_service import (
    KFRollingLinearController,
    ZEAKalmanBeliefFilter,
    build_default_10zea_configs,
    build_scaled_zea_configs,
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
    project_zea_setpoints_to_envelope,
    solve_feeder_relief_allocation_lp,
    step_edge_service_queues,
)


class TestEdgeService(unittest.TestCase):
    """验证 ZEA 参数映射、算力凸电耗导数、队列优先级守恒及安全层投影。"""

    def test_10zea_mapping_and_multi_scale_generation(self):
        zeas = build_default_10zea_configs()
        self.assertEqual(len(zeas), 10)
        self.assertEqual([z.feeder_bus_idx for z in zeas], [1, 2, 5, 8, 14, 16, 22, 24, 30, 32])
        self.assertAlmostEqual(zeas[5].max_ev_charge_kw, 2030.0)
        for z_cnt in (4, 6, 8, 10, 15, 20):
            scaled = build_scaled_zea_configs(z_cnt)
            self.assertEqual(len(scaled), z_cnt)

    def test_service_power_convex_and_derivative_matches(self):
        zeas = build_default_10zea_configs()
        mid_rate = np.array([0.5 * z.max_local_service_unit for z in zeas])
        eps = 1e-3
        p_plus = compute_service_power_kw(mid_rate + eps, zeas)
        p_minus = compute_service_power_kw(mid_rate - eps, zeas)
        numerical_grad = (p_plus - p_minus) / (2.0 * eps)
        analytical_grad = compute_marginal_service_power_kw_per_unit(mid_rate, zeas)
        np.testing.assert_allclose(numerical_grad, analytical_grad, rtol=1e-4)

    def test_workload_priority_and_backlog_conservation(self):
        fdl_arr = np.array([100.0, 200.0])
        bdl_arr = np.array([80.0, 100.0])
        idl_arr = np.array([60.0, 90.0])
        bdl_prev = np.array([20.0, 50.0])
        out = step_edge_service_queues(
            fdl_arr,
            bdl_arr,
            idl_arr,
            bdl_prev,
            local_service_setpoint=np.array([150.0, 180.0]),
            idl_migration_setpoint=np.array([20.0, 30.0]),
            vfc_support_setpoint=np.array([10.0, 0.0]),
        )
        # 区域 0：总能力 160 -> FDL 100 全部满足，IDL 需本地 40 全部满足，剩余 20 消化 BDL -> 新积压 80
        self.assertAlmostEqual(out["missed_fdl"][0], 0.0)
        self.assertAlmostEqual(out["missed_idl"][0], 0.0)
        self.assertAlmostEqual(out["next_bdl_backlog"][0], 80.0)
        # 区域 1：总能力 180 < FDL 200 -> 丢弃 20 FDL、60 IDL，BDL 积压全量留存 150
        self.assertAlmostEqual(out["missed_fdl"][1], 20.0)
        self.assertAlmostEqual(out["missed_idl"][1], 60.0)
        self.assertAlmostEqual(out["next_bdl_backlog"][1], 150.0)

    def test_safety_projection_and_relief_lp(self):
        zeas = build_default_10zea_configs()
        n_zones = len(zeas)
        p_ref = np.array([0.5 * z.max_ev_charge_kw for z in zeas])
        s_ref = np.array([0.5 * z.max_local_service_unit for z in zeas])
        da_slot = {
            "p_ref_ch": p_ref,
            "s_ref": s_ref,
            "u_ch_lo": np.zeros(n_zones),
            "u_ch_hi": np.array([z.max_ev_charge_kw for z in zeas]),
            "u_sv_hi": np.array([z.max_local_service_unit for z in zeas]),
            "u_tot": np.array([z.shared_access_limit_kw for z in zeas]),
            "r_down_ch": 0.2 * p_ref,
            "r_up_ch": 0.2 * p_ref,
            "r_down_sv": 0.2 * s_ref,
            "r_up_sv": 0.2 * s_ref,
            "b_mig_bar": np.array([0.5 * z.max_idl_migration_unit for z in zeas]),
        }
        bg_load_kw = np.full(n_zones, 50.0)
        ev_kw, sv_unit, mig_unit, vfc_unit = project_zea_setpoints_to_envelope(
            p_ref * 5.0, s_ref * 5.0, np.full(n_zones, 1e6), np.full(n_zones, 1e6), da_slot, bg_load_kw, zeas
        )
        vfc_coef = np.array([z.vfc_power_coef_kw_per_unit for z in zeas])
        total_kw = ev_kw + compute_service_power_kw(sv_unit, zeas) + vfc_coef * vfc_unit + bg_load_kw
        self.assertTrue(np.all(total_kw <= da_slot["u_tot"] + 1e-4))
        self.assertTrue(np.all(mig_unit <= da_slot["b_mig_bar"] + 1e-6))

        rho_sv = compute_marginal_service_power_kw_per_unit(sv_unit, zeas)
        xi_ev, xi_sv = solve_feeder_relief_allocation_lp(
            200.0, np.full(n_zones, 40.0), np.full(n_zones, 200.0), rho_sv, np.ones(n_zones), np.full(n_zones, 0.5)
        )
        delivered_kw = float(np.sum(xi_ev) + np.sum(rho_sv * xi_sv))
        self.assertGreaterEqual(delivered_kw, 199.0)

    def test_kalman_belief_filter_and_kf_controller(self):
        zeas = build_default_10zea_configs()
        belief_filter = ZEAKalmanBeliefFilter(zeas)
        telemetry = np.full((len(zeas), 5), 0.5)
        belief = belief_filter.update_belief(telemetry)
        self.assertEqual(belief.shape, (len(zeas), 4))
        self.assertTrue(np.all(np.isfinite(belief)))

        kf_ctrl = KFRollingLinearController(zeas)
        belief2 = kf_ctrl.update_belief(telemetry)
        self.assertEqual(belief2.shape, (len(zeas), 4))


if __name__ == "__main__":
    unittest.main()
