"""Phase 2 集成与不变量测试：P2 柔性、P3 调度环境、潮流、安全护盾与因果隔离门禁。"""

from __future__ import annotations

import unittest

import numpy as np

from v2g_v2.problem.battery import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryThermalSpec,
    EVBatteryUnitSpec,
)
from v2g_v2.problem.dispatch import (
    AnnualCoupledDispatchEnv,
    ConstraintSpec,
    ProblemSpec,
    SingleStationDispatchEnv,
    build_reinforced_ieee33_spec,
    build_scaled_zea_configs,
    load_annual_dataset,
)
from v2g_v2.problem.flexibility import FlexSpec
from v2g_v2.solvers.estimation import (
    AggregateFleetBatteryObserver,
    EKFVoltageObserver,
    ZEAKalmanBeliefFilter,
)
from v2g_v2.solvers.flexibility import (
    AggregateFleetFlexSolver,
    TwoStageZEASafetyShield,
    aggregate_ev_boxes,
    compute_ev_flex_box,
    project_action_joint_reserve,
    synthesize_day_ahead_envelope,
)
from v2g_v2.solvers.network import LinDistFlowSolver, solve_ac_multi


class TestPhase2Dispatch(unittest.TestCase):
    """验证 Phase 2 全部核心物理、因果性、安全护盾与可克隆不变量。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_annual_dataset()
        zeas = build_scaled_zea_configs(10)
        cls.feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas])
        cls.solver = LinDistFlowSolver(cls.feeder)

    def _build_annual_env(
        self,
        *,
        use_shield: bool = True,
        legacy_soc_drain: bool = False,
        continuous_across_days: bool = True,
        audit_ac: bool = False,
        seed: int = 0,
    ) -> AnnualCoupledDispatchEnv:
        spec = ProblemSpec(
            seed=seed,
            constraints=ConstraintSpec(
                use_safety_shield=use_shield,
                legacy_soc_drain=legacy_soc_drain,
                continuous_across_days=continuous_across_days,
                audit_ac_power_flow=audit_ac,
            ),
        )
        zeas = build_scaled_zea_configs(spec.n_zones)
        observer = AggregateFleetBatteryObserver(n_zones=spec.n_zones)
        flex_solver = AggregateFleetFlexSolver(zeas=zeas)
        shield = TwoStageZEASafetyShield(zeas=zeas, feeder=self.feeder) if use_shield else None
        belief = ZEAKalmanBeliefFilter(n_zones=spec.n_zones)
        return AnnualCoupledDispatchEnv(
            dataset=self.dataset,
            spec=spec,
            feeder=self.feeder,
            feeder_solver=self.solver,
            battery_observer=observer,
            flex_solver=flex_solver,
            envelope_fn=synthesize_day_ahead_envelope,
            belief_filter=belief,
            shield=shield,
            ac_auditor=solve_ac_multi if audit_ac else None,
            zeas=zeas,
        )

    def test_defect_1_causal_day_ahead_envelope(self) -> None:
        """日前残差抽样严格早于当前决策日。"""
        soh = np.full(10, 0.97, dtype=np.float64)
        env0 = synthesize_day_ahead_envelope(self.dataset, 0, self.feeder, soh)
        self.assertEqual(env0.sampled_history_days, ())
        for d in range(1, 25):
            env_d = synthesize_day_ahead_envelope(self.dataset, d, self.feeder, soh)
            self.assertTrue(len(env_d.sampled_history_days) > 0)
            self.assertLess(max(env_d.sampled_history_days), d)

        # 因果 7 日滑动光伏预测：第 d 天仅依赖 [max(0, d-7), d)
        d_check = 12
        expected = np.mean(self.dataset.pv_output_kw[5:12], axis=0)
        np.testing.assert_allclose(self.dataset.pv_forecast_kw[d_check], expected, atol=1e-10)

    def test_defect_2_ac_convergence_and_gap(self) -> None:
        """AC 潮流返回 convergence_residual 与 ldf_ac_gap。"""
        inj = {1: 120.0, 16: 650.0, 24: 400.0}
        ac = solve_ac_multi(self.feeder, p_by_bus=inj, load_mult=1.0, pv_kw=150.0, require_converged=True)
        self.assertTrue(ac.converged)
        self.assertLess(ac.convergence_residual, 1e-6)
        self.assertGreaterEqual(ac.ldf_ac_gap, 0.0)
        self.assertLess(ac.ldf_ac_gap, 0.03)

    def test_defect_6_zea_scaling_server_idle_kw(self) -> None:
        """Z in {10, 15, 20} 时 ZEA 1..10 的 server_idle_kw 按 10/Z 缩放，Z=4 抽取 4 区。"""
        z4 = build_scaled_zea_configs(4)
        self.assertEqual(len(z4), 4)
        base10 = build_scaled_zea_configs(10)
        for z_cnt in (10, 15, 20):
            cfg = build_scaled_zea_configs(z_cnt)
            self.assertEqual(len(cfg), z_cnt)
            scale = 10.0 / float(z_cnt)
            for idx in range(z_cnt):
                expected_idle = round(base10[idx % 10].server_idle_kw * scale, 2)
                self.assertAlmostEqual(cfg[idx].server_idle_kw, expected_idle, places=6)

    def test_defect_3_and_4_soc_conservation_and_day_continuity(self) -> None:
        """车队 SOC 能量守恒，跨日保持全状态连续演化。"""
        env = self._build_annual_env(use_shield=True, legacy_soc_drain=False, continuous_across_days=True)
        env.reset_annual(start_day_idx=10, init_soh=0.97, seed=42)

        soc_before = np.asarray(env._battery_true.soc, dtype=np.float64).copy()
        soh_before = np.asarray(env._battery_true.soh, dtype=np.float64).copy()
        ev_cnt = env._equiv_ev_count
        cap_kwh = ev_cnt * env.a_spec.agg_pack_energy_kwh * soh_before * env.a_spec.agg_active_to_total_fleet_mult

        _, _, _, _, info = env.step_rl_action(np.zeros((10, 4), dtype=np.float64))
        soc_after = np.asarray(env._battery_true.soc, dtype=np.float64)
        np.testing.assert_allclose((soc_after - soc_before) * cap_kwh, info["delta_e_kwh"], atol=1e-9)

        # 跑完第 10 天剩余 23 步，验证跨到第 11 天时 SOC/SOH/队列连续
        for _ in range(23):
            _, _, term, _, _ = env.step_rl_action(np.full((10, 4), 0.25, dtype=np.float64))
        self.assertTrue(term)
        soc_end_d10 = np.asarray(env._battery_true.soc, dtype=np.float64).copy()
        soh_end_d10 = np.asarray(env._battery_true.soh, dtype=np.float64).copy()
        bdl_end_d10 = env._bdl_backlog.copy()

        env.reset_day(11)
        np.testing.assert_allclose(env._battery_true.soc, soc_end_d10, atol=1e-12)
        np.testing.assert_allclose(env._battery_true.soh, soh_end_d10, atol=1e-12)
        np.testing.assert_allclose(env._bdl_backlog, bdl_end_d10, atol=1e-12)

    def test_defect_14_and_16_shield_zero_violations_and_non_oracle_observer(self) -> None:
        """启用两级安全护盾在极端动作下零馈线越限，且在线观测器消费可观测量测。"""
        env = self._build_annual_env(use_shield=True, audit_ac=True, seed=7)
        obs = env.reset_annual(start_day_idx=200, init_soh=0.96, seed=7)
        self.assertFalse(obs.battery_est.is_oracle)
        self.assertEqual(obs.battery_est.method, "agg_kf")
        self.assertEqual(obs.clock.day_idx, 200)
        self.assertEqual(obs.clock.slot_idx, 0)

        rng = np.random.default_rng(123)
        for _ in range(24):
            # 故意施加极端过载/过充动作，验证 Stage 1 + Stage 2 硬护盾兜底
            extreme_raw = np.column_stack([
                np.full(10, 4000.0),
                np.full(10, 20000.0),
                rng.uniform(0.0, 500.0, size=10),
                np.full(10, 500.0),
            ])
            obs, rew, term, _, info = env.step_physical_setpoints(extreme_raw)
            self.assertGreaterEqual(info["v_min"], 0.940 - 1e-4)
            self.assertLessEqual(info["max_loading"], 1.00 + 1e-4)
            self.assertFalse(info["feeder_violation"])
            expected_rew = -info["total_cost"] - env.spec.projection.intervention_price_lambda * (info["intervention_norm"] ** 2)
            self.assertAlmostEqual(rew, expected_rew, places=8)
            self.assertIsNotNone(info["ac_result"])
        self.assertTrue(term)

    def test_snapshot_restore_and_clone_exact_replay(self) -> None:
        """AnnualCoupledDispatchEnv 与 SingleStationDispatchEnv 的 snapshot/restore/clone 精确可复现。"""
        env1 = self._build_annual_env(use_shield=True, seed=99)
        env1.reset_annual(start_day_idx=15, init_soh=0.97, seed=99)
        for _ in range(5):
            env1.step_rl_action(np.full((10, 4), 0.1, dtype=np.float64))

        snap = env1.snapshot()
        env2 = env1.clone()

        act = np.full((10, 4), -0.3, dtype=np.float64)
        obs1, rew1, _, _, info1 = env1.step_rl_action(act)
        obs2, rew2, _, _, info2 = env2.step_rl_action(act)
        self.assertAlmostEqual(rew1, rew2, places=10)
        np.testing.assert_allclose(obs1.global_vec, obs2.global_vec, atol=1e-10)
        np.testing.assert_allclose(info1["a_exec"], info2["a_exec"], atol=1e-10)

        env1.restore(snap)
        obs1_r, rew1_r, _, _, _ = env1.step_rl_action(act)
        self.assertAlmostEqual(rew1_r, rew1, places=10)
        np.testing.assert_allclose(obs1_r.global_vec, obs1.global_vec, atol=1e-10)

    def test_single_station_env_and_clone(self) -> None:
        """SingleStationDispatchEnv (per_ev 15 min) 端到端闭环与 clone 精确一致。"""
        spec = ProblemSpec(timebase="15min", fidelity="per_ev", horizon_days=1, n_zones=1, seed=0)
        e_spec = BatteryElectricalSpec()
        a_spec = BatteryAgingSpec()
        f_spec = FlexSpec()

        def _flex_fn(units: list[EVBatteryUnitSpec], est, step_idx: int, dt_hours: float):
            boxes = [
                compute_ev_flex_box(
                    u, float(est.soc_est[i]), float(est.soh_est[i]), 0.0, step_idx,
                    e_spec, a_spec, f_spec, dt_hours=dt_hours,
                )
                for i, u in enumerate(units)
            ]
            agg = aggregate_ev_boxes(boxes)
            c_deg = float(np.mean([b.c_deg for b in agg.boxes])) if agg.boxes else 0.25
            return agg.lo_kw, agg.hi_kw, c_deg

        from v2g_v2.problem.battery import make_default_ev_fleet
        units = make_default_ev_fleet()
        obs_ekf = EKFVoltageObserver(units)
        env = SingleStationDispatchEnv(
            spec=spec,
            feeder=self.feeder,
            feeder_solver=self.solver,
            battery_observer=obs_ekf,
            flex_fn=_flex_fn,
            reserve_projector=project_action_joint_reserve,
            units=units,
        )
        env.reset(seed=0)
        for _ in range(10):
            env.step(np.array([20.0, 5.0, 5.0]))
        clone_env = env.clone()
        o1, r1, _, _, i1 = env.step(np.array([15.0, 4.0, 4.0]))
        o2, r2, _, _, i2 = clone_env.step(np.array([15.0, 4.0, 4.0]))
        self.assertAlmostEqual(r1, r2, places=10)
        np.testing.assert_allclose(i1["a_exec"], i2["a_exec"], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
