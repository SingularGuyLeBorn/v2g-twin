import unittest

import numpy as np

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.core.model import AgingParams, BatteryParams, EVSpec, EVState
from v2g.algorithms.policy import RuleBasedPolicy
from v2g.algorithms.solvers import CausalAGCReserveMaxMILPPolicy, RollingMILPPolicy
from v2g.battery.twin import (
    dual_ekf_step,
    effective_resistances,
    initial_states,
    predict_dynamic,
    step_true,
    voltage_power_limit,
)


class TestB5DynamicBatteryTwin(unittest.TestCase):
    def setUp(self):
        self.params = BatteryParams()
        self.aging = AgingParams()
        self.ev = EVSpec(
            index=0, bus=18, arr_step=32, dep_step=64,
            e_nom_kwh=50.0, h0=0.88, z0=0.45, target=0.75,
            p_max_kw=7.0, ramp_kw_per_step=4.0,
        )

    def test_2rc_hysteresis_and_aged_resistance_coupling(self):
        """验证：2rc hysteresis and aged resistance coupling。"""
        r0_fresh, rp1_fresh, rp2_fresh = effective_resistances(1.0, 25.0, self.params)
        r0_aged, rp1_aged, rp2_aged = effective_resistances(0.85, 10.0, self.params)
        self.assertGreater(r0_aged, r0_fresh)
        self.assertGreater(rp1_aged, rp1_fresh)
        self.assertGreater(rp2_aged, rp2_fresh)

        # 充电使迟滞状态向正方向演化，放电使之向负方向演化，且 2RC 保留多步极化弛豫
        st = EVState(z=0.55, v_rc=0.0, h=0.88, v_rc2=0.0, s_hys=0.0)
        rng = np.random.RandomState(7)
        for _ in range(4):
            st, _, _, _, _, _ = step_true(
                self.ev, st, 7.0, self.params, self.aging, rng,
                sigma_v=0.0, thermal=True, two_node_thermal=True, dynamic_ecm=True,
            )
        self.assertGreater(st.s_hys, 0.5)
        self.assertLess(st.v_rc2, -0.1)
        self.assertGreater(st.t_core_c, st.temp_c)

        # 停止功率静置：v_rc2 与 core-surf 温差不会一步瞬间清零，而是呈动力学弛豫衰减
        v_rc2_before = abs(st.v_rc2)
        st_rest, _, _, _, _, _ = step_true(
            self.ev, st, 0.0, self.params, self.aging, rng,
            sigma_v=0.0, thermal=True, two_node_thermal=True, dynamic_ecm=True,
        )
        self.assertGreater(abs(st_rest.v_rc2), 0.1 * v_rc2_before)
        self.assertLess(abs(st_rest.v_rc2), v_rc2_before)

    def test_latent_plating_delay_continues_fading_during_rest(self):
        """验证：latent plating delay continues fading during rest。"""
        rng = np.random.RandomState(11)
        st = EVState(z=0.72, v_rc=0.0, h=0.92, temp_c=10.0, t_core_c=10.0, sei_rel=1.15)
        for _ in range(4):
            st, _, _, _, _, _ = step_true(
                self.ev, st, 7.0, self.params, self.aging, rng,
                sigma_v=0.0, temp_c=10.0, nonlinear_aging=True,
                dynamic_ecm=True, latent_aging=True,
            )
        self.assertGreater(st.latent_dmg_pct, 0.0)
        h_before_rest = st.h
        latent_before_rest = st.latent_dmg_pct

        # 停止充放（零功率静置），潜伏析锂池继续弛豫剥离为永久容量衰减，不可逆 SOH 仍继续下降
        st_rest, _, _, delta_e, dmg_rest, _ = step_true(
            self.ev, st, 0.0, self.params, self.aging, rng,
            sigma_v=0.0, temp_c=10.0, nonlinear_aging=True,
            dynamic_ecm=True, latent_aging=True,
        )
        self.assertAlmostEqual(delta_e, 0.0, places=9)
        self.assertGreater(dmg_rest, 0.0)
        self.assertLess(st_rest.h, h_before_rest)
        self.assertLess(st_rest.latent_dmg_pct, latent_before_rest)
        self.assertGreater(st_rest.sei_rel, st.sei_rel)

    def test_dual_ekf_tracks_elevated_internal_resistance(self):
        """验证：dual ekf tracks elevated internal resistance。"""
        rng = np.random.RandomState(23)
        st, twin = initial_states(self.ev, rng, temp_c=20.0, params=self.params)
        # 人为制造 2 倍以上真实内阻失配，验证 Dual-EKF 能否通过电流激励在线追上真实 R0
        st.h = 0.80
        st.t_core_c = 12.0
        twin.r0_hat = 0.045
        for step_k in range(18):
            p_cmd = 7.0 if step_k % 3 != 2 else -5.0
            st, u_meas, _, _, _, _ = step_true(
                self.ev, st, p_cmd, self.params, self.aging, rng,
                sigma_v=0.15, temp_c=12.0, thermal=True, two_node_thermal=True,
                dynamic_ecm=True, latent_aging=True,
            )
            twin = dual_ekf_step(
                self.ev, twin, p_cmd, st.h, u_meas, self.params,
                r_var=0.10, t_core_est=st.t_core_c,
            )
        self.assertGreater(twin.r0_hat, 0.075)
        self.assertLess(abs(twin.r0_hat - st.r0_eff), 0.030)
        self.assertLess(abs(twin.z_hat - st.z), 0.025)

    def test_voltage_power_limit_derates_aged_cold_cell(self):
        """验证：voltage power limit derates aged cold cell。"""
        p_chg_fresh, p_dis_fresh = voltage_power_limit(0.88, 0.05, 0.0, 0.0, 7.0, self.params)
        p_chg_aged, p_dis_aged = voltage_power_limit(0.88, 0.22, -4.0, 2.5, 7.0, self.params)
        self.assertLessEqual(p_chg_aged, p_chg_fresh)
        self.assertGreater(p_dis_fresh, 0.0)
        self.assertGreaterEqual(p_chg_aged, 0.0)
        self.assertGreaterEqual(p_dis_aged, 0.0)

    def test_full_b5_env_with_delays_and_shielded_causal_controller(self):
        """验证：full b5 env with delays and shielded causal controller。"""
        env = V2GEnv(
            seed=0,
            n_ev=10,
            dynamic_battery_twin=True,
            obs_delay_steps=1,
            act_delay_steps=1,
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.10,
            conformal_margin=0.015,
            volt_var=True,
        )
        pol = CausalAGCReserveMaxMILPPolicy(env.day, horizon=6)
        run_episode(env, pol)
        self.assertEqual(env.ledger["violation_penalty"], 0.0)
        self.assertLess(env.ledger["shortfall_kwh"], 0.05)

        r0_true = [h["mean_r0_true"] for h in env.history if np.isfinite(h["mean_r0_true"])]
        r0_hat = [h["mean_r0_hat"] for h in env.history if np.isfinite(h["mean_r0_hat"])]
        lat = [h["mean_latent_dmg_pct"] for h in env.history if np.isfinite(h["mean_latent_dmg_pct"])]
        imbal = [abs(h["delay_imbalance_kw"]) for h in env.history]
        self.assertTrue(len(r0_true) > 10 and len(r0_hat) > 10)
        self.assertGreater(max(lat), 0.0)
        self.assertGreater(max(imbal), 0.0)

        # 验证默认关闭时依然保持零延迟偏差与均质动力学系数
        env_base = V2GEnv(seed=0, n_ev=5)
        run_episode(env_base, RuleBasedPolicy())
        self.assertTrue(all(abs(h["delay_imbalance_kw"]) < 1e-12 for h in env_base.history))
        self.assertTrue(all(abs(st.k_aging_mult - 1.0) < 1e-12 for st in env_base.states))

    def test_stochastic_step_aging_and_cell_heterogeneity_with_aci(self):
        # 1) 同一轨迹在开启 aging_noise_cv > 0 后不再产生确定性同一损耗，而是呈现微观退化方差
        """验证：stochastic step aging and cell heterogeneity with aci。"""
        ev = self.ev
        finals = []
        for s in range(8):
            st = EVState(z=0.50, v_rc=0.0, h=0.92, k_aging_mult=1.35, aging_noise_cv=0.15)
            rng = np.random.RandomState(100 + s)
            for _ in range(6):
                st, _, _, _, _, _ = step_true(
                    ev, st, 7.0, self.params, self.aging, rng,
                    sigma_v=0.1, thermal=True, two_node_thermal=True,
                    nonlinear_aging=True, dynamic_ecm=True, latent_aging=True,
                )
            finals.append(st.damage_pct)
        self.assertGreater(float(np.std(finals)), 1e-6)

        # 2) 车群尺度开启 cell_heterogeneity + adaptive_conformal 后，个体动力学各异且不泄漏给默认未开开关环境
        env_het = V2GEnv(
            seed=3, n_ev=12,
            dynamic_battery_twin=True,
            cell_heterogeneity=True, aging_cv=0.30, aging_proc_cv=0.12,
            adaptive_conformal=True,
            obs_delay_steps=1, act_delay_steps=1,
            robust_tube=True, dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.10,
            volt_var=True,
        )
        run_episode(env_het, CausalAGCReserveMaxMILPPolicy(env_het.day, horizon=6))
        k_mults = [st.k_aging_mult for st in env_het.states]
        r_mults = [st.r_cell_mult for st in env_het.states]
        self.assertGreater(float(np.std(k_mults)), 0.05)
        self.assertGreater(float(np.std(r_mults)), 0.03)
        self.assertEqual(env_het.ledger["violation_penalty"], 0.0)
        self.assertAlmostEqual(env_het.ledger["shortfall_kwh"], 0.0, places=4)
        margins = [h["dyn_conformal_margin"] for h in env_het.history]
        self.assertTrue(all(np.isfinite(m) and m > 0.0 for m in margins))


if __name__ == "__main__":
    unittest.main()
