"""电池孪生与后续纯函数模块的手算例。"""

import math
import unittest

import numpy as np

from v2g.flexibility.flex import InfeasibleError, bounds, flex_box
from v2g.core.model import AgingParams, BatteryParams, EVSpec, make_fleet
from v2g.battery.twin import (
    aging_rate,
    damage_step,
    ekf_step,
    initial_states,
    pack_current,
    predict,
    step_true,
)


class TestBatteryModel(unittest.TestCase):
    def setUp(self):
        self.params = BatteryParams()
        self.aging = AgingParams()
        self.ev = make_fleet(1, seed=0)[0]

    def test_soc_energy_consistency(self):
        """10 kW 交流充电一步，电池侧 2.375 kWh，SOC 增量可手算。"""
        z_next, _, _, p_dc, delta_e, i_a = predict(
            self.ev.e_nom_kwh, z=0.5, v_rc=0.0, p_ac=10.0, h=1.0, params=self.params
        )
        self.assertAlmostEqual(p_dc, 9.5, places=6)
        self.assertAlmostEqual(delta_e, 2.375, places=6)
        self.assertAlmostEqual(z_next, 0.5 + 2.375 / 50.0, places=6)
        self.assertAlmostEqual(i_a, -9.5 * 1000.0 / 350.0, places=6)

    def test_pack_current(self):
        """验证：pack current。"""
        self.assertAlmostEqual(pack_current(10.0, self.params), -28.571428, places=5)

    def test_charge_raises_terminal_voltage(self):
        """验证：charge raises terminal voltage。"""
        z_next, v_rc, u_pred, _, _, _ = predict(
            self.ev.e_nom_kwh, z=0.5, v_rc=0.0, p_ac=10.0, h=1.0,
            params=self.params,
        )
        self.assertLess(v_rc, 0.0)
        self.assertGreater(u_pred, self.params.ocv(z_next))

    def test_discharge_lowers_terminal_voltage(self):
        """验证：discharge lowers terminal voltage。"""
        z_next, v_rc, u_pred, _, _, _ = predict(
            self.ev.e_nom_kwh, z=0.5, v_rc=0.0, p_ac=-10.0, h=1.0,
            params=self.params,
        )
        self.assertGreater(v_rc, 0.0)
        self.assertLess(u_pred, self.params.ocv(z_next))

    def test_rc_decay_with_zero_current(self):
        """验证：rc decay with zero current。"""
        a = math.exp(-0.25 * 3600.0 / (self.params.rp_ohm * self.params.cp_f))
        _, v_rc_next, _, _, _, _ = predict(
            self.ev.e_nom_kwh, z=0.5, v_rc=1.0, p_ac=0.0, h=1.0, params=self.params
        )
        self.assertAlmostEqual(v_rc_next, a, places=8)

    def test_damage_high_soc_is_more_expensive(self):
        """验证：damage high soc is more expensive。"""
        _, c_mid = damage_step(0.5, 1.0, self.aging)
        _, c_high = damage_step(0.85, 1.0, self.aging)
        self.assertGreater(c_high, c_mid)

    def test_high_soc_bin(self):
        """验证：high soc bin。"""
        _, k_high, _ = aging_rate(0.85, self.aging)
        _, k_mid, _ = aging_rate(0.5, self.aging)
        self.assertGreater(k_high, k_mid)

    def test_h_decreases_after_throughput(self):
        """验证：h decreases after throughput。"""
        state, twin = initial_states(self.ev, np.random.RandomState(0))
        for _ in range(10):
            state, u_meas, _, _, dmg, _ = step_true(
                self.ev, state, 7.0, self.params, self.aging, np.random.RandomState(1)
            )
            self.assertGreater(dmg, 0.0)
            twin = ekf_step(self.ev, twin, 7.0, state.h, u_meas, self.params)
        self.assertLess(state.h, self.ev.h0)
        self.assertGreater(state.damage_pct, 0.0)
        self.assertTrue(np.isfinite(twin.z_hat))

    def test_ekf_reduces_soc_error(self):
        """给电流激励，EKF 应把 5 个百分点的初始误差压下去。"""
        state = type("S", (), {"z": 0.5, "v_rc": 0.0, "h": 1.0, "damage_pct": 0.0})()
        twin = type(
            "T",
            (),
            {
                "z_hat": 0.55,
                "v_rc_hat": 0.0,
                "cov": np.diag([1e-4, 1e-2]),
                "p_prev": 0.0,
            },
        )()
        rng = np.random.RandomState(3)
        initial_error = abs(twin.z_hat - state.z)
        for k in range(30):
            p_ac = 5.0 if k < 10 else (-5.0 if k < 20 else 0.0)
            state, u_meas, _, _, _, _ = step_true(
                self.ev, state, p_ac, self.params, self.aging, rng, sigma_v=0.05
            )
            twin = ekf_step(self.ev, twin, p_ac, state.h, u_meas, self.params, r_var=0.0025)
        final_error = abs(twin.z_hat - state.z)
        self.assertLess(final_error, initial_error * 0.5)


class TestFlexibility(unittest.TestCase):
    def setUp(self):
        self.params = BatteryParams()
        self.aging = AgingParams()
        self.ev = EVSpec(
            index=0,
            bus=18,
            arr_step=0,
            dep_step=5,
            e_nom_kwh=60.0,
            h0=0.95,
            z0=0.60,
            target=0.80,
            p_max_kw=11.0,
            ramp_kw_per_step=100.0,
        )

    def test_75min_example(self):
        """文档里的例子：75 分钟、60 kWh、11 kW，下界应为 +4 kW。"""
        lo, hi = bounds(self.ev, z_hat=0.60, h_est=0.95, p_prev=0.0, k=0,
                        params=self.params)
        # 下界带 1 W 级数值余量，约 4.001 kW；物理上就是“至少 4 kW”。
        self.assertAlmostEqual(lo, 4.0, delta=2e-3)
        self.assertAlmostEqual(hi, 11.0, places=3)

    def test_ramp_limits_upper(self):
        """验证：ramp limits upper。"""
        ev = EVSpec(
            index=0, bus=18, arr_step=0, dep_step=32, e_nom_kwh=60.0,
            h0=0.95, z0=0.60, target=0.80, p_max_kw=11.0,
            ramp_kw_per_step=4.0,
        )
        lo, hi = bounds(ev, z_hat=0.60, h_est=0.95, p_prev=0.0, k=0,
                        params=self.params)
        self.assertAlmostEqual(lo, -4.0, places=3)
        self.assertAlmostEqual(hi, 4.0, places=3)

    def test_ramp_five_steps_infeasible(self):
        """5 步、爬坡 4 kW 时首步最多 4 kW，到不了 11.4 kWh 的缺口。"""
        ev = EVSpec(
            index=0, bus=18, arr_step=0, dep_step=5, e_nom_kwh=60.0,
            h0=0.95, z0=0.60, target=0.80, p_max_kw=11.0,
            ramp_kw_per_step=4.0,
        )
        with self.assertRaises(InfeasibleError):
            bounds(ev, z_hat=0.60, h_est=0.95, p_prev=0.0, k=0,
                   params=self.params)

    def test_flex_price_rises_with_temperature(self):
        """验证：flex price rises with temperature。"""
        ev = EVSpec(
            index=0, bus=18, arr_step=0, dep_step=32, e_nom_kwh=60.0,
            h0=0.95, z0=0.60, target=0.80, p_max_kw=11.0,
            ramp_kw_per_step=4.0,
        )
        cool = flex_box(ev, 0.60, 0.95, 0.0, 0, self.params, self.aging, temp_c=25.0)
        hot = flex_box(ev, 0.60, 0.95, 0.0, 0, self.params, self.aging, temp_c=35.0)
        self.assertGreater(hot.c_deg, cool.c_deg)

    def test_following_lower_bound_reaches_target(self):
        """验证：following lower bound reaches target。"""
        z = 0.60
        for k in range(5):
            lo, _ = bounds(self.ev, z_hat=z, h_est=0.95, p_prev=0.0, k=k,
                           params=self.params)
            z, _, _, _, _, _ = predict(self.ev.e_nom_kwh, z, 0.0, lo, 0.95, self.params)
        self.assertGreaterEqual(z, 0.80 - 1e-9)

    def test_infeasible_too_late(self):
        """验证：infeasible too late。"""
        ev = EVSpec(
            index=0, bus=18, arr_step=4, dep_step=5, e_nom_kwh=60.0,
            h0=0.95, z0=0.20, target=0.90, p_max_kw=11.0,
            ramp_kw_per_step=100.0,
        )
        with self.assertRaises(InfeasibleError):
            bounds(ev, z_hat=0.20, h_est=0.95, p_prev=0.0, k=4,
                   params=self.params)

    def test_flex_box_flags_infeasible(self):
        """验证：flex box flags infeasible。"""
        ev = EVSpec(
            index=0, bus=18, arr_step=4, dep_step=5, e_nom_kwh=60.0,
            h0=0.95, z0=0.20, target=0.90, p_max_kw=11.0,
            ramp_kw_per_step=100.0,
        )
        box = flex_box(ev, z_hat=0.20, h_est=0.95, p_prev=0.0, k=4,
                       params=self.params, aging=self.aging)
        self.assertFalse(box.feasible)


if __name__ == "__main__":
    unittest.main()
