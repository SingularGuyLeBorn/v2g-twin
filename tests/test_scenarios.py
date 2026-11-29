"""公开数据、多节点、热模型与跨日场景测试。"""

import unittest

import numpy as np

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.experiments import run_multiday
from v2g.core.model import AgingParams, BatteryParams, EVState, make_fleet
from v2g.algorithms.policy import RuleBasedPolicy
from v2g.battery.twin import step_true, temperature_power_limit


class TestPublicAndZones(unittest.TestCase):
    def test_public_case_runs(self):
        """验证：public case runs。"""
        env = V2GEnv(seed=0, public=True)
        run_episode(env, RuleBasedPolicy())
        self.assertEqual(len(env.history), 96)
        self.assertEqual(len(env.fleet), 20)
        self.assertLess(env.ledger["shortfall_kwh"], 0.1)

    def test_three_zone_placement_has_no_violation(self):
        """验证：three zone placement has no violation。"""
        env = V2GEnv(seed=0, n_ev=6, zone_buses=(6, 18, 30))
        run_episode(env, RuleBasedPolicy())
        self.assertAlmostEqual(env.ledger["violation_penalty"], 0.0, places=6)
        self.assertEqual({ev.bus for ev in env.fleet}, {6, 18, 30})


class TestThermal(unittest.TestCase):
    def test_power_limit_curve(self):
        """验证：power limit curve。"""
        params = BatteryParams()
        self.assertEqual(temperature_power_limit(params, 35.0), 1.0)
        self.assertAlmostEqual(temperature_power_limit(params, 42.5), 0.5)
        self.assertEqual(temperature_power_limit(params, 46.0), 0.0)

    def test_charging_heats_and_rest_cools(self):
        """验证：charging heats and rest cools。"""
        params = BatteryParams()
        state = EVState(z=0.5, v_rc=0.0, h=1.0, temp_c=30.0)
        ev = make_fleet(1, seed=0)[0]
        aging = AgingParams()
        hot, _, _, _, _, _ = step_true(
            ev, state, 7.0, params, aging,
            np.random.RandomState(0), temp_c=30.0, thermal=True,
        )
        self.assertGreater(hot.temp_c, 30.0)
        cool, _, _, _, _, _ = step_true(
            ev, hot, 0.0, params, aging,
            np.random.RandomState(0), temp_c=20.0, thermal=True,
        )
        self.assertLess(cool.temp_c, hot.temp_c)

    def test_thermal_env_is_finite(self):
        """验证：thermal env is finite。"""
        env = V2GEnv(seed=0, n_ev=4, thermal=True)
        run_episode(env, RuleBasedPolicy())
        temps = [h["max_temp"] for h in env.history if np.isfinite(h["max_temp"])]
        self.assertTrue(all(np.isfinite(temps)))
        self.assertGreater(max(temps), 25.0)


class TestMultiday(unittest.TestCase):
    def test_soh_carries_across_days(self):
        """验证：soh carries across days。"""
        rows, env = run_multiday(
            lambda env, day: RuleBasedPolicy(), days=3, seed=0, n_ev=4,
        )
        self.assertEqual(len(rows), 3)
        self.assertGreaterEqual(rows[0]["mean_soh"], rows[-1]["mean_soh"])
        self.assertLess(rows[-1]["mean_soh"], 0.95)
        self.assertAlmostEqual(rows[-1]["shortfall_kwh"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
