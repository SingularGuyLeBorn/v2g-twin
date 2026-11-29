"""MPC 基线与健康包络/恒效率盒观测测试。"""

import unittest

import numpy as np

from v2g.problem.env import ObsIndex, V2GEnv, load_day
from v2g.problem.rollout import run_episode
from v2g.core.model import Action
from v2g.algorithms.mpc import MPCPolicy


class TestMPC(unittest.TestCase):
    def test_mpc_meets_departure_with_small_fleet(self):
        """验证：mpc meets departure with small fleet。"""
        env = V2GEnv(seed=0, n_ev=6)
        policy = MPCPolicy(load_day())
        run_episode(env, policy)
        self.assertEqual(len(env.history), 96)
        self.assertLess(env.ledger["shortfall_kwh"], 0.05)
        self.assertGreaterEqual(env.ledger["violation_penalty"], 0.0)

    def test_health_and_box_capacity_in_observation(self):
        """验证：health and box capacity in observation。"""
        health = V2GEnv(seed=0, n_ev=4, health_envelope=True)
        box = V2GEnv(seed=0, n_ev=4, health_envelope=False, aging_price="linear")
        h_obs = health.reset(seed=0)
        b_obs = box.reset(seed=0)
        done = False
        while not done and h_obs[ObsIndex.N_PRESENT] == 0.0:
            h_obs, _, done, _ = health.step(Action(0.0, 0.0, 0.0))
            b_obs, _, done_b, _ = box.step(Action(0.0, 0.0, 0.0))
            done = done or done_b
        if done:
            self.skipTest("seed=0 没有在站车辆")
        self.assertGreater(h_obs[ObsIndex.CAP], 0.0)
        self.assertAlmostEqual(
            h_obs[ObsIndex.CAP] / b_obs[ObsIndex.CAP], 0.95, places=6
        )

    def test_energy_observation_is_finite(self):
        """验证：energy observation is finite。"""
        env = V2GEnv(seed=0, n_ev=4)
        obs = env.reset(seed=0)
        while obs[ObsIndex.N_PRESENT] == 0.0:
            obs, _, _, _ = env.step(Action(0.0, 0.0, 0.0))
        for idx in (ObsIndex.E_NOW, ObsIndex.E_TARGET, ObsIndex.CAP,
                    ObsIndex.GAP_TOTAL):
            self.assertTrue(np.isfinite(obs[idx]))
            self.assertGreaterEqual(obs[idx], 0.0)


if __name__ == "__main__":
    unittest.main()
