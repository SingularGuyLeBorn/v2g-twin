"""闭环环境的整日回归、账本对账与耗时验收。"""

import time
import unittest

import numpy as np

from v2g.problem.env import DispatchConflict, OBS_DIM, ObsIndex, V2GEnv, activate_reserve
from v2g.core.model import Action
from v2g.algorithms.policy import RuleBasedPolicy


class TestClosedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = V2GEnv(seed=0, n_ev=20)
        cls.policy = RuleBasedPolicy()
        obs = cls.env.reset(seed=0)
        cls.rewards = []
        t0 = time.perf_counter()
        done = False
        while not done:
            obs, reward, done, _ = cls.env.step(cls.policy.act(obs))
            cls.rewards.append(reward)
        cls.runtime_s = time.perf_counter() - t0

    def test_exactly_96_steps(self):
        """验证：exactly 96 steps。"""
        self.assertEqual(len(self.env.history), 96)

    def test_rewards_are_finite(self):
        """验证：rewards are finite。"""
        self.assertTrue(np.isfinite(self.rewards).all())

    def test_ledger_reconciles(self):
        """验证：ledger reconciles。"""
        self.assertAlmostEqual(
            sum(self.rewards), self.env.ledger["reward"], places=6
        )

    def test_no_grid_violation(self):
        """验证：no grid violation。"""
        self.assertAlmostEqual(self.env.ledger["violation_penalty"], 0.0, places=6)

    def test_departure_target_met(self):
        # 规则策略应把离站缺电压到很小；这里是验证闭环约束，不是优化性能。
        """验证：departure target met。"""
        self.assertLess(self.env.ledger["shortfall_kwh"], 0.5)

    def test_runtime_under_60s(self):
        """验证：runtime under 60s。"""
        self.assertLess(self.runtime_s, 60.0)

    def test_observation_dimension(self):
        """验证：observation dimension。"""
        env = V2GEnv(seed=0, n_ev=20)
        obs = env.reset(seed=0)
        self.assertEqual(len(obs), OBS_DIM)

    def test_reproducible_with_same_seed(self):
        """验证：reproducible with same seed。"""
        env_a = V2GEnv(seed=1, n_ev=20)
        env_b = V2GEnv(seed=1, n_ev=20)
        policy = RuleBasedPolicy()
        for env in (env_a, env_b):
            obs = env.reset(seed=1)
            done = False
            while not done:
                obs, _, done, _ = env.step(policy.act(obs))
        self.assertAlmostEqual(
            env_a.ledger["reward"], env_b.ledger["reward"], places=9
        )
        self.assertAlmostEqual(
            env_a.ledger["aging_cost"], env_b.ledger["aging_cost"], places=9
        )

    def test_agc_activation_hand_cases(self):
        """验证：agc activation hand cases。"""
        p, up, dn = activate_reserve(10.0, 4.0, 6.0, 0.0)
        self.assertEqual((p, up, dn), (10.0, 0.0, 0.0))
        p, up, dn = activate_reserve(10.0, 4.0, 6.0, 1.0)
        self.assertEqual((p, up, dn), (6.0, 4.0, 0.0))
        p, up, dn = activate_reserve(10.0, 4.0, 6.0, -1.0)
        self.assertEqual((p, up, dn), (16.0, 0.0, 6.0))
        p, up, dn = activate_reserve(10.0, 4.0, 6.0, 0.5)
        self.assertAlmostEqual(p, 8.0)
        self.assertAlmostEqual(up, 2.0)

    def test_empty_intersection_raises(self):
        """验证：empty intersection raises。"""
        env = V2GEnv(seed=0, n_ev=20)
        env.reset(seed=0)
        env.grid.feasible_interval = lambda **kwargs: (300.0, 400.0)
        env._grid_interval_cache = {}
        with self.assertRaises(DispatchConflict):
            env._prepare(36)

    def test_nan_grid_interval_raises(self):
        """验证：nan grid interval raises。"""
        env = V2GEnv(seed=0, n_ev=20)
        env.reset(seed=0)
        env.grid.feasible_interval = lambda **kwargs: (float("nan"), float("nan"))
        env._grid_interval_cache = {}
        with self.assertRaises(DispatchConflict):
            env._prepare(36)

    def test_action_is_clipped_by_safety_layer(self):
        """验证：action is clipped by safety layer。"""
        env = V2GEnv(seed=2, n_ev=20)
        env.reset(seed=2)
        # 走到的第一个有车时段，再扔一个远超范围的请求。
        obs = env.reset(seed=2)
        done = False
        while not done and obs[ObsIndex.N_PRESENT] == 0.0:
            obs, _, done, _ = env.step(Action(0.0, 0.0, 0.0))
        if done:
            self.skipTest("seed=2 没有在站车辆")
        _, _, _, info = env.step(Action(1000.0, 1000.0, 1000.0))
        self.assertLessEqual(info["p_total_kw"], 300.0)
        self.assertGreaterEqual(info["p_total_kw"], -250.0)


if __name__ == "__main__":
    unittest.main()
