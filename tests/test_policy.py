"""策略接口与 CEM 训练冒烟测试。"""

import unittest

import numpy as np

from v2g.problem.env import OBS_DIM, ObsIndex, V2GEnv
from v2g.algorithms.policy import CEMPolicy, RuleBasedPolicy
from v2g.algorithms.cem import train_cem


class TestPolicies(unittest.TestCase):
    def test_rule_action_within_bounds(self):
        """验证：rule action within bounds。"""
        obs = np.zeros(OBS_DIM)
        obs[ObsIndex.N_PRESENT] = 0.5
        obs[ObsIndex.PRICE] = 0.1
        obs[ObsIndex.LO] = -0.5
        obs[ObsIndex.HI] = 0.5
        action = RuleBasedPolicy().act(obs)
        self.assertGreaterEqual(action.base_kw, -50.0)
        self.assertLessEqual(action.base_kw, 50.0)
        self.assertGreaterEqual(action.up_kw, 0.0)
        self.assertGreaterEqual(action.dn_kw, 0.0)

    def test_cem_action_within_bounds(self):
        """验证：cem action within bounds。"""
        obs = np.zeros(OBS_DIM)
        obs[ObsIndex.N_PRESENT] = 0.5
        obs[ObsIndex.LO] = -0.5
        obs[ObsIndex.HI] = 0.5
        action = CEMPolicy(obs_dim=OBS_DIM).act(obs)
        self.assertGreaterEqual(action.base_kw, -50.0)
        self.assertLessEqual(action.base_kw, 50.0)
        self.assertGreaterEqual(action.up_kw, 0.0)
        self.assertGreaterEqual(action.dn_kw, 0.0)

    def test_cem_train_smoke(self):
        """验证：cem train smoke。"""
        env = V2GEnv(seed=0, n_ev=4)
        policy = CEMPolicy(obs_dim=OBS_DIM, seed=0)
        train_cem(policy, env, seed=0, generations=1, population=2, elite=1)
        self.assertTrue(np.isfinite(policy.W).all())
        self.assertTrue(np.isfinite(policy.b).all())


if __name__ == "__main__":
    unittest.main()
