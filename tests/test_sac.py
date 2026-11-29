"""SAC 组件与最小训练闭环测试。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.core.model import Action


@unittest.skipUnless(HAS_TORCH, "需要训练端 torch")
class TestSAC(unittest.TestCase):
    def test_action_mapping_respects_bounds(self):
        """验证：action mapping respects bounds。"""
        from v2g.algorithms.sac import SACAgent

        agent = SACAgent(obs_dim=22, seed=0)
        obs = np.zeros(22)
        obs[6] = 0.5      # N_PRESENT
        obs[16] = 0.2     # LO
        obs[17] = 0.8     # HI
        for u in (np.array([-1.0, -1.0, -1.0]), np.zeros(3),
                  np.array([1.0, 1.0, 1.0])):
            action = agent.to_action(u, obs)
            self.assertGreaterEqual(action.base_kw, 20.0 - 1e-9)
            self.assertLessEqual(action.base_kw, 80.0 + 1e-9)
            self.assertGreaterEqual(action.up_kw, 0.0)
            self.assertGreaterEqual(action.dn_kw, 0.0)
            self.assertLessEqual(action.up_kw, action.base_kw - 20.0 + 1e-9)
            self.assertLessEqual(action.dn_kw, 80.0 - action.base_kw + 1e-9)

    def test_tiny_training_is_finite_and_safe(self):
        """验证：tiny training is finite and safe。"""
        from v2g.algorithms.sac import SACPolicy, train_sac

        env = V2GEnv(seed=0, n_ev=2)
        agent, history = train_sac(
            env, episodes=2, seed=0, warmup=50, batch=16, fixed_alpha=0.1
        )
        self.assertEqual(len(history), 2)
        self.assertTrue(np.isfinite(history[-1]["reward"]))
        env2 = V2GEnv(seed=0, n_ev=2)
        run_episode(env2, SACPolicy(agent))
        self.assertLess(env2.ledger["shortfall_kwh"], 0.05)

    def test_save_load_roundtrip(self):
        """验证：save load roundtrip。"""
        from v2g.algorithms.sac import SACAgent

        agent = SACAgent(obs_dim=22, seed=1)
        obs = np.zeros(22)
        obs[6] = 0.5
        obs[16] = -1.0
        obs[17] = 1.0
        before = agent.act(obs, deterministic=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent.pt"
            agent.save(path)
            loaded = SACAgent(obs_dim=22, seed=2).load(path)
        after = loaded.act(obs, deterministic=True)
        np.testing.assert_allclose(before, after, atol=1e-7)

    def test_lagrangian_rises_over_budget_and_falls_to_zero(self):
        """验证：lagrangian rises over budget and falls to zero。"""
        from v2g.algorithms.sac import SACAgent

        agent = SACAgent(obs_dim=22, seed=0)
        agent.update_lambda(aging_cost=300.0, budget=200.0, lr=0.02)
        self.assertGreater(agent.lam, 0.0)
        first = agent.lam
        agent.update_lambda(aging_cost=100.0, budget=200.0, lr=0.02)
        self.assertLess(agent.lam, first)
        agent.update_lambda(aging_cost=0.0, budget=200.0, lr=0.02)
        self.assertEqual(agent.lam, 0.0)


if __name__ == "__main__":
    unittest.main()
