"""V5 Imp-26：物理极限求解与双端突破（ReserveMaxMILP + Reserve-Guided-TD3）单元测试。"""

import unittest

import numpy as np

from v2g.env import V2GEnv
from v2g.experiments import run_episode
from v2g.rl_algos import train_reserve_guided_td3
from v2g.solvers import (
    CausalAGCPredictor,
    CausalAGCReserveMaxMILPPolicy,
    ExactTrajectoryCeilingSolver,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
)


class TestV5Breakthrough(unittest.TestCase):
    def test_imp27a_dynamic_conformal_departure_shield(self):
        env_dyn = V2GEnv(
            seed=1,
            n_ev=20,
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.08,
        )
        run_episode(env_dyn, ReserveMaxMILPPolicy(env_dyn.day, horizon=10))
        self.assertAlmostEqual(env_dyn.ledger["shortfall_kwh"], 0.0, places=5)

    def test_imp27b_causal_agc_predictor_and_solver(self):
        pred = CausalAGCPredictor(order=4, ridge=1e-2)
        for k in range(20):
            pred.observe(0.6 * np.sin(2.0 * np.pi * k / 24.0))
        y_hat = pred.predict_one()
        y_true = 0.6 * np.sin(2.0 * np.pi * 20.0 / 24.0)
        self.assertLess(abs(y_hat - y_true), 0.05)

        env = V2GEnv(
            seed=0,
            n_ev=20,
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.08,
        )
        pol = CausalAGCReserveMaxMILPPolicy(env.day, horizon=10)
        run_episode(env, pol)
        self.assertAlmostEqual(env.ledger["shortfall_kwh"], 0.0, places=5)
        self.assertGreater(env.ledger["reward"], -250.0)

    def test_imp27b_reserve_guided_td3_agc_memory_smoke(self):
        env = V2GEnv(
            seed=0,
            reward_shaping=True,
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.08,
        )
        pol, hist, summ = train_reserve_guided_td3(
            env,
            seed=0,
            train_seeds=(0,),
            val_seeds=(100,),
            n_demo_eps=2,
            offline_updates=12,
            max_episodes=4,
            hidden_dim=64,
            batch_size=32,
            use_agc_memory=True,
            device="cpu",
        )
        self.assertEqual(len(hist), 4)
        self.assertEqual(pol.name, "reserve_guided_td3_agc")
        self.assertIn("best_score", summ)
        run_episode(env, pol)
        self.assertTrue(np.isfinite(env.ledger["reward"]))
    def test_imp26a_reserve_max_milp(self):
        env_rm = V2GEnv(seed=0, n_ev=20)
        pol_rm = ReserveMaxMILPPolicy(env_rm.day, horizon=10)
        run_episode(env_rm, pol_rm)
        self.assertAlmostEqual(env_rm.ledger["shortfall_kwh"], 0.0, places=4)

        env_base = V2GEnv(seed=0, n_ev=20)
        run_episode(env_base, RollingMILPPolicy(env_base.day, horizon=8))
        # Imp-26a 在 seed=0 上应显著优于原 Rolling-MILP (H=8) 且保持零违约
        self.assertGreater(env_rm.ledger["reward"], env_base.ledger["reward"])

    def test_imp26_exact_trajectory_ceiling_solver(self):
        solver = ExactTrajectoryCeilingSolver(n_ev=20, n_passes=1, n_grid=3, step_stride=4)
        res = solver.solve(seed=0)
        self.assertAlmostEqual(res["shortfall_kwh"], 0.0, places=4)
        self.assertGreater(res["reward"], res["roll_h12_reward"])
        self.assertGreater(res["reward"], res["reserve_max_reward"])

    def test_imp26b_reserve_guided_td3_smoke(self):
        env = V2GEnv(seed=0, reward_shaping=True, robust_tube=True)
        pol, hist, summ = train_reserve_guided_td3(
            env,
            seed=0,
            train_seeds=(0,),
            val_seeds=(100,),
            n_demo_eps=2,
            offline_updates=12,
            max_episodes=4,
            hidden_dim=64,
            batch_size=32,
            device="cpu",
        )
        self.assertEqual(len(hist), 4)
        self.assertIn("best_score", summ)
        run_episode(env, pol)
        self.assertTrue(np.isfinite(env.ledger["reward"]))


if __name__ == "__main__":
    unittest.main()
