"""SOH 观测器与 env 接入测试。"""

import unittest

import numpy as np

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.experiments import sweep_soh_error
from v2g.core.model import Action, EVSpec
from v2g.algorithms.policy import RuleBasedPolicy
from v2g.battery.soh import (
    PinnSohObserver,
    SohObserver,
    SohObserverParams,
    load_soh_sessions,
)


class TestSohObserver(unittest.TestCase):
    def test_zero_bias_noise_returns_truth(self):
        """验证：zero bias noise returns truth。"""
        observer = SohObserver()
        h = observer.initial(0.95, np.random.RandomState(0))
        self.assertAlmostEqual(h, 0.95, places=12)

    def test_relative_bias(self):
        """验证：relative bias。"""
        observer = SohObserver(SohObserverParams(bias=-0.02))
        h = observer.initial(0.95, np.random.RandomState(0))
        self.assertAlmostEqual(h, 0.95 * 0.98, places=12)

    def test_output_is_clipped(self):
        """验证：output is clipped。"""
        observer = SohObserver(SohObserverParams(bias=0.10))
        self.assertAlmostEqual(observer.initial(0.99, np.random.RandomState(0)), 1.0)

    def test_propagate_subtracts_damage(self):
        """验证：propagate subtracts damage。"""
        observer = SohObserver()
        h = observer.propagate(0.95, 0.1, np.random.RandomState(0))
        self.assertAlmostEqual(h, 0.949, places=12)

    def test_propagate_clipped_at_zero(self):
        """验证：propagate clipped at zero。"""
        observer = SohObserver()
        self.assertEqual(observer.propagate(0.001, 1.0, np.random.RandomState(0)), 0.0)

    def test_env_uses_observer_for_h_est(self):
        """验证：env uses observer for h est。"""
        observer = SohObserver(SohObserverParams(bias=-0.02))
        env = V2GEnv(seed=0, n_ev=4, soh_observer=observer)
        env.reset(seed=0)
        for i in range(env.n_ev):
            self.assertAlmostEqual(env.h_est[i], env.states[i].h * 0.98, places=10)

    def test_soh_sweep_shape(self):
        """验证：soh sweep shape。"""
        rows = sweep_soh_error(seed=0, n_ev=4, bias_values=(-0.01, 0.0, 0.01))
        self.assertEqual(len(rows), 3)
        self.assertEqual({r["soh_bias"] for r in rows}, {-0.01, 0.0, 0.01})
        for row in rows:
            self.assertEqual(row["steps"], 96)
            self.assertGreaterEqual(row["runtime_s"], 0.0)

    def test_observer_does_not_change_true_trajectory(self):
        # 目标低于初始 SOC，零动作始终可行，隔离观测器与真实物理。
        """验证：observer does not change true trajectory。"""
        ev = EVSpec(0, 18, 0, 96, 50.0, 0.95, 0.80, 0.20, 7.0, 4.0)
        env_a = V2GEnv(seed=0, n_ev=1, soh_observer=SohObserver())
        env_b = V2GEnv(
            seed=0, n_ev=1,
            soh_observer=SohObserver(SohObserverParams(bias=-0.02)),
        )
        for env in (env_a, env_b):
            env.fleet = [ev]
            env.n_ev = 1
            env.reset(seed=0)
        done = False
        while not done:
            _, _, done_a, _ = env_a.step(Action(0.0, 0.0, 0.0))
            _, _, done_b, _ = env_b.step(Action(0.0, 0.0, 0.0))
            done = done_a or done_b
        self.assertAlmostEqual(env_a.states[0].z, env_b.states[0].z, places=12)
        self.assertAlmostEqual(env_a.states[0].h, env_b.states[0].h, places=12)


class TestPinnObserver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sessions = load_soh_sessions()

    def test_session_estimate_is_close(self):
        """验证：session estimate is close。"""
        observer = PinnSohObserver()
        session = self.sessions[0]
        h = observer.initial(session["true_soh"], np.random.RandomState(0), session)
        self.assertLess(abs(h - session["true_soh"]), 0.03)

    def test_missing_session_raises(self):
        """验证：missing session raises。"""
        with self.assertRaises(ValueError):
            PinnSohObserver().initial(0.95, np.random.RandomState(0))

    def test_session_sets_initial_true_soh(self):
        """验证：session sets initial true soh。"""
        env = V2GEnv(seed=0, n_ev=2, soh_sessions=self.sessions[:2])
        env.reset(seed=0)
        for i in range(2):
            self.assertAlmostEqual(env.states[i].h, self.sessions[i]["true_soh"])
            self.assertAlmostEqual(env.soh_init_est[i], self.sessions[i]["true_soh"])

    def test_pinn_closed_loop_is_finite(self):
        """验证：pinn closed loop is finite。"""
        env = V2GEnv(
            seed=0,
            n_ev=3,
            soh_observer=PinnSohObserver(),
            soh_sessions=self.sessions[:3],
        )
        run_episode(env, RuleBasedPolicy())
        self.assertEqual(len(env.history), 96)
        for est, state in zip(env.h_est, env.states):
            self.assertTrue(np.isfinite(est))
            self.assertLess(abs(est - state.h), 0.05)


if __name__ == "__main__":
    unittest.main()
