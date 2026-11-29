import unittest

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from scipy.optimize import milp  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.algorithms.mpc import MPCPolicy


class TestStagedMerge(unittest.TestCase):
    @unittest.skipUnless(HAS_SCIPY, "需要 scipy HiGHS 求解器")
    def test_env_with_calendar_aging_and_traffic_t1_t3(self):
        """验证：env with calendar aging and traffic t1 t3。"""
        from v2g.algorithms.solvers import RollingMILPPolicy

        for tl in ("T1", "T2", "T3"):
            env = V2GEnv(
                seed=0,
                n_ev=10,
                calendar_aging=True,
                chemistry="NMC",
                traffic_layer=tl,
                zone_buses=(6, 18, 30),
            )
            run_episode(env, RollingMILPPolicy(env.day, horizon=6))
            self.assertEqual(len(env.history), 96)
            self.assertEqual(env.ledger["violation_penalty"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "需要训练端 torch")
    def test_env_with_mamba_observer_sessions(self):
        """验证：env with mamba observer sessions。"""
        from v2g.battery.mamba_soh import MambaSohObserver, load_seq_sessions

        sessions = load_seq_sessions()
        obs = MambaSohObserver(device="cpu")
        env = V2GEnv(
            seed=0,
            n_ev=8,
            soh_observer=obs,
            soh_sessions=sessions,
            calendar_aging=True,
            traffic_layer="T1",
        )
        run_episode(env, MPCPolicy(env.day))
        self.assertEqual(len(env.history), 96)
        self.assertTrue(all(0.5 < st.h <= 1.15 for st in env.states))


if __name__ == "__main__":
    unittest.main()
