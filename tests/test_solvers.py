import unittest

try:
    from scipy.optimize import milp  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from v2g.env import V2GEnv
from v2g.experiments import run_episode


@unittest.skipUnless(HAS_SCIPY, "需要 scipy HiGHS 求解器")
class TestSolvers(unittest.TestCase):
    def test_rolling_and_oracle_milp_run_cleanly(self):
        from v2g.solvers import OracleMILPPolicy, RollingMILPPolicy, StandardMILPPolicy

        for cls in (StandardMILPPolicy, RollingMILPPolicy, OracleMILPPolicy):
            env = V2GEnv(seed=0, n_ev=10)
            policy = cls(env.day)
            run_episode(env, policy)
            self.assertEqual(len(env.history), 96)
            self.assertEqual(env.ledger["violation_penalty"], 0.0)
            self.assertLessEqual(env.ledger["shortfall_kwh"], 0.5)


if __name__ == "__main__":
    unittest.main()
