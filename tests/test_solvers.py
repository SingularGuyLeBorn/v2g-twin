import unittest

try:
    from scipy.optimize import milp  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode


@unittest.skipUnless(HAS_SCIPY, "需要 scipy HiGHS 求解器")
class TestSolvers(unittest.TestCase):
    def test_rolling_and_oracle_milp_run_cleanly(self):
        """验证：rolling and oracle milp run cleanly。"""
        from v2g.algorithms.solvers import (
            ExactPerEVOracleMILP,
            OracleMILPPolicy,
            RollingMILPPolicy,
            ScenarioTreeDROMILPPolicy,
            StandardMILPPolicy,
        )

        for cls in (StandardMILPPolicy, RollingMILPPolicy, OracleMILPPolicy, ScenarioTreeDROMILPPolicy):
            env = V2GEnv(seed=0, n_ev=10)
            policy = cls(env.day)
            run_episode(env, policy)
            self.assertEqual(len(env.history), 96)
            self.assertEqual(env.ledger["violation_penalty"], 0.0)
            self.assertLessEqual(env.ledger["shortfall_kwh"], 0.5)

        env_ex = V2GEnv(seed=0, n_ev=10)
        run_episode(env_ex, ExactPerEVOracleMILP(env_ex.day, fleet=env_ex.fleet, grid=env_ex.grid))
        self.assertEqual(len(env_ex.history), 96)
        self.assertEqual(env_ex.ledger["violation_penalty"], 0.0)


if __name__ == "__main__":
    unittest.main()
