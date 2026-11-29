"""实验编排的冒烟测试。"""

import math
import unittest

from v2g.experiments import (
    cvar,
    run_cem_case,
    run_mpc_case,
    run_rule_case,
    sweep_sensitivity,
)


class TestExperiments(unittest.TestCase):
    def test_rule_case_smoke(self):
        """验证：rule case smoke。"""
        row = run_rule_case(seed=0, n_ev=4)
        self.assertEqual(row["steps"], 96)
        self.assertTrue(math.isfinite(row["reward"]))
        self.assertGreaterEqual(row["runtime_s"], 0.0)

    def test_cem_case_smoke(self):
        """验证：cem case smoke。"""
        row = run_cem_case(seed=0, n_ev=4, generations=1, population=2)
        self.assertEqual(row["steps"], 96)
        self.assertTrue(math.isfinite(row["reward"]))
        self.assertGreaterEqual(row["train_s"], 0.0)

    def test_rule_flags_are_reported(self):
        """验证：rule flags are reported。"""
        row = run_rule_case(seed=0, n_ev=4, health_envelope=False,
                            aging_price="linear")
        self.assertFalse(row["health_envelope"])
        self.assertEqual(row["aging_price"], "linear")

    def test_mpc_case_smoke(self):
        """验证：mpc case smoke。"""
        row = run_mpc_case(seed=0, n_ev=4)
        self.assertEqual(row["steps"], 96)
        self.assertEqual(row["policy"], "mpc")
        self.assertLess(abs(row["shortfall_kwh"]), 0.05)

    def test_cvar_tail(self):
        """验证：cvar tail。"""
        self.assertAlmostEqual(cvar([-10.0, -5.0, 0.0, 5.0], alpha=0.25), -10.0)
        self.assertAlmostEqual(cvar([-10.0, -5.0, 0.0, 5.0], alpha=0.5), -7.5)

    def test_sensitivity_grid_shape(self):
        """验证：sensitivity grid shape。"""
        rows = sweep_sensitivity(
            seed=0,
            n_ev=4,
            v_loss_mults=(1.0, 2.0),
            price_mults=(1.0,),
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["v_loss_mult"] for r in rows}, {1.0, 2.0})
        for row in rows:
            self.assertEqual(row["steps"], 96)
            self.assertTrue(math.isfinite(row["reward"]))


if __name__ == "__main__":
    unittest.main()
