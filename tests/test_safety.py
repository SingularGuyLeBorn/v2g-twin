"""安全层投影测试。"""

import unittest

import numpy as np

from v2g.problem.safety import project_action


class TestSafetyLayer(unittest.TestCase):
    def test_feasible_action_unchanged(self):
        """验证：feasible action unchanged。"""
        base, up, dn = project_action(5.0, 2.0, 3.0, -2.0, 8.0)
        self.assertEqual((base, up, dn), (5.0, 2.0, 3.0))

    def test_base_clipped(self):
        """验证：base clipped。"""
        base, up, dn = project_action(100.0, 0.0, 0.0, -2.0, 8.0)
        self.assertEqual((base, up, dn), (8.0, 0.0, 0.0))

    def test_projection_is_idempotent(self):
        """验证：projection is idempotent。"""
        first = project_action(12.0, 20.0, 1.0, -2.0, 8.0)
        second = project_action(*first, -2.0, 8.0)
        for a, b in zip(first, second):
            self.assertAlmostEqual(a, b, places=12)

    def test_matches_brute_force_grid(self):
        """验证：matches brute force grid。"""
        rng = np.random.RandomState(0)
        for _ in range(30):
            lo, hi = sorted(rng.uniform(-10.0, 10.0, size=2))
            if hi - lo < 1e-6:
                continue
            request = rng.uniform(-15.0, 15.0, size=3)
            got = project_action(float(request[0]), float(request[1]), float(request[2]), lo, hi)
            grid = np.linspace(lo, hi, 4001)
            brute = min(
                (
                    (b - request[0]) ** 2
                    + (min(max(request[1], 0.0), max(0.0, b - lo)) - request[1]) ** 2
                    + (min(max(request[2], 0.0), max(0.0, hi - b)) - request[2]) ** 2,
                    b,
                )
                for b in grid
            )
            best = (
                (got[0] - request[0]) ** 2
                + (got[1] - request[1]) ** 2
                + (got[2] - request[2]) ** 2
            )
            self.assertLessEqual(best, brute[0] + 1e-6)
            self.assertGreaterEqual(got[1], 0.0)
            self.assertGreaterEqual(got[2], 0.0)
            self.assertLessEqual(got[1], got[0] - lo + 1e-9)
            self.assertLessEqual(got[2], hi - got[0] + 1e-9)

    def test_invalid_interval_raises(self):
        """验证：invalid interval raises。"""
        with self.assertRaises(ValueError):
            project_action(0.0, 0.0, 0.0, 5.0, 1.0)


if __name__ == "__main__":
    unittest.main()
