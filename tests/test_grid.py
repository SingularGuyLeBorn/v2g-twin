"""LinDistFlow 与并网可行区间的手算例。"""

import unittest

from v2g.grid import Branch, Case33, load_case33


class TestLinDistFlow(unittest.TestCase):
    def test_two_bus_drop(self):
        """验证：two bus drop。"""
        branch = Branch(1, 2, r_pu=0.1, x_pu=0.05, rate_mva=10.0)
        grid = Case33([0.0, 1000.0], [0.0, 0.0], [branch], zone_bus=2)
        res = grid.solve(p_zone_kw=0.0, load_mult=1.0, pv_kw=0.0)
        # 1000 kW = 0.1 p.u.；v2² = 1 - 2 * 0.1 * 0.1 = 0.98
        self.assertAlmostEqual(res.v_pu[1] ** 2, 0.98, places=8)
        self.assertAlmostEqual(res.p_branch_kw[0], 1000.0, places=6)

    def test_reverse_flow(self):
        """验证：reverse flow。"""
        branch = Branch(1, 2, r_pu=0.1, x_pu=0.05, rate_mva=10.0)
        grid = Case33([0.0, 100.0], [0.0, 0.0], [branch], zone_bus=2)
        res = grid.solve(p_zone_kw=-400.0, load_mult=1.0, pv_kw=0.0)
        # 净注入 -300 kW = -0.03 p.u.；v2² = 1 - 2 * 0.1 * (-0.03) = 1.006
        self.assertAlmostEqual(res.v_pu[1] ** 2, 1.006, places=8)

    def test_case33_base_feasible(self):
        """验证：case33 base feasible。"""
        grid = load_case33()
        res = grid.solve(p_zone_kw=0.0, load_mult=0.5, pv_kw=0.0)
        self.assertTrue(res.feasible)
        self.assertGreater(res.v_min, 0.90)

    def test_interval_contains_zero(self):
        """验证：interval contains zero。"""
        grid = load_case33()
        lo, hi = grid.feasible_interval(load_mult=0.5, pv_kw=0.0)
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_full_load_infeasible(self):
        """验证：full load infeasible。"""
        grid = load_case33()
        res = grid.solve(p_zone_kw=0.0, load_mult=1.0, pv_kw=0.0)
        self.assertFalse(res.feasible)

    def test_zone_injection_lowers_voltage(self):
        """验证：zone injection lowers voltage。"""
        grid = load_case33()
        base = grid.solve(p_zone_kw=0.0, load_mult=0.5, pv_kw=0.0)
        loaded = grid.solve(p_zone_kw=100.0, load_mult=0.5, pv_kw=0.0)
        self.assertLess(loaded.v_pu[grid.zone_idx], base.v_pu[grid.zone_idx])

    def test_data_shapes(self):
        """验证：data shapes。"""
        grid = load_case33()
        self.assertEqual(grid.n_bus, 33)
        self.assertEqual(len(grid.branches), 32)


if __name__ == "__main__":
    unittest.main()
