"""LinDistFlow 与 AC 前推回代的对照测试。"""

import unittest

from v2g.grid import load_case33
from v2g.grid.ac import solve_ac


class TestACPowerFlow(unittest.TestCase):
    def test_base_case_converges_and_matches_linear(self):
        """验证：base case converges and matches linear。"""
        case = load_case33()
        ac = solve_ac(case, p_zone_kw=0.0, load_mult=0.5, pv_kw=0.0)
        self.assertTrue(ac.converged)
        self.assertLess(ac.max_voltage_error, 0.01)
        self.assertGreater(ac.v_pu.min(), 0.9)

    def test_ev_load_lowers_voltage(self):
        """验证：ev load lowers voltage。"""
        case = load_case33()
        base = solve_ac(case, p_zone_kw=0.0, load_mult=0.5, pv_kw=0.0)
        loaded = solve_ac(case, p_zone_kw=100.0, load_mult=0.5, pv_kw=0.0)
        self.assertLess(loaded.v_pu[case.zone_idx], base.v_pu[case.zone_idx])
        self.assertLess(loaded.max_voltage_error, 0.01)

    def test_pv_raises_voltage(self):
        """验证：pv raises voltage。"""
        case = load_case33()
        base = solve_ac(case, p_zone_kw=0.0, load_mult=0.5, pv_kw=0.0)
        with_pv = solve_ac(case, p_zone_kw=0.0, load_mult=0.5, pv_kw=50.0)
        self.assertGreater(with_pv.v_pu[case.zone_idx], base.v_pu[case.zone_idx])
        self.assertLess(with_pv.max_voltage_error, 0.01)


if __name__ == "__main__":
    unittest.main()
