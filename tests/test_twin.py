import unittest
import numpy as np

from v2g.flexibility.flex import flex_box
from v2g.core.model import AgingParams, BatteryParams, EVSpec
from v2g.battery.soh import OnlineWaveformSohObserver, SplitConformalCalibrator
from v2g.battery.twin import initial_states, step_true


class TestTwinV3(unittest.TestCase):
    def test_online_hi_and_conformal_calibrator(self):
        """验证：online hi and conformal calibrator。"""
        rng = np.random.RandomState(0)
        cal = SplitConformalCalibrator(alpha=0.10)
        q = cal.fit([0.95, 0.94, 0.93, 0.96, 0.92], [0.96, 0.93, 0.95, 0.95, 0.94])
        self.assertGreater(q, 0.01)
        obs = OnlineWaveformSohObserver(init_prior=0.95, calibrator=cal)
        ev = EVSpec(0, 18, 32, 64, 50.0, 0.95, 0.50, 0.75, 7.0, 4.0)
        st, tw = initial_states(ev, rng)
        h_est = obs.initial(st.h, rng)
        params = BatteryParams()
        aging = AgingParams()
        for _ in range(8):
            st, u_meas, p_dc, _, dmg, _ = step_true(ev, st, 7.0, params, aging, rng, thermal=True, two_node_thermal=True, nonlinear_aging=True)
            h_est = obs.update_online(0, h_est, p_dc, u_meas, tw.z_hat, tw.v_rc_hat, params)
        self.assertIn(0, obs.last_hi)
        self.assertGreater(obs.last_hi[0]["n_pts"], 5)
        self.assertGreater(st.t_core_c, st.temp_c)

    def test_conformal_and_robust_tube_tighten_lower_bound(self):
        """验证：conformal and robust tube tighten lower bound。"""
        ev = EVSpec(0, 18, 32, 64, 50.0, 0.95, 0.65, 0.75, 7.0, 4.0)
        p, a = BatteryParams(), AgingParams()
        box_base = flex_box(ev, 0.65, 0.95, 0.0, 58, p, a)
        box_rob = flex_box(ev, 0.65, 0.95, 0.0, 58, p, a, soh_margin=0.02, robust_tube=True, tube_margin_kwh=0.35)
        self.assertGreaterEqual(box_rob.lo_kw, box_base.lo_kw)
        self.assertLessEqual(box_rob.hi_kw, box_base.hi_kw + 1e-6)


if __name__ == "__main__":
    unittest.main()
