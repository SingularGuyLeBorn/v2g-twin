import unittest
import numpy as np

from v2g.problem.agc import track_day, track_day_hybrid_bess
from v2g.core.contracts import TrafficRequest
from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.grid import load_case33
from v2g.algorithms.mpc import MPCPolicy
from v2g.algorithms.policy import RuleBasedPolicy
from v2g.battery.soh import OnlineWaveformSohObserver
from v2g.traffic import endogenous_price_rebound, generate_traffic_fleet


class TestV3Layers(unittest.TestCase):
    def test_volt_var_improves_minimum_voltage(self):
        """验证：volt var improves minimum voltage。"""
        grid = load_case33(zone_buses=(6, 18, 30))
        r_no_q = grid.solve_multi({29: 150.0, 17: 80.0}, load_mult=0.60, pv_kw=0.0, volt_var=False)
        r_vv = grid.solve_multi({29: 150.0, 17: 80.0}, load_mult=0.60, pv_kw=0.0, volt_var=True)
        self.assertGreater(r_vv.v_min, r_no_q.v_min)

    def test_rerouting_and_endogenous_price(self):
        """验证：rerouting and endogenous price。"""
        req = TrafficRequest(n_ev=20, seed=0, zone_buses=(6, 18, 30))
        t3 = generate_traffic_fleet("T3", req)
        t3r = generate_traffic_fleet("T3_REROUTE", req)
        self.assertLessEqual(t3r.mean_wait_min, t3.mean_wait_min)
        p_reb = endogenous_price_rebound(np.array([0.65, 0.65]), np.array([0.0, 120.0]))
        self.assertGreater(p_reb[1], p_reb[0])

    def test_hybrid_bess_breaks_4s_agc_boundary(self):
        """验证：hybrid bess breaks 4s agc boundary。"""
        env = V2GEnv(seed=0, n_ev=20)
        run_episode(env, RuleBasedPolicy())
        base_agc = track_day(env.history, ramp_kw_per_s=20 * 4.0 / 900.0, seed=0)
        hyb_agc = track_day_hybrid_bess(env.history, ramp_kw_per_s=20 * 4.0 / 900.0, bess_power_kw=75.0, bess_kwh=25.0, seed=0)
        self.assertGreater(base_agc["normalized_rms"], 0.25)
        self.assertLess(hyb_agc["normalized_rms"], 0.05)

    def test_aligned_public_online_hi_and_robust_tube(self):
        """验证：aligned public online hi and robust tube。"""
        obs_hi = OnlineWaveformSohObserver(init_prior=0.95)
        env = V2GEnv(
            seed=0, n_ev=20, aligned_public=True, soh_observer=obs_hi,
            robust_tube=True, volt_var=True, endogenous_price=True,
            thermal=True, two_node_thermal=True, nonlinear_aging=True,
        )
        run_episode(env, MPCPolicy(env.day))
        self.assertAlmostEqual(env.ledger["shortfall_kwh"], 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
