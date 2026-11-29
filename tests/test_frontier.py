"""前沿扩展单元测试。"""

import unittest

import numpy as np

from v2g.algorithms.distributed import AsyncGossipADMMPolicy
from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.grid import load_case33
from v2g.grid.ac import solve_ac_multi
from v2g.battery.mamba_soh import ContinualTTAMambaObserver
from v2g.algorithms.market import TwoStageElectricityMarket
from v2g.algorithms.rl import train_gnn_mappo, train_guided_td3_iql
from v2g.battery.soh import AdaptiveConformalCalibrator
from v2g.algorithms.solvers import SOCPRollingMILPPolicy
from v2g.traffic import apply_early_unplug_shocks
from v2g.algorithms.market import solve_stackelberg_pricing


class TestV4Frontier(unittest.TestCase):
    def test_aci_and_continual_tta(self):
        """验证：aci and continual tta。"""
        cal = AdaptiveConformalCalibrator(alpha_target=0.10, gamma_aci=0.08, init_q_hat=0.01)
        # 连续未覆盖应抬高 q_hat，连续良好覆盖应适度回落
        q0 = cal.q_hat
        for _ in range(10):
            info = cal.update(0.90, 0.85)
        self.assertGreater(info["q_hat"], q0)
        q_high = info["q_hat"]
        for _ in range(30):
            info2 = cal.update(0.90, 0.899)
        self.assertLess(info2["q_hat"], q_high)

        obs = ContinualTTAMambaObserver(device="cpu")
        seq_f = np.random.RandomState(0).randn(16, 16)
        seq_c = np.arange(16, dtype=float)
        out = obs.adapt_step(seq_f, seq_c, target_soh=0.92, n_inner=1)
        self.assertTrue(np.isfinite(out["h_pred"]))
        self.assertGreater(out["q_hat"], 0.0)

    def test_socp_opf_and_policy(self):
        """验证：socp opf and policy。"""
        grid = load_case33(zone_buses=(6, 18, 30))
        res = grid.solve_socp_multi(p_by_bus={5: 40.0, 17: 40.0, 29: 40.0}, load_mult=0.55, pv_kw=30.0)
        self.assertTrue(res.feasible)
        self.assertTrue(res.converged)
        self.assertLess(res.cone_gap_max, 1e-5)
        self.assertGreater(res.p_loss_kw, 0.0)

        q_inj = {b - 1: q for b, q in res.q_ev_kvar.items()}
        ac = solve_ac_multi(grid, p_by_bus={5: 40.0, 17: 40.0, 29: 40.0}, load_mult=0.55, pv_kw=30.0, q_by_bus=q_inj)
        self.assertTrue(ac.converged)
        self.assertLess(float(np.max(np.abs(ac.v_pu - res.v_pu))), 0.002)

        env = V2GEnv(seed=0, zone_buses=(6, 18, 30), volt_var=True, robust_tube=True)
        pol = SOCPRollingMILPPolicy(env.day, grid=env.grid, zone_buses=(6, 18, 30), horizon=8)
        run_episode(env, pol)
        self.assertAlmostEqual(env.ledger["shortfall_kwh"], 0.0, places=4)
        self.assertGreaterEqual(min(h["v_min"] for h in env.history), 0.94 - 1e-4)

    def test_guided_td3_smoke(self):
        """验证：guided td3 smoke。"""
        env = V2GEnv(seed=0, reward_shaping=True, robust_tube=True)
        pol, hist, summ = train_guided_td3_iql(
            env, seed=0, train_seeds=(0,), val_seeds=(100,),
            n_demo_eps=2, offline_updates=12, max_episodes=4,
            hidden_dim=64, batch_size=32, device="cpu",
        )
        self.assertEqual(len(hist), 4)
        self.assertIn("best_score", summ)
        run_episode(env, pol)
        self.assertTrue(np.isfinite(env.ledger["reward"]))

    def test_async_gossip_and_gnn_reconfig(self):
        """验证：async gossip and gnn reconfig。"""
        env = V2GEnv(seed=0, zone_buses=(6, 18, 30), volt_var=True)
        pol = AsyncGossipADMMPolicy(env.day, zone_buses=(6, 18, 30), drop_prob=0.25, max_delay=2, seed=1)
        run_episode(env, pol)
        self.assertTrue(np.isfinite(env.ledger["reward"]))
        self.assertGreater(pol.msg_sent, 0)

        reconf = env.grid.reconfigure_tie(open_edge=(11, 12), close_edge=(22, 12))
        self.assertEqual(len(reconf.branches), 32)
        ac_r = solve_ac_multi(reconf, p_by_bus={5: 40.0, 17: 40.0, 29: 40.0})
        self.assertTrue(ac_r.converged)

        gnn_pol, gnn_hist = train_gnn_mappo(env, zone_buses=(6, 18, 30), episodes=4, seed=0, device="cpu")
        self.assertEqual(len(gnn_hist), 4)
        o0 = env.reset(seed=0)
        act_topo = gnn_pol.act_with_topology
        assert act_topo is not None
        a0 = act_topo(o0, use_reconf=True)
        self.assertTrue(np.isfinite(a0.base_kw))

    def test_stackelberg_and_market(self):
        """验证：stackelberg and market。"""
        env = V2GEnv(seed=0, zone_buses=(6, 18, 30))
        shocked, n_early = apply_early_unplug_shocks(env.fleet, early_leave_prob=0.5, seed=0)
        self.assertGreater(n_early, 0)
        self.assertEqual(len(shocked), len(env.fleet))

        eq = solve_stackelberg_pricing(env.day, n_ev=20, seed=0, n_candidates=4)
        self.assertGreaterEqual(eq["stackelberg_equilibrium"]["leader_objective"],
                                eq["baseline_flat_tariff"]["leader_objective"] - 1e-6)

        from v2g.algorithms.policy import RuleBasedPolicy
        run_episode(env, RuleBasedPolicy())
        p_fc = np.array([h["p_total_kw"] for h in env.history])
        r_up = np.array([h["up_kw"] for h in env.history])
        r_dn = np.array([h["dn_kw"] for h in env.history])
        sigma = np.full(len(p_fc), 12.0)

        mkt = TwoStageElectricityMarket()
        bid0 = mkt.build_da_bid(p_fc, r_up, r_dn, sigma, risk_kappa=0.0)
        bid_hedged = mkt.build_da_bid(p_fc, r_up, r_dn, sigma, risk_kappa=1.0)
        self.assertLessEqual(float(np.mean(bid_hedged.r_up_kw)), float(np.mean(bid0.r_up_kw)) + 1e-9)

        env_real = V2GEnv(seed=5, zone_buses=(6, 18, 30))
        run_episode(env_real, RuleBasedPolicy())
        st0 = mkt.settle(env_real, bid0)
        st1 = mkt.settle(env_real, bid_hedged)
        self.assertLessEqual(st1.reserve_clawback, st0.reserve_clawback + 1e-6)


if __name__ == "__main__":
    unittest.main()
