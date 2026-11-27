"""V5 Imp-26：物理极限求解与双端突破（ReserveMaxMILP + Reserve-Guided-TD3）单元测试。"""

import unittest

import numpy as np

from v2g.env import V2GEnv
from v2g.experiments import run_episode
from v2g.rl_algos import train_reserve_guided_td3
from v2g.solvers import (
    CausalAGCPredictor,
    CausalAGCReserveMaxMILPPolicy,
    ExactTrajectoryCeilingSolver,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
)


class TestV5Breakthrough(unittest.TestCase):
    def test_imp27a_dynamic_conformal_departure_shield(self):
        env_dyn = V2GEnv(
            seed=1,
            n_ev=20,
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.08,
        )
        run_episode(env_dyn, ReserveMaxMILPPolicy(env_dyn.day, horizon=10))
        self.assertAlmostEqual(env_dyn.ledger["shortfall_kwh"], 0.0, places=5)

    def test_imp27b_causal_agc_predictor_and_solver(self):
        pred = CausalAGCPredictor(order=4, ridge=1e-2)
        for k in range(20):
            pred.observe(0.6 * np.sin(2.0 * np.pi * k / 24.0))
        y_hat = pred.predict_one()
        y_true = 0.6 * np.sin(2.0 * np.pi * 20.0 / 24.0)
        self.assertLess(abs(y_hat - y_true), 0.05)

        env = V2GEnv(
            seed=0,
            n_ev=20,
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.08,
        )
        pol = CausalAGCReserveMaxMILPPolicy(env.day, horizon=10)
        run_episode(env, pol)
        self.assertAlmostEqual(env.ledger["shortfall_kwh"], 0.0, places=5)
        self.assertGreater(env.ledger["reward"], -250.0)

    def test_imp27b_reserve_guided_td3_agc_memory_smoke(self):
        env = V2GEnv(
            seed=0,
            reward_shaping=True,
            robust_tube=True,
            dynamic_tube=True,
            tube_window_steps=3,
            tube_margin_kwh=0.08,
        )
        pol, hist, summ = train_reserve_guided_td3(
            env,
            seed=0,
            train_seeds=(0,),
            val_seeds=(100,),
            n_demo_eps=2,
            offline_updates=12,
            max_episodes=4,
            hidden_dim=64,
            batch_size=32,
            use_agc_memory=True,
            device="cpu",
        )
        self.assertEqual(len(hist), 4)
        self.assertEqual(pol.name, "reserve_guided_td3_agc")
        self.assertIn("best_score", summ)
        run_episode(env, pol)
        self.assertTrue(np.isfinite(env.ledger["reward"]))
    def test_imp26a_reserve_max_milp(self):
        env_rm = V2GEnv(seed=0, n_ev=20)
        pol_rm = ReserveMaxMILPPolicy(env_rm.day, horizon=10)
        run_episode(env_rm, pol_rm)
        self.assertAlmostEqual(env_rm.ledger["shortfall_kwh"], 0.0, places=4)

        env_base = V2GEnv(seed=0, n_ev=20)
        run_episode(env_base, RollingMILPPolicy(env_base.day, horizon=8))
        # Imp-26a 在 seed=0 上应显著优于原 Rolling-MILP (H=8) 且保持零违约
        self.assertGreater(env_rm.ledger["reward"], env_base.ledger["reward"])

    def test_imp26_exact_trajectory_ceiling_solver(self):
        solver = ExactTrajectoryCeilingSolver(n_ev=20, n_passes=1, n_grid=3, step_stride=4)
        res = solver.solve(seed=0)
        self.assertAlmostEqual(res["shortfall_kwh"], 0.0, places=4)
        self.assertGreater(res["reward"], res["roll_h12_reward"])
        self.assertGreater(res["reward"], res["reserve_max_reward"])

    def test_imp26b_reserve_guided_td3_smoke(self):
        env = V2GEnv(seed=0, reward_shaping=True, robust_tube=True)
        pol, hist, summ = train_reserve_guided_td3(
            env,
            seed=0,
            train_seeds=(0,),
            val_seeds=(100,),
            n_demo_eps=2,
            offline_updates=12,
            max_episodes=4,
            hidden_dim=64,
            batch_size=32,
            device="cpu",
        )
        self.assertEqual(len(hist), 4)
        self.assertIn("best_score", summ)
        run_episode(env, pol)
        self.assertTrue(np.isfinite(env.ledger["reward"]))

    def test_imp28_real_public_pjm_and_urbanev_fixtures(self):
        import csv
        from pathlib import Path
        from v2g.agc import track_day, track_day_hybrid_bess
        from v2g.env import DayProfile, load_day

        root = Path(__file__).resolve().parent.parent
        case_path = root / "data" / "real_public_case_v5.csv"
        regd4s_path = root / "data" / "pjm_regd_4s.csv"
        self.assertTrue(case_path.exists())
        self.assertTrue(regd4s_path.exists())

        with open(case_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 96)
        agc_15m = np.array([float(r["pjm_regd_15m"]) for r in rows], dtype=float)
        pjm_rt = np.array([float(r["pjm_rt_cny_kwh"]) for r in rows], dtype=float)
        self.assertTrue(np.all(np.isfinite(agc_15m)))
        self.assertLessEqual(float(np.max(np.abs(agc_15m))), 1.0)

        base_pub = load_day(filename="day_public.csv")
        env = V2GEnv(seed=0, n_ev=20, robust_tube=True, dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.08)
        env.day = DayProfile(
            load_mult=base_pub.load_mult.copy(),
            pv_kw=base_pub.pv_kw.copy(),
            temp_c=base_pub.temp_c.copy(),
            price_buy=pjm_rt,
            price_sell=0.80 * pjm_rt,
            reserve_price=base_pub.reserve_price.copy(),
            agc=agc_15m,
        )
        run_episode(env, CausalAGCReserveMaxMILPPolicy(env.day, horizon=10))
        self.assertAlmostEqual(env.ledger["shortfall_kwh"], 0.0, places=4)

        pjm_4s = np.loadtxt(regd4s_path, comments="#", skiprows=1)
        self.assertEqual(len(pjm_4s), 21600)
        ramp_4s = sum(ev.ramp_kw_per_step for ev in env.fleet) / 900.0
        ev_tr = track_day(env.history, ramp_kw_per_s=ramp_4s, agc_signal=pjm_4s)
        bess_tr = track_day_hybrid_bess(
            env.history, ramp_kw_per_s=ramp_4s, bess_power_kw=75.0, bess_kwh=25.0, agc_signal=pjm_4s
        )
        self.assertLess(bess_tr["normalized_rms"], ev_tr["normalized_rms"] * 0.25)

    def test_imp31_wallclock_telemetry_and_anytime_fallback(self):
        from v2g.solvers import ScenarioTreeDROMILPPolicy, WallClockTimedPolicy

        # 1) 不限时 (deadline_ms=None) 与宽松 5000ms 约束均不破坏主策略，且真实记录每步毫秒耗时
        env_unlim = V2GEnv(seed=0, n_ev=10, robust_tube=True, dynamic_tube=True)
        pol_unlim = WallClockTimedPolicy(CausalAGCReserveMaxMILPPolicy(env_unlim.day, horizon=10), deadline_ms=None)
        run_episode(env_unlim, pol_unlim)
        s_unlim = pol_unlim.budget_summary()
        self.assertEqual(s_unlim["steps"], 96)
        self.assertGreater(s_unlim["max_ms"], 0.0)
        self.assertEqual(s_unlim["fallback_count"], 0)

        env_gen = V2GEnv(seed=0, n_ev=10, robust_tube=True, dynamic_tube=True)
        pol_gen = WallClockTimedPolicy(CausalAGCReserveMaxMILPPolicy(env_gen.day, horizon=10), deadline_ms=5000.0)
        run_episode(env_gen, pol_gen)
        s_gen = pol_gen.budget_summary()
        self.assertEqual(s_gen["fallback_count"], 0)
        self.assertAlmostEqual(env_gen.ledger["reward"], env_unlim.ledger["reward"], places=6)

        # 2) 重负载多场景树下施加紧边缘预算 6ms（部分步完成建树并缓存移位计划，超时步触发 shifted 退避）
        env_tight = V2GEnv(seed=0, n_ev=10, robust_tube=True, dynamic_tube=True)
        heavy_pol = ScenarioTreeDROMILPPolicy(env_tight.day, horizon=24, n_scenarios=24)
        pol_tight = WallClockTimedPolicy(heavy_pol, deadline_ms=6.0, fallback_mode="shifted")
        run_episode(env_tight, pol_tight)
        s_tight = pol_tight.budget_summary()
        self.assertGreater(s_tight["fallback_count"], 0)
        self.assertGreater(s_tight["shifted_hits"], 0)
        self.assertEqual(env_tight.ledger["violation_penalty"], 0.0)
        self.assertAlmostEqual(env_tight.ledger["shortfall_kwh"], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
