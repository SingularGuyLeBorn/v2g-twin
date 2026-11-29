"""物理极限求解与双端突破（ReserveMaxMILP + Reserve-Guided-TD3）单元测试。"""

import unittest

import numpy as np

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.algorithms.rl import train_reserve_guided_td3
from v2g.algorithms.solvers import (
    CausalAGCPredictor,
    CausalAGCReserveMaxMILPPolicy,
    ExactTrajectoryCeilingSolver,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
)


class TestV5Breakthrough(unittest.TestCase):
    def test_dynamic_conformal_departure_shield(self):
        """验证：dynamic conformal departure shield。"""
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

    def test_causal_agc_predictor_and_solver(self):
        """验证：causal agc predictor and solver。"""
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

    def test_reserve_guided_td3_agc_memory_smoke(self):
        """验证：reserve guided td3 agc memory smoke。"""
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
    def test_reserve_max_milp(self):
        """验证：reserve max milp。"""
        env_rm = V2GEnv(seed=0, n_ev=20)
        pol_rm = ReserveMaxMILPPolicy(env_rm.day, horizon=10)
        run_episode(env_rm, pol_rm)
        self.assertAlmostEqual(env_rm.ledger["shortfall_kwh"], 0.0, places=4)

        env_base = V2GEnv(seed=0, n_ev=20)
        run_episode(env_base, RollingMILPPolicy(env_base.day, horizon=8))
        # 在 seed=0 上应显著优于原 Rolling-MILP (H=8) 且保持零违约
        self.assertGreater(env_rm.ledger["reward"], env_base.ledger["reward"])

    def test_exact_trajectory_ceiling_solver(self):
        """验证：exact trajectory ceiling solver。"""
        solver = ExactTrajectoryCeilingSolver(n_ev=20, n_passes=1, n_grid=3, step_stride=4)
        res = solver.solve(seed=0)
        self.assertAlmostEqual(res["shortfall_kwh"], 0.0, places=4)
        self.assertGreater(res["reward"], res["roll_h12_reward"])
        self.assertGreater(res["reward"], res["reserve_max_reward"])

    def test_reserve_guided_td3_smoke(self):
        """验证：reserve guided td3 smoke。"""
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

    def test_real_public_pjm_and_urbanev_fixtures(self):
        """验证：real public pjm and urbanev fixtures。"""
        import csv
        from pathlib import Path
        from v2g.problem.agc import track_day, track_day_hybrid_bess
        from v2g.problem.env import DayProfile, load_day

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

    def test_wallclock_telemetry_and_anytime_fallback(self):
        """验证：wallclock telemetry and anytime fallback。"""
        from v2g.algorithms.solvers import ScenarioTreeDROMILPPolicy, WallClockTimedPolicy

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

    def test_ramp_constrained_bid_and_pjm_settlement(self):
        """验证：ramp constrained bid and pjm settlement。"""
        from pathlib import Path

        regd4s_path = Path(__file__).resolve().parent.parent / "data" / "pjm_regd_4s.csv"
        pjm_4s = np.loadtxt(regd4s_path, comments="#", skiprows=1)

        # 1) 不限斜坡申报 + 纯 EV 裸跑 4 s 绩效清算：过度申报导致跟踪失准触发 PJM 倒扣 (perf < 0.75)
        env_uncapped = V2GEnv(
            seed=0, n_ev=20, robust_tube=True, dynamic_tube=True,
            ramp_constrained_reserve=False, agc_perf_settlement=True,
            agc_4s_signal=pjm_4s, bess_power_kw=0.0, bess_kwh=0.0,
        )
        run_episode(env_uncapped, CausalAGCReserveMaxMILPPolicy(env_uncapped.day, horizon=10))
        res_steps_uncapped = [h for h in env_uncapped.history if h["up_kw"] + h["dn_kw"] > 1e-6]
        self.assertGreater(len(res_steps_uncapped), 0)
        mean_perf_uncapped = float(np.mean([h["perf_score"] for h in res_steps_uncapped]))
        self.assertLess(mean_perf_uncapped, 0.75)
        self.assertGreater(env_uncapped.ledger["reserve_clawback"], 0.0)
        self.assertLess(env_uncapped.ledger["reserve_revenue"], 0.0)

        # 2) 斜坡带宽约束申报（Pure EV + 60s 调节带宽截断）：守住 0.75 门槛拿正补贴而非倒扣
        env_capped = V2GEnv(
            seed=0, n_ev=20, robust_tube=True, dynamic_tube=True,
            ramp_constrained_reserve=True, reg_window_s=60.0, agc_perf_settlement=True,
            agc_4s_signal=pjm_4s, bess_power_kw=0.0, bess_kwh=0.0,
        )
        bw_cap = env_capped.fleet_max_reserve_bw_kw()
        pol_capped = CausalAGCReserveMaxMILPPolicy(env_capped.day, horizon=10, max_reserve_bw_kw=bw_cap)
        run_episode(env_capped, pol_capped)
        res_steps_capped = [h for h in env_capped.history if h["up_kw"] + h["dn_kw"] > 1e-6]
        self.assertGreater(len(res_steps_capped), 0)
        for h in res_steps_capped:
            self.assertLessEqual(h["up_kw"], bw_cap + 1e-6)
            self.assertLessEqual(h["dn_kw"], bw_cap + 1e-6)
        mean_perf_capped = float(np.mean([h["perf_score"] for h in res_steps_capped]))
        self.assertGreaterEqual(mean_perf_capped, 0.75)
        self.assertGreater(env_capped.ledger["reserve_revenue"], env_uncapped.ledger["reserve_revenue"])

        # 3) 混储 EV+BESS 联合清算：解锁全额 EV 备用且 4 s 绩效接近 1.0，零倒扣
        env_bess = V2GEnv(
            seed=0, n_ev=20, robust_tube=True, dynamic_tube=True,
            ramp_constrained_reserve=True, reg_window_s=60.0, agc_perf_settlement=True,
            agc_4s_signal=pjm_4s, bess_power_kw=75.0, bess_kwh=25.0,
        )
        bw_bess = env_bess.fleet_max_reserve_bw_kw()
        run_episode(env_bess, CausalAGCReserveMaxMILPPolicy(env_bess.day, horizon=10, max_reserve_bw_kw=bw_bess))
        res_steps_bess = [h for h in env_bess.history if h["up_kw"] + h["dn_kw"] > 1e-6]
        mean_perf_bess = float(np.mean([h["perf_score"] for h in res_steps_bess]))
        self.assertGreater(mean_perf_bess, 0.90)
        self.assertEqual(env_bess.ledger["reserve_clawback"], 0.0)
        self.assertGreater(env_bess.ledger["reserve_revenue"], env_capped.ledger["reserve_revenue"])

    def test_opd_privileged_distillation_and_edge_latency(self):
        """验证：opd privileged distillation and edge latency。"""
        from v2g.algorithms.rl import train_opd_student
        from v2g.algorithms.solvers import WallClockTimedPolicy

        env = V2GEnv(
            seed=0, n_ev=20,
            dynamic_battery_twin=True,
            cell_heterogeneity=True, aging_cv=0.25, aging_proc_cv=0.12,
            obs_delay_steps=2, act_delay_steps=1,
            robust_tube=True, dynamic_tube=True, tube_window_steps=3, tube_margin_kwh=0.08,
        )
        # privileged_observation 应与延迟态不同（至少在有车辆充能后）
        env.reset(seed=0)
        for _ in range(12):
            env.step(CausalAGCReserveMaxMILPPolicy(env.day, horizon=6).act(env._observation()))
        ro_stu = env._observation()
        ro_priv = env.privileged_observation()
        self.assertEqual(ro_stu.shape, (22,))
        self.assertEqual(ro_priv.shape, (22,))

        pol_opd, hist_opd, summ_opd = train_opd_student(
            env, seed=0, train_seeds=(0, 1), val_seeds=(100,),
            n_warmup_eps=2, warmup_updates=20, max_episodes=4, updates_per_ep=10,
            use_agc_memory=True, use_privileged_teacher=True, teacher_horizon=10,
            device="cpu",
        )
        self.assertEqual(len(hist_opd), 4)
        self.assertIn("best_score", summ_opd)

        timed_student = WallClockTimedPolicy(pol_opd, deadline_ms=2.0)
        run_episode(env, timed_student)
        bs = timed_student.budget_summary()
        self.assertTrue(np.isfinite(env.ledger["reward"]))
        self.assertEqual(bs["fallback_count"], 0)
        self.assertLess(bs["mean_ms"], 1.0)


if __name__ == "__main__":
    unittest.main()
