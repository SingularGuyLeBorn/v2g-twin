"""全年（365 天）健康感知车–算–网三尺度耦合闭环系统集成测试。"""

import unittest
from pathlib import Path
import numpy as np

from v2g.annual import (
    AdaptiveRobustPolicy,
    AnnualCoupledEnvConfig,
    AnnualCoupledZEAEnv,
    CVaRSACTrainConfig,
    CentralizedCVaRSACAgent,
    DayAheadEnvelopeConfig,
    DistributedGNNMAPPOAgent,
    GNNMAPPOTrainConfig,
    GridAwareMPCPolicy,
    KFRollingPolicy,
    NetworkCoupledMPCPolicy,
    NetworkEATrainConfig,
    NetworkPPOTrainConfig,
    NetworkTD3TrainConfig,
    OpenLoopStaticPolicy,
    StochasticDispatchPolicy,
    evaluate_multi_day_closed_loop,
    load_annual_dataset,
    synthesize_day_ahead_envelope,
    train_centralized_cvar_sac,
    train_distributed_gnn_mappo,
    train_network_ea_policy,
    train_network_ppo,
    train_network_td3,
)
from v2g.core.paths import DATA_DIR


class TestAnnualCoupledPipeline(unittest.TestCase):
    """覆盖数据溯源、日前 CVaR-PSO、多日连续 SOH 退化、AC 审计、全部基准与 RL 冒烟测试。"""

    def test_dataset_365d_provenance_and_shapes(self):
        ds = load_annual_dataset(n_zones=10)
        self.assertEqual(ds.n_days, 365)
        self.assertEqual(ds.n_slots, 24)
        self.assertEqual(ds.n_zones, 10)
        self.assertEqual(int(ds.is_native_urbanev_day.sum()), 181)
        self.assertEqual(int((~ds.is_native_urbanev_day).sum()), 184)

    def test_day_ahead_pso_and_fast_envelope(self):
        ds = load_annual_dataset(n_zones=10)
        env = AnnualCoupledZEAEnv(ds)
        env_fast = synthesize_day_ahead_envelope(
            ds, 10, env.feeder, env.soh_observed, DayAheadEnvelopeConfig(use_pso_search=False)
        )
        env_pso = synthesize_day_ahead_envelope(
            ds,
            10,
            env.feeder,
            env.soh_observed,
            DayAheadEnvelopeConfig(use_pso_search=True, pso_swarm_size=6, pso_iterations=4, scenario_batch_size=8),
        )
        self.assertEqual(env_fast.p_ref_ch.shape, (24, 10))
        self.assertEqual(env_pso.p_ref_ch.shape, (24, 10))
        self.assertGreaterEqual(env_fast.feeder_feasible_rate, 0.85)
        self.assertGreaterEqual(env_pso.feeder_feasible_rate, 0.85)

    def test_multiday_soh_propagation_and_ac_audit(self):
        ds = load_annual_dataset(n_zones=10)
        env = AnnualCoupledZEAEnv(ds, AnnualCoupledEnvConfig(audit_ac_power_flow=True, use_safety_shield=True))
        soh_start = float(env.soh_true.mean())
        res = evaluate_multi_day_closed_loop(env, KFRollingPolicy(), days=[10, 11, 290], reset_health_before=False)
        soh_end = float(env.soh_true.mean())
        self.assertLess(soh_end, soh_start)  # 跨日 SOH 必须严格单调递减
        self.assertGreater(res["summary"]["cum_soh_cycle_pt"], 0.0)
        self.assertGreater(res["summary"]["cum_soh_cal_pt"], 0.0)
        self.assertLess(res["summary"]["ac_max_voltage_diff"], 0.02)

    def test_all_benchmarks_and_rl_smoke(self):
        ds = load_annual_dataset(n_zones=6)
        env = AnnualCoupledZEAEnv(ds, AnnualCoupledEnvConfig(use_safety_shield=True))
        for pol in (
            OpenLoopStaticPolicy(),
            KFRollingPolicy(),
            StochasticDispatchPolicy(),
            AdaptiveRobustPolicy(),
            GridAwareMPCPolicy(horizon_slots=2),
        ):
            res = evaluate_multi_day_closed_loop(env, pol, days=[15, 280], seed=0)
            self.assertTrue(np.isfinite(res["summary"]["mean_daily_cost"]))

        # 集中式 CVaR-SAC 与分布式 GNN-MAPPO 端到端冒烟训练与评估
        safe_agent = train_centralized_cvar_sac(
            env,
            train_days=[10, 11, 100, 200, 290],
            cfg=CVaRSACTrainConfig(n_episodes=6, bc_warm_steps=10, batch_size=32, seed=0, show_progress=False),
        )
        res_rl = evaluate_multi_day_closed_loop(env, safe_agent, days=[15, 280], seed=0)
        self.assertTrue(np.isfinite(res_rl["summary"]["mean_daily_cost"]))

        marl_agent = train_distributed_gnn_mappo(
            env,
            train_days=[10, 11, 100, 200, 290],
            cfg=GNNMAPPOTrainConfig(n_updates=3, episodes_per_update=2, bc_warm_steps=10, seed=0, show_progress=False),
        )
        res_marl = evaluate_multi_day_closed_loop(env, marl_agent, days=[15, 280], seed=0)
        self.assertTrue(np.isfinite(res_marl["summary"]["mean_daily_cost"]))

    def test_cached_checkpoints_load_and_infer(self):
        """验证重构后的控制器类可无缝加载已有 GPU 训练检查点并完成确定性推理。"""
        ckpt_dir = Path(DATA_DIR).parent / "results" / "energy_paper" / "checkpoints"
        safe_ckpt = ckpt_dir / "safe_rl_z10_seed0.pt"
        marl_ckpt = ckpt_dir / "gnn_mappo_z10_seed0.pt"
        if not (safe_ckpt.exists() and marl_ckpt.exists()):
            self.skipTest("尚未生成缓存的 GPU 检查点文件")

        ds = load_annual_dataset(n_zones=10)
        env = AnnualCoupledZEAEnv(ds, AnnualCoupledEnvConfig(use_safety_shield=True))
        safe_agent = CentralizedCVaRSACAgent.load(str(safe_ckpt))
        marl_agent = DistributedGNNMAPPOAgent.load(str(marl_ckpt))

        r_safe = evaluate_multi_day_closed_loop(env, safe_agent, days=[78], seed=42)
        r_marl = evaluate_multi_day_closed_loop(env, marl_agent, days=[78], seed=42)
        self.assertEqual(r_safe["summary"]["feeder_viol_pct"], 0.0)
        self.assertEqual(r_marl["summary"]["feeder_viol_pct"], 0.0)
        self.assertTrue(np.isfinite(r_safe["summary"]["mean_daily_cost"]))
        self.assertTrue(np.isfinite(r_marl["summary"]["mean_daily_cost"]))

    def test_network_three_family_solvers_smoke(self):
        """验证全网联立 Net-MPC、全网进化 PSO/DE/CMA-ES 与全网 TD3/PPO 在多区 33 节点网络上冒烟通过。"""
        ds = load_annual_dataset(n_zones=6)
        env = AnnualCoupledZEAEnv(ds, AnnualCoupledEnvConfig(use_safety_shield=True))

        # 1. 全网联立 Net-MPC
        r_net_mpc = evaluate_multi_day_closed_loop(env, NetworkCoupledMPCPolicy(horizon_slots=2), days=[15, 280], seed=0)
        self.assertEqual(r_net_mpc["summary"]["feeder_viol_pct"], 0.0)
        self.assertTrue(np.isfinite(r_net_mpc["summary"]["mean_daily_cost"]))

        # 2. 全网进化策略 PSO / DE / CMA-ES
        for ea_method in ("PSO", "DE", "CMA-ES"):
            ea_pol = train_network_ea_policy(
                env,
                train_days=[10, 100, 200, 290],
                cfg=NetworkEATrainConfig(method=ea_method, pop_size=6, n_generations=2, eval_days_per_cand=2, seed=0, show_progress=False),
            )
            r_ea = evaluate_multi_day_closed_loop(env, ea_pol, days=[15], seed=0)
            self.assertEqual(r_ea["summary"]["feeder_viol_pct"], 0.0)
            self.assertTrue(np.isfinite(r_ea["summary"]["mean_daily_cost"]))

        # 3. 全网集中式 TD3 与 PPO
        td3_pol = train_network_td3(
            env,
            train_days=[10, 100, 200, 290],
            cfg=NetworkTD3TrainConfig(n_episodes=4, bc_warm_steps=10, batch_size=32, seed=0, show_progress=False),
        )
        r_td3 = evaluate_multi_day_closed_loop(env, td3_pol, days=[15], seed=0)
        self.assertTrue(np.isfinite(r_td3["summary"]["mean_daily_cost"]))

        ppo_pol = train_network_ppo(
            env,
            train_days=[10, 100, 200, 290],
            cfg=NetworkPPOTrainConfig(n_updates=2, episodes_per_update=2, bc_warm_steps=10, critic_warm_steps=10, seed=0, show_progress=False),
        )
        r_ppo = evaluate_multi_day_closed_loop(env, ppo_pol, days=[15], seed=0)
        self.assertTrue(np.isfinite(r_ppo["summary"]["mean_daily_cost"]))


if __name__ == "__main__":
    unittest.main()
