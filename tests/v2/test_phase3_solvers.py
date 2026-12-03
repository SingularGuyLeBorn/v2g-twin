"""Phase 3 集成与全家族算法验证测试（规则 / MPC / MILP / EA / RL / OPD / 分布式 / 运行时）。"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from v2g_v2.problem.battery import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    EVBatteryUnitSpec,
    make_default_ev_fleet,
)
from v2g_v2.problem.dispatch import (
    AnnualCoupledDispatchEnv,
    ConstraintSpec,
    ProblemSpec,
    SingleStationDispatchEnv,
    build_reinforced_ieee33_spec,
    build_scaled_zea_configs,
    load_annual_dataset,
    make_annual_case_spec,
)
from v2g_v2.problem.flexibility import FlexSpec
from v2g_v2.runtime import (
    build_benchmark_rows,
    compute_paired_wilcoxon_block_ci,
    evaluate_annual_closed_loop,
    evaluate_single_station_closed_loop,
    verify_same_problem_spec,
)
from v2g_v2.solvers.dispatch import (
    GLOBAL_POLICY_REGISTRY,
    AdaptiveRobustPolicy,
    AnnualOracleMILPPolicy,
    AnnualRollingMILPPolicy,
    AsyncGossipADMMPolicy,
    CausalAGCReserveMaxMILPPolicy,
    DistributedADMMPolicy,
    ExactDistFlowMILPPolicy,
    ExactTrajectoryCeilingSolver,
    GridAwareMPCPolicy,
    KFRollingPolicy,
    NetworkCoupledMPCPolicy,
    OpenLoopStaticPolicy,
    OracleMILPPolicy,
    ParametricCausalPolicy,
    ReserveMaxMILPPolicy,
    RollingMILPPolicy,
    ScenarioTreeStochMILPPolicy,
    SingleStationMPCPolicy,
    SingleStationRulePolicy,
    SingleStationStochasticPlanner,
    StandardMILPPolicy,
    StochasticDispatchPolicy,
    UnifiedReplayBuffer,
    WallClockTimedPolicy,
    tanh_squashed_gaussian_sample_and_logp,
    tanh_squashed_log_prob_at,
    train_annual_cvar_sac,
    train_annual_gnn_mappo,
    train_annual_opd_student,
    train_annual_ppo,
    train_annual_td3,
    train_network_ea,
    train_station_cvar_sac,
    train_station_discrete_quantile_rl,
    train_station_ea,
    train_station_nsga,
    train_station_opd_student,
    train_station_ppo_variant,
    train_station_td3_or_ddpg,
)
from v2g_v2.solvers.estimation import (
    AggregateFleetBatteryObserver,
    EKFVoltageObserver,
    ZEAKalmanBeliefFilter,
)
from v2g_v2.solvers.flexibility import (
    AggregateFleetFlexSolver,
    TwoStageZEASafetyShield,
    aggregate_ev_boxes,
    compute_ev_flex_box,
    project_action_joint_reserve,
    synthesize_day_ahead_envelope,
)
from v2g_v2.solvers.network import LinDistFlowSolver, solve_ac_multi


class TestPhase3Solvers(unittest.TestCase):
    """验证 Phase 3 全家族迁移与无偏训练/评测底座。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_annual_dataset()
        cls.zeas = build_scaled_zea_configs(10)
        cls.feeder = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in cls.zeas])
        cls.solver = LinDistFlowSolver(cls.feeder)

    def _make_annual_env(self, case: str = "B", seed: int = 0) -> AnnualCoupledDispatchEnv:
        spec = make_annual_case_spec(case=case, n_zones=10, seed=seed)
        return AnnualCoupledDispatchEnv(
            dataset=self.dataset,
            spec=spec,
            feeder=self.feeder,
            feeder_solver=self.solver,
            battery_observer=AggregateFleetBatteryObserver(n_zones=10),
            flex_solver=AggregateFleetFlexSolver(zeas=self.zeas),
            envelope_fn=synthesize_day_ahead_envelope,
            belief_filter=ZEAKalmanBeliefFilter(n_zones=10),
            shield=TwoStageZEASafetyShield(zeas=self.zeas, feeder=self.feeder),
            zeas=self.zeas,
        )

    def _make_station_env(self, seed: int = 0) -> SingleStationDispatchEnv:
        spec = ProblemSpec(timebase="15min", fidelity="per_ev", horizon_days=1, n_zones=1, seed=seed)
        e_spec, a_spec, f_spec = BatteryElectricalSpec(), BatteryAgingSpec(), FlexSpec()

        def _flex_fn(units: list[EVBatteryUnitSpec], est, step_idx: int, dt_hours: float):
            boxes = [
                compute_ev_flex_box(u, float(est.soc_est[i]), float(est.soh_est[i]), 0.0, step_idx, e_spec, a_spec, f_spec, dt_hours=dt_hours)
                for i, u in enumerate(units)
            ]
            agg = aggregate_ev_boxes(boxes)
            c_deg = float(np.mean([b.c_deg for b in agg.boxes])) if agg.boxes else 0.25
            return agg.lo_kw, agg.hi_kw, c_deg

        units = make_default_ev_fleet()
        return SingleStationDispatchEnv(
            spec=spec, feeder=self.feeder, feeder_solver=self.solver,
            battery_observer=EKFVoltageObserver(units),
            flex_fn=_flex_fn, reserve_projector=project_action_joint_reserve, units=units,
        )

    def test_registry_and_spec_fairness_gate(self) -> None:
        """策略注册表完整覆盖且公平性门禁阻止跨 ProblemSpec 混比。"""
        annual_names = GLOBAL_POLICY_REGISTRY.list_names("annual", include_privileged=False)
        for req in ("OpenLoop", "KF-Rolling", "SSD", "ARO", "G-MPC", "Net-MPC", "Rolling-MILP", "Network-EA"):
            self.assertIn(req, annual_names)

        env_a = self._make_annual_env("A")
        env_b = self._make_annual_env("B")
        r_a = evaluate_annual_closed_loop(env_a, OpenLoopStaticPolicy(10), [260])
        r_b = evaluate_annual_closed_loop(env_b, OpenLoopStaticPolicy(10), [260])
        with self.assertRaises(ValueError):
            verify_same_problem_spec([r_a, r_b])

    def test_unbiased_tanh_logprob_and_replay_a_raw_exec(self) -> None:
        """验证 Jacobian log_prob 一致性与 ReplayBuffer 对 (a_raw, a_exec) 的存储。"""
        torch.manual_seed(0)
        mu = torch.randn(4, 5)
        log_std = torch.full((4, 5), -0.5)
        a, _u, lp_sample = tanh_squashed_gaussian_sample_and_logp(mu, log_std, deterministic=False)
        lp_re = tanh_squashed_log_prob_at(mu, log_std, a)
        torch.testing.assert_close(lp_sample, lp_re, atol=1e-4, rtol=1e-4)

        buf = UnifiedReplayBuffer(10, 4, capacity=100)
        buf.push(np.zeros(10), np.ones(4), np.full(4, 0.5), -1.0, np.zeros(10), False)
        b = buf.sample(1, np.random.default_rng(0))
        self.assertFalse(np.allclose(b["act_raw"], b["act_exec"]))

        ci = compute_paired_wilcoxon_block_ci([100.0] * 14, [110.0] * 14, block_len=7, n_boot=200)
        self.assertAlmostEqual(ci["mean_cost_reduction"], 10.0, places=6)

    def test_annual_deterministic_mpc_milp_distributed_and_timing_split(self) -> None:
        """全年 10-ZEA 确定性/MPC/MILP/分布式策略闭环跑通，且纯推理与步进耗时严格拆分。"""
        env = self._make_annual_env("B", seed=0)
        pols = [
            OpenLoopStaticPolicy(10),
            KFRollingPolicy(self.zeas),
            StochasticDispatchPolicy(self.zeas),
            AdaptiveRobustPolicy(self.zeas),
            ParametricCausalPolicy(self.zeas),
            GridAwareMPCPolicy(self.zeas, env.spec, horizon_slots=2),
            NetworkCoupledMPCPolicy(self.zeas, self.feeder, env.spec, horizon_slots=2),
            AnnualRollingMILPPolicy(self.zeas, self.feeder, env.spec, horizon_slots=2),
            DistributedADMMPolicy(zeas=self.zeas),
            AsyncGossipADMMPolicy(zeas=self.zeas),
            WallClockTimedPolicy(GridAwareMPCPolicy(self.zeas, env.spec, horizon_slots=2), OpenLoopStaticPolicy(10), timeout_s=1.0),
        ]
        results = {}
        for pol in pols:
            res = evaluate_annual_closed_loop(env, pol, [260, 261], reset_annual=True, seed=0)
            self.assertEqual(res["summary"]["feeder_viol_pct"], 0.0)
            self.assertGreater(res["summary"]["policy_ms_mean"], 0.0)
            self.assertGreater(res["summary"]["env_ms_mean"], 0.0)
            results[res["policy"]] = res

        rows = build_benchmark_rows(results, baseline_key="OpenLoop")
        self.assertEqual(len(rows), len(pols))

    def test_annual_ea_rl_and_opd_short_smoke(self) -> None:
        """全年 10-ZEA 进化 (CMA-ES) + CVaR-SAC + GNN-MAPPO (Z=10 & Z=4 零样本) + OPD 蒸馏端到端。"""
        env = self._make_annual_env("B", seed=0)
        ea_pol, ea_meta = train_network_ea(env, [10, 20], method="cmaes", pop_size=4, n_iters=2, n_eval_days=2, seed=0)
        self.assertTrue(np.isfinite(ea_meta["best_cost"]))
        res_ea = evaluate_annual_closed_loop(env, ea_pol, [260])
        self.assertEqual(res_ea["summary"]["feeder_viol_pct"], 0.0)

        sac_agent = train_annual_cvar_sac(env, [10, 20], n_episodes=3, batch_size=16, use_warm_start=True, seed=0, prefer_cuda=False)
        res_sac = evaluate_annual_closed_loop(env, sac_agent, [260], action_mode="rl_norm")
        self.assertEqual(res_sac["summary"]["feeder_viol_pct"], 0.0)

        gnn_agent = train_annual_gnn_mappo(env, [10, 20], n_updates=2, episodes_per_update=2, seed=0, prefer_cuda=False)
        res_gnn10 = evaluate_annual_closed_loop(env, gnn_agent, [260], action_mode="rl_norm")
        self.assertEqual(res_gnn10["summary"]["feeder_viol_pct"], 0.0)

        # 验证 GNN-MAPPO 零样本迁移至 Z=4
        ds4 = load_annual_dataset(n_zones=4)
        zeas4 = build_scaled_zea_configs(4)
        f4 = build_reinforced_ieee33_spec([z.feeder_bus_idx for z in zeas4])
        env4 = AnnualCoupledDispatchEnv(
            dataset=ds4, spec=make_annual_case_spec("D", n_zones=4), feeder=f4,
            feeder_solver=LinDistFlowSolver(f4), battery_observer=AggregateFleetBatteryObserver(4),
            flex_solver=AggregateFleetFlexSolver(zeas4), envelope_fn=synthesize_day_ahead_envelope,
            belief_filter=ZEAKalmanBeliefFilter(4), shield=TwoStageZEASafetyShield(zeas4, f4), zeas=zeas4,
        )
        gnn_agent.update_graph_adj(env4.zea_graph_adj)
        res_gnn4 = evaluate_annual_closed_loop(env4, gnn_agent, [260], action_mode="rl_norm")
        self.assertEqual(res_gnn4["summary"]["feeder_viol_pct"], 0.0)

        td3_agent = train_annual_td3(env, [10, 20], n_episodes=2, batch_size=16, seed=0, prefer_cuda=False)
        ppo_agent = train_annual_ppo(env, [10, 20], n_updates=2, episodes_per_update=2, seed=0, prefer_cuda=False)
        self.assertEqual(evaluate_annual_closed_loop(env, td3_agent, [260], action_mode="rl_norm")["summary"]["feeder_viol_pct"], 0.0)
        self.assertEqual(evaluate_annual_closed_loop(env, ppo_agent, [260], action_mode="rl_norm")["summary"]["feeder_viol_pct"], 0.0)

        oracle_t = AnnualOracleMILPPolicy(self.zeas, self.feeder, env.spec, horizon_slots=2)
        opd_pol, opd_info = train_annual_opd_student(env, oracle_t, [10, 20], [260], n_episodes=4, opd_mode="opd", seed=0)
        self.assertEqual(opd_info["mode"], "opd")
        self.assertEqual(evaluate_annual_closed_loop(env, opd_pol, [260], action_mode="rl_norm")["summary"]["feeder_viol_pct"], 0.0)

    def test_single_station_all_families_smoke(self) -> None:
        """单站 15 min 全家族（Rule / MPC / Stochastic / MILP / ExactDistFlow / ADMM / EA / NSGA / RL / OPD / Ceiling）跑通。"""
        env = self._make_station_env(seed=0)
        env.reset(seed=0)
        priv_agc = env.privileged_context()["agc_signal"]

        for pol in (
            SingleStationRulePolicy(),
            SingleStationMPCPolicy(horizon=6, n_energy=15, n_power=11),
            SingleStationStochasticPlanner(horizon=4, n_energy=13, n_power=9),
            StandardMILPPolicy(horizon=6, time_limit_s=0.15),
            RollingMILPPolicy(horizon=6, time_limit_s=0.15),
            ReserveMaxMILPPolicy(horizon=6, time_limit_s=0.15),
            CausalAGCReserveMaxMILPPolicy(horizon=6, time_limit_s=0.15),
            ScenarioTreeStochMILPPolicy(horizon=6, time_limit_s=0.15),
            ExactDistFlowMILPPolicy(self.feeder, horizon=6, time_limit_s=0.15),
            OracleMILPPolicy(priv_agc, horizon=6, time_limit_s=0.15),
            DistributedADMMPolicy(),
        ):
            r = evaluate_single_station_closed_loop(env, pol, seed=0)
            self.assertTrue(np.isfinite(r["total_reward"]))

        ea_pol, _ = train_station_ea(env, method="cma_es", train_seeds=(0,), pop_size=4, n_iters=2, seed=0)
        self.assertTrue(np.isfinite(evaluate_single_station_closed_loop(env, ea_pol, seed=0)["total_reward"]))
        nsga_res = train_station_nsga(env, n_obj=2, train_seeds=(0,), pop_size=4, n_gens=2, seed=0)
        self.assertGreater(len(nsga_res), 0)

        sac_p, _ = train_station_cvar_sac(env, train_seeds=(0,), val_seeds=(100,), n_episodes=2, warm_start=True, seed=0)
        td3_p = train_station_td3_or_ddpg(env, mode="td3", train_seeds=(0,), n_episodes=2, seed=0)
        ppo_p = train_station_ppo_variant(env, mode="ppo", train_seeds=(0,), n_updates=2, seed=0)
        dqn_p = train_station_discrete_quantile_rl(env, mode="qrdqn", train_seeds=(0,), n_episodes=2, seed=0)
        opd_p, _ = train_station_opd_student(env, SingleStationRulePolicy(), train_seeds=(0,), val_seeds=(100,), n_episodes=2, seed=0)
        for p in (sac_p, td3_p, ppo_p, dqn_p, opd_p):
            self.assertTrue(np.isfinite(evaluate_single_station_closed_loop(env, p, seed=0)["total_reward"]))

        ceil_res = ExactTrajectoryCeilingSolver(seed=0, step_stride=24, n_grid=3).solve(env, SingleStationRulePolicy())
        self.assertTrue(np.isfinite(ceil_res["reward"]))

    def test_oracle_ac_margin_and_4s_bess_protection(self) -> None:
        """验证全年 Oracle 注入、AC 自适应电压裕度护盾与 4s 混储微重放保护。"""
        env = self._make_annual_env(seed=0)
        oracle = AnnualOracleMILPPolicy(env.zeas, env.feeder, env.spec, horizon_slots=8)
        r_ora = evaluate_annual_closed_loop(env, oracle, [260], action_mode="physical")
        self.assertTrue(r_ora["uses_privileged_info"])
        self.assertEqual(r_ora["summary"]["feeder_viol_pct"], 0.0)

        spec_ac = ProblemSpec(
            timebase="1h",
            fidelity="aggregate",
            horizon_days=365,
            n_zones=10,
            constraints=ConstraintSpec(audit_ac_power_flow=True),
        )
        env_ac = AnnualCoupledDispatchEnv(
            dataset=self.dataset,
            spec=spec_ac,
            feeder=self.feeder,
            feeder_solver=LinDistFlowSolver(self.feeder),
            battery_observer=AggregateFleetBatteryObserver(n_zones=10),
            flex_solver=AggregateFleetFlexSolver(zeas=self.zeas),
            envelope_fn=synthesize_day_ahead_envelope,
            belief_filter=ZEAKalmanBeliefFilter(n_zones=10),
            shield=TwoStageZEASafetyShield(zeas=self.zeas, feeder=self.feeder, ac_voltage_margin_pu=0.002),
            ac_auditor=solve_ac_multi,
            zeas=self.zeas,
        )
        r_ac = evaluate_annual_closed_loop(env_ac, KFRollingPolicy(self.zeas), [260], action_mode="physical")
        self.assertEqual(r_ac["summary"]["ac_viol_pct"], 0.0)

        e_spec, a_spec, f_spec = BatteryElectricalSpec(), BatteryAgingSpec(), FlexSpec()
        def _flex_fn(units, est, step_idx: int, dt_hours: float):
            boxes = [
                compute_ev_flex_box(u, float(est.soc_est[i]), float(est.soh_est[i]), 0.0, step_idx, e_spec, a_spec, f_spec, dt_hours=dt_hours)
                for i, u in enumerate(units)
            ]
            agg = aggregate_ev_boxes(boxes)
            c_deg = float(np.mean([b.c_deg for b in agg.boxes])) if agg.boxes else 0.25
            return agg.lo_kw, agg.hi_kw, c_deg

        units = make_default_ev_fleet()
        env_dir = SingleStationDispatchEnv(
            spec=ProblemSpec(timebase="15min", fidelity="per_ev", horizon_days=1, n_zones=1, seed=0),
            feeder=self.feeder,
            feeder_solver=LinDistFlowSolver(self.feeder),
            battery_observer=EKFVoltageObserver(units),
            flex_fn=_flex_fn,
            reserve_projector=project_action_joint_reserve,
            units=units,
            use_4s_micro_replay=True,
            ev_ramp_kw_per_s=1e6,
            agc_deadband=0.0,
            bess_power_kw=0.0,
            bess_kwh=0.0,
        )
        env_prot = SingleStationDispatchEnv(
            spec=ProblemSpec(timebase="15min", fidelity="per_ev", horizon_days=1, n_zones=1, seed=0),
            feeder=self.feeder,
            feeder_solver=LinDistFlowSolver(self.feeder),
            battery_observer=EKFVoltageObserver(units),
            flex_fn=_flex_fn,
            reserve_projector=project_action_joint_reserve,
            units=units,
            use_4s_micro_replay=True,
            ev_ramp_kw_per_s=1.5,
            agc_deadband=0.08,
            bess_power_kw=35.0,
            bess_kwh=10.0,
        )
        obs_d = env_dir.reset(seed=100)
        obs_p = env_prot.reset(seed=100)
        pol = SingleStationRulePolicy()
        rev_d, rev_p = 0, 0
        for _ in range(20):
            obs_d, _, dd, _, id_ = env_dir.step(pol.act(obs_d))
            obs_p, _, dp, _, ip_ = env_prot.step(pol.act(obs_p))
            rev_d += int(id_["micro_reversals"])
            rev_p += int(ip_["micro_reversals"])
            if dd or dp:
                break
        self.assertLessEqual(rev_p, rev_d)


if __name__ == "__main__":
    unittest.main()
