import unittest

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from scipy.optimize import milp  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from v2g.algorithms.distributed import DistributedADMMPolicy, run_fleet_scaling_benchmark
from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.algorithms.heuristics import train_de_adaptive, train_nsga3_3obj, train_sa_cma_es_adaptive


class TestV3RLAndEA(unittest.TestCase):
    def test_sa_cma_es_de_adaptive_and_nsga3(self):
        """验证：sa cma es de adaptive and nsga3。"""
        env = V2GEnv(seed=0, n_ev=10)
        p_cma, _, info_c = train_sa_cma_es_adaptive(env, train_seeds=(0,), val_seeds=(100,), pop_size=8, max_iters=10)
        self.assertIn("stop_reason", info_c)
        run_episode(env, p_cma)
        self.assertEqual(len(env.history), 96)

        p_de, _, info_d = train_de_adaptive(env, train_seeds=(0,), val_seeds=(100,), pop_size=8, max_iters=10)
        self.assertIn("stop_reason", info_d)
        run_episode(env, p_de)
        self.assertEqual(len(env.history), 96)

        pts = train_nsga3_3obj(env, seed=0, pop_size=10, generations=2, n_div=3)
        self.assertGreaterEqual(len(pts), 1)
        self.assertIn("v_dev_pu", pts[0])

    @unittest.skipUnless(HAS_SCIPY, "需要 scipy HiGHS")
    def test_distributed_admm_and_scaling(self):
        """验证：distributed admm and scaling。"""
        rows = run_fleet_scaling_benchmark(n_evs=(10, 20), seed=0)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["violation_penalty"] == 0.0 for r in rows))

    @unittest.skipUnless(HAS_TORCH and HAS_SCIPY, "需要 torch 与 scipy")
    def test_v3_rl_residual_gru_iqn_mappo_and_adaptive_smoke(self):
        """验证：v3 rl residual gru iqn mappo and adaptive smoke。"""
        from v2g.algorithms.rl import train_ctde_mappo, train_rl_adaptive

        env = V2GEnv(seed=0, n_ev=10, reward_shaping=True)
        p_res, _, info_r = train_rl_adaptive("Residual-MILP-PPO", env, {"lr": 3e-4}, max_episodes=6, device="cpu")
        self.assertIn("stop_reason", info_r)
        run_episode(V2GEnv(seed=0, n_ev=10), p_res)

        p_iqn, _, info_i = train_rl_adaptive("GRU-IQN", env, {"lr": 5e-4, "batch_size": 32}, max_episodes=6, device="cpu")
        self.assertIn("stop_reason", info_i)
        run_episode(V2GEnv(seed=0, n_ev=10), p_iqn)

        for ak in ("PPO", "TD3", "QR-DQN", "SAC-Full"):
            pa, _, ia = train_rl_adaptive(ak, env, {"lr": 3e-4, "batch_size": 32}, max_episodes=6, device="cpu")
            self.assertIn("stop_reason", ia)
            run_episode(V2GEnv(seed=0, n_ev=10), pa)

        p_mp, _ = train_ctde_mappo(V2GEnv(seed=0, n_ev=10, zone_buses=(6, 18, 30)), episodes=3, device="cpu")
        run_episode(V2GEnv(seed=0, n_ev=10, zone_buses=(6, 18, 30)), p_mp)


if __name__ == "__main__":
    unittest.main()
