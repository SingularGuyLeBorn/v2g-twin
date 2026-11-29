import unittest

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.algorithms.heuristics import (
    train_cma_es,
    train_de,
    train_ga,
    train_memetic_health_psode,
    train_nsga2_pareto,
    train_pso,
    train_sa,
)


class TestHeuristicsAndRL(unittest.TestCase):
    def test_heuristics_smoke(self):
        """验证：heuristics smoke。"""
        for fn in (
            lambda e: train_pso(e, seed=0, pop_size=4, iters=2),
            lambda e: train_ga(e, seed=0, pop_size=4, generations=2),
            lambda e: train_de(e, seed=0, pop_size=4, generations=2),
            lambda e: train_sa(e, seed=0, steps=6),
            lambda e: train_cma_es(e, seed=0, pop_size=8, iters=2),
            lambda e: train_memetic_health_psode(e, seed=0, pop_size=4, iters=2),
        ):
            env = V2GEnv(seed=0, n_ev=6)
            pol, curve = fn(env)
            self.assertGreater(len(curve), 0)
            ev = V2GEnv(seed=0, n_ev=6)
            run_episode(ev, pol)
            self.assertEqual(len(ev.history), 96)

        nsga_env = V2GEnv(seed=0, n_ev=6)
        pts = train_nsga2_pareto(nsga_env, seed=0, pop_size=8, generations=2)
        self.assertGreater(len(pts), 0)

    @unittest.skipUnless(HAS_TORCH, "需要训练端 torch")
    def test_rl_algos_smoke(self):
        """验证：rl algos smoke。"""
        from v2g.algorithms.rl import (
            train_ddpg,
            train_hrl,
            train_ppo,
            train_qrdqn,
            train_sac_full,
            train_shielded_warm_sac,
            train_td3,
        )

        for fn in (
            lambda e: train_sac_full(e, episodes=2, seed=0, device="cpu"),
            lambda e: train_ppo(e, episodes=2, seed=0, device="cpu"),
            lambda e: train_td3(e, episodes=2, seed=0, device="cpu"),
            lambda e: train_ddpg(e, episodes=2, seed=0, device="cpu"),
            lambda e: train_qrdqn(e, episodes=2, seed=0, device="cpu"),
            lambda e: train_hrl(e, episodes=2, seed=0, device="cpu"),
            lambda e: train_shielded_warm_sac(e, episodes=2, seed=0, device="cpu"),
        ):
            env = V2GEnv(seed=0, n_ev=6)
            pol, hist = fn(env)
            self.assertEqual(len(hist), 2)
            ev = V2GEnv(seed=0, n_ev=6)
            run_episode(ev, pol)
            self.assertEqual(len(ev.history), 96)


if __name__ == "__main__":
    unittest.main()
