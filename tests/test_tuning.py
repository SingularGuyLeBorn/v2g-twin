import unittest

from v2g.algorithms.tuning import AdaptiveHPO, PlateauEscapeConfig, PlateauEscapeMonitor


class TestTuningEngine(unittest.TestCase):
    def test_plateau_escape_breaks_out_and_converges(self):
        """验证：plateau escape breaks out and converges。"""
        cfg = PlateauEscapeConfig(
            min_steps=20,
            max_steps=400,
            eval_every=10,
            patience_1=2,
            patience_2=2,
            min_delta=1.0,
            max_escapes=2,
            maximize=True,
        )
        mon = PlateauEscapeMonitor(cfg)
        # Simulated trajectory: temporary plateau (-350), escape 1 breaks through to -290,
        # then plateaus again and stops after escape 2 fails to improve.
        curve = [
            (10, -400.0),
            (20, -350.0),
            (30, -350.2),
            (40, -350.1),  # triggers escape probe 1!
            (50, -320.0),  # broke out of plateau!
            (60, -290.0),
            (70, -290.1),
            (80, -290.2),  # triggers escape probe 2!
            (90, -290.1),
            (100, -290.0),  # confirmed convergence -> stop
        ]
        actions = []
        for step, val in curve:
            dec = mon.update(step, val, state={"step": step})
            actions.append((step, dec.action))
            if dec.action == "stop":
                break
        self.assertIn((40, "escape"), actions)
        self.assertIn((80, "escape"), actions)
        self.assertEqual(actions[-1][1], "stop")
        self.assertAlmostEqual(mon.best_score, -290.0, places=3)
        self.assertEqual(mon.escapes_used, 2)

    def test_adaptive_hpo_finds_better_config(self):
        """验证：adaptive hpo finds better config。"""
        space = {
            "x": ("uniform", -3.0, 3.0),
            "k": ("choice", [1, 2, 4]),
            "lr": ("log_uniform", 1e-4, 1e-1),
        }
        hpo = AdaptiveHPO(space, n_init=6, n_refine=4, seed=42, maximize=True)
        res = hpo.search(lambda c, tid: (-((c["x"] - 1.2) ** 2) - 0.1 * c["k"], {"tid": tid}))
        self.assertEqual(res["n_trials"], 10)
        self.assertGreater(res["best_val_score"], -1.5)


if __name__ == "__main__":
    unittest.main()
