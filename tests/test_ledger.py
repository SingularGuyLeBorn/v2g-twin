"""独立账本对账：从逐车实发重算，而不是比较同一奖励的两次累加。"""

import unittest

from v2g.problem.env import V2GEnv
from v2g.problem.rollout import run_episode
from v2g.core.model import DT_H
from v2g.algorithms.policy import RuleBasedPolicy


class TestIndependentLedger(unittest.TestCase):
    def test_each_step_recomputes_from_per_ev_power(self):
        """验证：each step recomputes from per ev power。"""
        env = V2GEnv(seed=0, n_ev=4)
        run_episode(env, RuleBasedPolicy())

        for k, info in enumerate(env.history):
            p_total = sum(info["p_ev_kw"])
            self.assertAlmostEqual(p_total, info["p_total_kw"], places=9)

            energy = (
                env.day.price_buy[k] * max(p_total, 0.0) * DT_H
                - env.day.price_sell[k] * max(-p_total, 0.0) * DT_H
            )
            self.assertAlmostEqual(info["energy_cost"], energy, places=9)

            aging = sum(
                c * abs(delta_e)
                for c, delta_e in zip(info["c_deg"], info["delta_e_kwh"])
            )
            self.assertAlmostEqual(info["aging_cost"], aging, places=9)

            reserve = (
                env.day.reserve_price[k]
                * (info["up_kw"] + info["dn_kw"])
                * DT_H
            )
            self.assertAlmostEqual(info["reserve_revenue"], reserve, places=9)

            reward = -(
                info["energy_cost"]
                + info["aging_cost"]
                + info["violation_penalty"]
                + info["departure_penalty"]
                - info["reserve_revenue"]
            )
            self.assertAlmostEqual(info["reward"], reward, places=9)


if __name__ == "__main__":
    unittest.main()
