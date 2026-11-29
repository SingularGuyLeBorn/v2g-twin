import unittest

from v2g.core.contracts import (
    BatterySohEstimate,
    GridDispatchSummary,
    MergeConfig,
    TrafficRequest,
    TrafficResponse,
)
from v2g.core.model import make_fleet


class TestContracts(unittest.TestCase):
    def test_dataclasses_construct(self):
        """验证：dataclasses construct。"""
        b = BatterySohEstimate(
            soh_est=0.94,
            uncertainty=0.01,
            marginal_aging_yuan_per_kwh=0.42,
            calendar_rate_pct_per_h=2e-5,
            method="B2-Mamba",
            chemistry="NMC",
        )
        self.assertAlmostEqual(b.soh_est, 0.94)

        req = TrafficRequest(n_ev=10, seed=1, zone_buses=(6, 18, 30))
        resp = TrafficResponse(
            layer="T1",
            fleet=make_fleet(10, seed=1),
            participation_rate=0.9,
            mean_arrival_step=36.0,
            mean_dwell_steps=30.0,
            mean_wait_min=2.5,
            max_queue_len=3.0,
            road_density_veh_per_km=12.0,
            congestion_index=0.25,
        )
        self.assertEqual(len(resp.fleet), 10)
        self.assertEqual(req.zone_buses, (6, 18, 30))

        cfg = MergeConfig(battery_layer="B2", calendar_aging=True, traffic_layer="T2", grid_layer="G3")
        self.assertTrue(cfg.calendar_aging)

        summary = GridDispatchSummary(
            battery_layer="B2",
            traffic_layer="T1",
            grid_layer="G2",
            policy_name="mpc",
            reward=-350.0,
            energy_cost=120.0,
            aging_cost=180.0,
            reserve_revenue=10.0,
            shortfall_kwh=0.0,
            violation_penalty=0.0,
            v_min=0.95,
            v_max=1.01,
            max_loading=0.45,
            mean_soh_loss_pct=0.01,
        )
        self.assertEqual(summary.policy_name, "mpc")


if __name__ == "__main__":
    unittest.main()
