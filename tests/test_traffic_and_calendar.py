import unittest

import numpy as np

from v2g.battery.calendar_aging import CalendarAgingModel
from v2g.core.contracts import TrafficRequest
from v2g.problem.env import load_day
from v2g.traffic import generate_traffic_fleet


class TestCalendarAndTraffic(unittest.TestCase):
    def test_calendar_aging_monotonic_in_temp_and_soc(self):
        """验证：calendar aging monotonic in temp and soc。"""
        m = CalendarAgingModel(chemistry="NMC", age_days=365.0)
        r_cool = m.rate_pct_per_hour(soc=0.5, temp_c=25.0)
        r_hot = m.rate_pct_per_hour(soc=0.5, temp_c=45.0)
        r_hi_soc = m.rate_pct_per_hour(soc=0.9, temp_c=25.0)
        self.assertGreater(r_hot, r_cool)
        self.assertGreater(r_hi_soc, r_cool)
        self.assertGreater(r_cool, 0.0)

    def test_traffic_layers_t0_to_t3_and_price_sensitivity(self):
        """验证：traffic layers t0 to t3 and price sensitivity。"""
        day = load_day()
        req_base = TrafficRequest(
            n_ev=20, seed=0, zone_buses=(6, 18, 30),
            price_buy=tuple(day.price_buy),
            base_price_buy=tuple(day.price_buy),
        )
        req_hi = TrafficRequest(
            n_ev=20, seed=0, zone_buses=(6, 18, 30),
            price_buy=tuple(day.price_buy * 2.0),
            base_price_buy=tuple(day.price_buy),
        )
        for layer in ("T0", "T1", "T2", "T3"):
            resp = generate_traffic_fleet(layer, req_base)
            self.assertEqual(resp.layer, layer)
            self.assertGreater(len(resp.fleet), 0)
            for idx, ev in enumerate(resp.fleet):
                self.assertEqual(ev.index, idx)
                self.assertLess(ev.arr_step, ev.dep_step)

        r1_base = generate_traffic_fleet("T1", req_base)
        r1_hi = generate_traffic_fleet("T1", req_hi)
        self.assertLessEqual(r1_hi.participation_rate, r1_base.participation_rate)
        r2 = generate_traffic_fleet("T2", req_base)
        self.assertGreater(r2.mean_wait_min, 0.0)
        r3 = generate_traffic_fleet("T3", req_base)
        self.assertGreater(r3.road_density_veh_per_km, 0.0)


if __name__ == "__main__":
    unittest.main()
