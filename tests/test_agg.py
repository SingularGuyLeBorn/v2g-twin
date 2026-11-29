"""聚合报价与分摊的手算例。"""

import unittest

from v2g.flexibility.agg import aggregate, allocate, headroom, marginal_price
from v2g.flexibility.flex import FlexBox


def make_box(index, lo, hi, c_deg, feasible=True, gap_kwh=5.0):
    return FlexBox(
        index=index,
        bus=18,
        lo_kw=lo,
        hi_kw=hi,
        c_deg=c_deg,
        e_now_kwh=20.0,
        gap_kwh=gap_kwh,
        feasible=feasible,
    )


class TestAggregator(unittest.TestCase):
    def setUp(self):
        self.boxes = [
            make_box(0, -2.0, 4.0, 0.05),
            make_box(1, 0.0, 6.0, 0.15),
            make_box(2, 0.0, 9.0, 0.01, feasible=False),
        ]
        self.agg = aggregate(self.boxes)

    def test_aggregate_sums_feasible_only(self):
        """验证：aggregate sums feasible only。"""
        self.assertAlmostEqual(self.agg.lo_kw, -2.0)
        self.assertAlmostEqual(self.agg.hi_kw, 10.0)
        self.assertEqual(len(self.agg.boxes), 2)
        self.assertEqual(self.agg.order, [0, 1])

    def test_allocate_zero(self):
        """验证：allocate zero。"""
        p = allocate(0.0, self.agg)
        self.assertAlmostEqual(sum(p), 0.0)
        self.assertAlmostEqual(p[0], 0.0)
        self.assertAlmostEqual(p[1], 0.0)

    def test_allocate_five(self):
        """验证：allocate five。"""
        p = allocate(5.0, self.agg)
        self.assertAlmostEqual(sum(p), 5.0)
        self.assertAlmostEqual(p[0], 4.0)
        self.assertAlmostEqual(p[1], 1.0)

    def test_allocate_clips_to_hi(self):
        """验证：allocate clips to hi。"""
        p = allocate(100.0, self.agg)
        self.assertAlmostEqual(sum(p), 10.0)
        self.assertAlmostEqual(p[0], 4.0)
        self.assertAlmostEqual(p[1], 6.0)

    def test_headroom(self):
        """验证：headroom。"""
        up, dn = headroom(self.agg, [0.0, 2.0])
        self.assertAlmostEqual(up, 4.0)
        self.assertAlmostEqual(dn, 8.0)

    def test_marginal_price(self):
        """验证：marginal price。"""
        self.assertAlmostEqual(marginal_price(self.agg, [4.0, 0.0]), 0.15)
        # 没有剩余空间时返回最高价，提示“再加就要用最贵的电池”。
        self.assertAlmostEqual(marginal_price(self.agg, [4.0, 6.0]), 0.15)

    def test_gap_car_gets_charge_before_cheaper_car(self):
        """验证：gap car gets charge before cheaper car。"""
        boxes = [
            make_box(0, 0.0, 7.0, 0.05, gap_kwh=0.0),
            make_box(1, 0.0, 7.0, 0.15, gap_kwh=5.0),
        ]
        p = allocate(5.0, aggregate(boxes))
        self.assertAlmostEqual(p[0], 0.0)
        self.assertAlmostEqual(p[1], 5.0)

    def test_zero_net_power_does_not_charge_and_discharge(self):
        """验证：zero net power does not charge and discharge。"""
        boxes = [
            make_box(0, -7.0, 7.0, 0.05),
            make_box(1, -7.0, 7.0, 0.15),
        ]
        agg = aggregate(boxes)
        p = allocate(0.0, agg)
        self.assertEqual(p, [0.0, 0.0])

        p_pos = allocate(5.0, agg)
        self.assertTrue(all(x >= 0.0 for x in p_pos))
        p_neg = allocate(-5.0, agg)
        self.assertTrue(all(x <= 0.0 for x in p_neg))


if __name__ == "__main__":
    unittest.main()
