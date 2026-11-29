"""XJTU 老化标定与 AgingParams 的一致性测试。"""

import csv
import json
import unittest
from pathlib import Path

from v2g.core.model import AgingParams

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestAgingCalibration(unittest.TestCase):
    def test_processed_csv(self):
        """验证：processed csv。"""
        with open(DATA_DIR / "battery_aging_xjtu.csv",
                  newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 9000)
        self.assertEqual(len({r["cell"] for r in rows}), 24)
        for row in rows[:500]:
            self.assertGreaterEqual(float(row["cycle"]), 0.0)
            self.assertGreater(float(row["capacity_ah"]), 1.0)
            self.assertGreaterEqual(float(row["soh_pct"]), 70.0)
            self.assertLessEqual(float(row["soh_pct"]), 100.0)
            # 容量回升会让 loss_pct 略为负；只排除异常大的负值。
            self.assertGreater(float(row["loss_pct"]), -5.0)

    def test_fit_matches_aging_params(self):
        """验证：fit matches aging params。"""
        with open(DATA_DIR / "aging_fit.json", encoding="utf-8") as f:
            fit = json.load(f)
        self.assertIn("XJTU", fit["dataset"])
        self.assertIn("10963339", fit["original_dataset"])
        self.assertEqual(len(fit["per_cell"]), 24)
        self.assertGreater(fit["fit"]["slope_median"], 0.0)
        self.assertGreater(fit["fit"]["r2_median"], 0.5)

        params = AgingParams()
        self.assertAlmostEqual(
            params.k_mid, fit["aging_params"]["k_mid_pct_per_kwh"], places=12
        )
        self.assertAlmostEqual(
            params.k_low, fit["aging_params"]["k_low_pct_per_kwh"], places=12
        )
        self.assertAlmostEqual(
            params.k_high, fit["aging_params"]["k_high_pct_per_kwh"], places=12
        )
        self.assertLess(params.k_low, params.k_mid)
        self.assertLess(params.k_mid, params.k_high)


if __name__ == "__main__":
    unittest.main()
