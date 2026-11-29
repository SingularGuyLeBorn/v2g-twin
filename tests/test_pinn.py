"""PINN4SOH 权重与 NumPy 推理一致性测试。"""

import unittest
from pathlib import Path

import numpy as np

from v2g.battery.pinn import PinnSoh

DATA = Path(__file__).resolve().parent.parent / "data" / "pinn_soh_F.npz"


class TestPinnInference(unittest.TestCase):
    def setUp(self):
        self.model = PinnSoh(DATA)
        self.data = np.load(DATA)

    def test_weight_shapes(self):
        """验证：weight shapes。"""
        expected = [(60, 17), (60, 60), (32, 60), (32, 32), (1, 32)]
        for (w, _), shape in zip(self.model.weights, expected):
            self.assertEqual(w.shape, shape)

    def test_reference_outputs_match(self):
        """验证：reference outputs match。"""
        features = self.data["ref_features"]
        cycles = self.data["ref_cycle"]
        expected = self.data["ref_pred"]
        for i in range(len(expected)):
            pred = self.model.predict(features[i], cycles[i])
            self.assertAlmostEqual(pred, float(expected[i]), places=6)

    def test_output_range(self):
        """验证：output range。"""
        pred = self.model.predict(self.data["ref_features"][0],
                                  self.data["ref_cycle"][0])
        self.assertGreaterEqual(pred, 0.0)
        self.assertLessEqual(pred, 1.0)


if __name__ == "__main__":
    unittest.main()
