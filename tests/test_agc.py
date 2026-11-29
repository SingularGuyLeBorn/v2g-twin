"""秒级 AGC 信号与跟踪测试。"""

import unittest

import numpy as np

from v2g.problem.agc import make_agc_signal, simulate_tracking


class TestAgcTracking(unittest.TestCase):
    def test_signal_is_bounded_and_centered(self):
        """验证：signal is bounded and centered。"""
        signal = make_agc_signal(600, seed=0)
        self.assertTrue(np.all(np.abs(signal) <= 1.0))
        self.assertLess(abs(float(signal.mean())), 0.1)

    def test_zero_signal_tracks_exactly(self):
        """验证：zero signal tracks exactly。"""
        result = simulate_tracking(
            10.0, 5.0, 5.0, np.zeros(100), ramp_kw_per_s=1.0
        )
        self.assertAlmostEqual(result["rms_error_kw"], 0.0, places=12)

    def test_ramp_limits_step_response(self):
        """验证：ramp limits step response。"""
        signal = np.ones(10)
        result = simulate_tracking(
            0.0, 10.0, 10.0, signal, ramp_kw_per_s=0.5, dt_s=1.0
        )
        # 每步最多 0.5 kW，10 步只能到 5 kW，误差尚未归零。
        self.assertGreater(result["max_error_kw"], 0.0)
        self.assertAlmostEqual(result["actual"][0], -0.5, places=12)
        self.assertAlmostEqual(result["actual"][-1], -5.0, places=12)


if __name__ == "__main__":
    unittest.main()
