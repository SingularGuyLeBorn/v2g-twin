"""实车多模态估计（P1 E6）、木桶效应压差降额（P2）与无 OCV 观测器单元测试。"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from v2g.problem.battery import BatteryStateSohEstimate
from v2g.problem.dispatch import build_scaled_zea_configs
from v2g.solvers.estimation import (
    CausalMonotoneFilter,
    ContinualTTAMultiModalAdapter,
    FieldPartialChargeObserver,
    MultiModalMambaSohNet,
    MultiModalPhysicsPINN,
    PaperMultiModalResNet,
    compute_monotonicity_violation_rate,
    compute_multimodal_pinn_loss,
    extract_segments_from_dataframe,
)
from v2g.solvers.flexibility import AggregateFleetFlexSolver


def _make_synthetic_field_df(n_frames: int = 80, cell_spread_v: float = 0.08) -> pd.DataFrame:
    """构造含国标跳码、断连缺口与畸形温度串的合成实车局部充电遥测。"""
    t = np.arange(n_frames, dtype=np.float64) * 10.0 + 1000.0
    v_prog = np.linspace(3.80, 4.08, n_frames)
    rows = []
    rng = np.random.RandomState(7)
    for k in range(n_frames):
        cells = v_prog[k] + rng.normal(0.0, 0.002, size=96)
        cells[0] -= 0.5 * cell_spread_v
        cells[-1] += 0.5 * cell_spread_v
        cell_str = "~".join(f"{c:.4f}" for c in cells)
        probe_str = "\\24\\" if k == 20 else "~".join(["25.0"] * 32)
        rows.append({
            "terminaltime": t[k],
            "soc": int(np.clip(20 + 70 * k / max(1, n_frames - 1), 0, 100)),
            "speed": 0.0,
            "totalodometer": 1234.5 + 0.01 * k,
            "chargestatus": 1,
            "totalvoltage": float(np.sum(cells)),
            "totalcurrent": -145.0 if k != 5 else -1000.0,  # 第 5 帧注入国标哨兵跳码拆分片段检查
            "minvoltagebattery": float(cells.min()),
            "maxvoltagebattery": float(cells.max()),
            "mintemperaturevalue": 24.0,
            "maxtemperaturevalue": 27.0,
            "batteryvoltage": cell_str,
            "probetemperatures": probe_str,
        })
    return pd.DataFrame(rows)


class TestFieldMultimodalIntegration(unittest.TestCase):
    def test_extract_segments_cleans_dirty_frames_and_shapes(self) -> None:
        df = _make_synthetic_field_df(n_frames=90, cell_spread_v=0.08)
        segs = extract_segments_from_dataframe(df, file_tag="syn")
        self.assertGreaterEqual(len(segs), 1)
        seg = segs[0]
        self.assertEqual(seg.map_2d.shape, (1, 96, 64))
        self.assertEqual(seg.seq_1d.shape, (2, 64))
        self.assertEqual(seg.point_15.shape, (15,))
        self.assertGreater(seg.cell_spread_v, 0.05)
        self.assertGreater(seg.q_full_ah, 0.0)

    def test_models_drop_mileage_and_pinn_monotone_filter(self) -> None:
        torch.manual_seed(0)
        x2d = torch.randn(4, 1, 96, 64)
        x1d = torch.randn(4, 2, 64)
        xpt = torch.randn(4, 15)
        xpt_shift = xpt.clone()
        xpt_shift[:, 0] += 50.0  # 极大绝对里程漂移
        y = torch.linspace(38.0, 35.0, 4)
        age = torch.tensor([1000.0, 2000.0, 3000.0, 4000.0])

        for net in [
            PaperMultiModalResNet(drop_mileage=True),
            MultiModalMambaSohNet(drop_mileage=True),
            MultiModalPhysicsPINN(use_2d=True, drop_mileage=True),
        ]:
            net.eval()
            out1 = net(x2d, x1d, xpt)
            out2 = net(x2d, x1d, xpt_shift)
            self.assertEqual(out1.shape, (4,))
            self.assertTrue(torch.allclose(out1, out2, atol=1e-5))

        pinn = MultiModalPhysicsPINN(use_2d=True, drop_mileage=True)
        loss = compute_multimodal_pinn_loss(pinn, x2d, x1d, xpt, y, age_order=age)
        loss.backward()

        flt = CausalMonotoneFilter(alpha_ema=0.35, max_rebound=0.0)
        noisy_stream = np.array([0.98, 0.96, 0.99, 0.95, 0.97, 0.93])
        clean = flt.filter_stream(noisy_stream)
        self.assertEqual(compute_monotonicity_violation_rate(clean), 0.0)

    def test_tta_adapter_and_field_observer_contract(self) -> None:
        df = _make_synthetic_field_df(n_frames=90, cell_spread_v=0.06)
        seg = extract_segments_from_dataframe(df, file_tag="obs")[0]
        pinn = MultiModalPhysicsPINN(use_2d=True, drop_mileage=True)
        norm = {
            "m2": np.zeros((1, 1, 1, 1), dtype=np.float32),
            "s2": np.ones((1, 1, 1, 1), dtype=np.float32),
            "m1": np.zeros((1, 2, 1), dtype=np.float32),
            "s1": np.ones((1, 2, 1), dtype=np.float32),
            "mpt": np.zeros((1, 15), dtype=np.float32),
            "spt": np.ones((1, 15), dtype=np.float32),
            "y_mu": 35.0,
            "y_sd": 3.0,
        }
        adapter = ContinualTTAMultiModalAdapter(pinn, norm_stats=norm, device="cpu", aci_init_q_hat=1.2)
        obs = FieldPartialChargeObserver(n_zones=10, q_ref_ah=38.0, tta_adapter=adapter)
        est = obs.observe_field_segment(seg, zone_idx=2, revealed_q_ah=seg.q_full_ah)
        self.assertIsInstance(est, BatteryStateSohEstimate)
        self.assertFalse(est.is_oracle)
        self.assertGreater(est.soh_uncertainty[2], 0.0)
        self.assertGreater(obs.last_cell_spread_v[2], 0.04)

    def test_p2_cell_spread_derating_parity_and_contraction(self) -> None:
        zeas = build_scaled_zea_configs(10)
        est = BatteryStateSohEstimate(
            soh_est=np.full(10, 0.96),
            soh_uncertainty=np.full(10, 0.015),
            r0_est_ohm=np.full(10, 0.05),
            temp_est_c=np.full(10, 25.0),
            soc_est=np.full(10, 0.50),
            marginal_aging_cny_kwh=np.full(10, 0.20),
            calendar_rate_pct_h=np.full(10, 0.001),
            method="field_partial_multimodal",
            chemistry="NMC",
            fidelity="aggregate",
            is_oracle=False,
        )
        flex_default = AggregateFleetFlexSolver(zeas=zeas)
        flex_zero = AggregateFleetFlexSolver(zeas=zeas, cell_spread_v=0.0)
        box_def = flex_default.compute(est)
        box_zero = flex_zero.compute(est)
        self.assertTrue(np.allclose(box_def.hi_kw, box_zero.hi_kw))
        self.assertTrue(np.allclose(box_def.lo_kw, box_zero.lo_kw))

        flex_spread = AggregateFleetFlexSolver(zeas=zeas, cell_spread_v=0.11)
        box_sp = flex_spread.compute(est)
        self.assertTrue(np.all(box_sp.hi_kw < box_def.hi_kw))
        self.assertTrue(np.all(box_sp.lo_kw > box_def.lo_kw))

    def test_p2_protocol_6a_wake_fail_and_calendar_cdeg(self) -> None:
        zeas = build_scaled_zea_configs(10)
        est_high_soc = BatteryStateSohEstimate(
            soh_est=np.full(10, 0.96),
            soh_uncertainty=np.full(10, 0.015),
            r0_est_ohm=np.full(10, 0.05),
            temp_est_c=np.full(10, 32.0),
            soc_est=np.full(10, 0.85),
            marginal_aging_cny_kwh=np.full(10, 0.25),
            calendar_rate_pct_h=np.full(10, 0.002),
            method="field_partial_multimodal",
            chemistry="NMC",
            fidelity="aggregate",
            is_oracle=False,
        )
        base_v1g = AggregateFleetFlexSolver(zeas=zeas, allow_v2g=False).compute(est_high_soc)
        proto_v1g = AggregateFleetFlexSolver(
            zeas=zeas, allow_v2g=False, p_min_charge_kw=4.14, wake_fail_prob=0.20
        ).compute(est_high_soc)
        self.assertTrue(np.all(proto_v1g.hi_kw < base_v1g.hi_kw))

        base_v2g = AggregateFleetFlexSolver(zeas=zeas, allow_v2g=True, calendar_aware_cdeg_weight=0.0).compute(est_high_soc)
        cal_v2g = AggregateFleetFlexSolver(zeas=zeas, allow_v2g=True, calendar_aware_cdeg_weight=1.0).compute(est_high_soc)
        self.assertTrue(np.all(cal_v2g.c_deg < base_v2g.c_deg))
        self.assertTrue(np.all(cal_v2g.c_deg >= 0.02))


if __name__ == "__main__":
    unittest.main()
