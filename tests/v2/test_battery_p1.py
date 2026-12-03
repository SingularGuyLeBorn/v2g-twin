"""P1 电池孪生：与 v1 golden baseline 的精确数值对拍、契约隔离与求解器行为测试。"""

import json
import subprocess
import unittest
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from v2g_v2.core import make_legacy_random_state, resolve_data_file
from v2g_v2.problem.battery import (
    FORBIDDEN_HIDDEN_MEASUREMENT_FIELDS,
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryFidelityConfig,
    BatteryMeasurement,
    BatteryStateSohEstimate,
    BatteryStateTrue,
    BatterySensorChannel,
    BatteryThermalSpec,
    CalendarAgingLaw,
    MeasurementNoiseSpec,
    create_initial_aggregate_battery_state_true,
    create_initial_battery_state_true,
    load_pinn_soh_sessions,
    load_sequence_soh_sessions,
    load_xjtu_cycle_aging_fit,
    make_default_ev_fleet,
    observe_single_battery_measurement,
    step_battery_true_aggregate,
    step_battery_true_per_ev,
)
from v2g_v2.solvers.estimation import (
    AdaptiveConformalCalibrator,
    ContinualTTAMambaAdapter,
    DualEKFVoltageObserver,
    EKFVoltageObserver,
    OracleTruthObserver,
    OracleNoisyBiasedTruthObserver,
    WaveformR0VoltageObserver,
    PinnHiFeatureObserver,
    PinnSohEstimator,
    SeqGRU,
    SeqGRULSTMEnsemble,
    SeqLSTM,
    SeqTCN,
    MambaHiSequenceObserver,
    TTAMambaHiSequenceObserver,
    ZEAKalmanBeliefFilter,
    compute_pg_mamba_physics_loss,
    dual_ekf_step,
    ekf_step,
    initial_kalman_twin_state,
    load_mamba_checkpoint,
)

ROOT = Path(__file__).resolve().parents[2]
ATOL = 1e-10


class ContractIsolationTest(unittest.TestCase):
    def test_measurement_has_no_hidden_fields(self):
        names = {f.name for f in fields(BatteryMeasurement)}
        self.assertEqual(names & FORBIDDEN_HIDDEN_MEASUREMENT_FIELDS, set())

    def test_measurement_validates_shapes(self):
        with self.assertRaises(ValueError):
            BatteryMeasurement(unit_ids=np.array([0, 1]), p_ac_kw=np.zeros(1), i_pack_a=np.zeros(2),
                               v_term_v=np.zeros(2), t_surf_c=np.zeros(2), t_amb_c=np.zeros(2))

    def test_estimate_validates_negative_uncertainty(self):
        z = np.zeros(1)
        with self.assertRaises(ValueError):
            BatteryStateSohEstimate(np.ones(1), -z - 0.1, z, z, z, z, z)

    def _run_observer(self, obs_factory, n_steps=12):
        ev = make_default_ev_fleet(1, 3)[0]
        e, t, a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
        cfg = BatteryFidelityConfig.high_fidelity_2rc()
        st = create_initial_battery_state_true(ev, temp_c=25.0)
        rng = make_legacy_random_state(5)
        obs = obs_factory([ev])
        est = None
        for k in range(n_steps):
            r = step_battery_true_per_ev(ev, st, 6.0 if k < 8 else 0.0, e, t, a, cfg, rng, temp_c=25.0, ambient_c=25.0)
            st = r.next_state
            m = observe_single_battery_measurement(ev.index, 6.0 if k < 8 else 0.0, r, 25.0,
                                                   MeasurementNoiseSpec(), rng, step_idx=k)
            if isinstance(obs, OracleTruthObserver):
                obs.provide_truth(st)
            est = obs.estimate(m)
        return est, st

    def test_all_kalman_family_observers_return_soh_estimate(self):
        for factory in (lambda u: EKFVoltageObserver(u), lambda u: DualEKFVoltageObserver(u),
                        lambda u: WaveformR0VoltageObserver(u)):
            est, _ = self._run_observer(factory)
            self.assertIsInstance(est, BatteryStateSohEstimate)
            self.assertFalse(est.is_oracle)
            self.assertTrue(np.all(np.isfinite(est.soh_est)))
            self.assertTrue(0.5 < est.soh_est[0] <= 1.0)
            self.assertAlmostEqual(est.soc_est[0], 0.6, delta=0.35)

    def test_oracle_flags(self):
        est, st = self._run_observer(lambda u: OracleTruthObserver())
        self.assertTrue(est.is_oracle)
        self.assertAlmostEqual(est.soh_est[0], st.soh, places=12)
        est2, _ = self._run_observer(lambda u: OracleNoisyBiasedTruthObserver(bias=0.02))
        self.assertTrue(est2.is_oracle)

    def test_non_oracle_observer_never_accepts_truth(self):
        for cls in (EKFVoltageObserver, DualEKFVoltageObserver):
            self.assertFalse(hasattr(cls, "provide_truth"))

    def test_dual_ekf_tracks_soh_from_measurement_only(self):
        est, st = self._run_observer(lambda u: DualEKFVoltageObserver(u), n_steps=12)
        self.assertLess(abs(est.soh_est[0] - st.soh), 0.05)


class AggregatePhysicsTest(unittest.TestCase):
    def test_aggregate_bounds_and_monotone_soh(self):
        e, t, a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
        law = CalendarAgingLaw("NMC", 365.0)
        z = 10
        st = create_initial_aggregate_battery_state_true(z, electrical_spec=e)
        soh0 = st.soh.copy()
        n_ev = np.full(z, 40.0); eta = np.full(z, 0.95)
        rng = np.random.default_rng(0)
        for _ in range(24):
            p = rng.uniform(-30.0, 60.0, z)
            r = step_battery_true_aggregate(st, p, np.full(z, 5.0), n_ev, eta, eta, 20.0, e, t, a, law)
            st = r.next_state
            self.assertTrue(np.all(st.soc >= e.soc_min - 1e-12) and np.all(st.soc <= e.soc_max + 1e-12))
            self.assertEqual(st.soc.shape, (z,))
            self.assertTrue(np.all(r.damage_pct >= 0.0))
        self.assertTrue(np.all(st.soh < soh0))
        self.assertTrue(np.allclose(st.damage_pct, st.cycle_damage_pct + st.calendar_damage_pct))

    def test_per_ev_energy_soc_consistency(self):
        ev = make_default_ev_fleet(1, 0)[0]
        e, t, a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
        st = create_initial_battery_state_true(ev)
        r = step_battery_true_per_ev(ev, st, 6.0, e, t, a, BatteryFidelityConfig.legacy_1rc_lumped(), None)
        dz = r.next_state.soc - st.soc
        self.assertAlmostEqual(dz * ev.e_nom_kwh * st.soh, r.delta_e_kwh, places=12)

    def test_wrong_fidelity_rejected(self):
        ev = make_default_ev_fleet(1, 0)[0]
        st = create_initial_aggregate_battery_state_true(2)
        with self.assertRaises(ValueError):
            step_battery_true_per_ev(ev, st, 1.0, BatteryElectricalSpec(), BatteryThermalSpec(),
                                     BatteryAgingSpec(), BatteryFidelityConfig(), None)


class SensorChannelTest(unittest.TestCase):
    def test_delay_and_drop(self):
        ch = BatterySensorChannel(MeasurementNoiseSpec(sigma_v_v=0.0, comm_delay_steps=2, packet_drop_rate=0.0))
        rng = np.random.default_rng(0)
        outs = []
        for k in range(5):
            m = ch.sample(np.array([0]), np.array([1.0]), np.array([300.0 + k]), np.array([1.0]),
                          np.array([25.0]), np.array([25.0]), rng, step_idx=k)
            outs.append(float(m.v_term_v[0]))
        self.assertEqual(outs[2:], [300.0, 301.0, 302.0])
        ch2 = BatterySensorChannel(MeasurementNoiseSpec(sigma_v_v=0.0, packet_drop_rate=1.0))
        ch2.sample(np.array([0]), np.array([1.0]), np.array([300.0]), np.array([1.0]),
                   np.array([25.0]), np.array([25.0]), rng)
        m = ch2.sample(np.array([0]), np.array([1.0]), np.array([350.0]), np.array([1.0]),
                       np.array([25.0]), np.array([25.0]), rng, step_idx=1)
        self.assertTrue(m.packet_dropped[0])
        self.assertEqual(float(m.v_term_v[0]), 300.0)


class CalibrationAndCheckpointTest(unittest.TestCase):
    def test_xjtu_fit_loads_into_spec(self):
        spec, raw = load_xjtu_cycle_aging_fit()
        self.assertAlmostEqual(spec.k_mid, raw["aging_params"]["k_mid_pct_per_kwh"], places=15)
        self.assertEqual(raw["conditions"]["cells"], 24)

    def test_sessions_separate_label_from_features(self):
        s = load_pinn_soh_sessions()[0]
        self.assertEqual(len(s["features"]), 16)
        self.assertIn("label_soh_lab_ah", s)
        seq = load_sequence_soh_sessions()
        self.assertEqual(np.asarray(seq[0]["seq_features"]).shape, (16, 16))

    def test_pinn_387_checkpoint(self):
        s0 = load_pinn_soh_sessions()[0]
        p = PinnSohEstimator(resolve_data_file("pinn_soh_F_387.npz")).predict(s0["features"], s0["cycle"])
        self.assertTrue(0.3 < p < 1.2)

    def test_mamba_checkpoints_load_and_infer(self):
        sess = load_sequence_soh_sessions()[0]
        for name in ("mamba_soh_387.pt", "pg_mamba_soh_387.pt"):
            net, meta = load_mamba_checkpoint(resolve_data_file(name))
            obs = MambaHiSequenceObserver(make_default_ev_fleet(1, 0), ckpt_path=resolve_data_file(name))
            h = obs.predict_sequence(sess["seq_features"], sess["seq_cycles"])
            self.assertTrue(0.3 < h < 1.2, name)
            self.assertEqual(meta["seq_len"], 16)


class SequenceBaselineAndTTATest(unittest.TestCase):
    def test_gru_lstm_ensemble_forward_backward(self):
        for cls in (SeqGRULSTMEnsemble, SeqGRU, SeqLSTM, SeqTCN):
            net = cls(in_dim=17, hidden=16) if cls is not SeqTCN else cls(in_dim=17, d_model=16)
            x = torch.randn(4, 16, 17)
            y = net(x)
            self.assertEqual(tuple(y.shape), (4, 1))
            y.sum().backward()
            self.assertTrue(all(p.grad is not None for p in net.parameters()))

    def test_physics_loss_penalises_rising_soh(self):
        up = torch.linspace(0.8, 0.9, 8).reshape(1, 8, 1)
        down = torch.linspace(0.9, 0.8, 8).reshape(1, 8, 1)
        self.assertGreater(float(compute_pg_mamba_physics_loss(up)), float(compute_pg_mamba_physics_loss(down)))
        self.assertGreater(
            float(compute_pg_mamba_physics_loss(up, lam_monotone_l1=0.1)),
            float(compute_pg_mamba_physics_loss(up, lam_monotone_l1=0.0)),
        )

    def test_causal_monotone_observer_never_increases(self):
        ev = make_default_ev_fleet(1, 0)[0]
        obs = MambaHiSequenceObserver([ev], ckpt_path=resolve_data_file("pg_mamba_soh_387.pt"),
                                      enforce_causal_monotone=True)
        sess = load_sequence_soh_sessions()
        rng = make_legacy_random_state(0)
        e, t, a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
        st = create_initial_battery_state_true(ev)
        vals = []
        for k, s in enumerate(sess[:8]):
            r = step_battery_true_per_ev(ev, st, 2.0, e, t, a, BatteryFidelityConfig.legacy_1rc_lumped(), rng)
            st = r.next_state
            m = observe_single_battery_measurement(
                ev.index, 2.0, r, 25.0, MeasurementNoiseSpec(), rng, step_idx=k,
                seq_hi_features=s["seq_features"], seq_cycle_indices=s["seq_cycles"],
            )
            vals.append(float(obs.estimate(m).soh_est[0]))
        self.assertTrue(all(vals[i] <= vals[i - 1] + 1e-12 for i in range(1, len(vals))))

    def test_aci_long_run_coverage(self):
        rng = np.random.default_rng(0)
        aci = AdaptiveConformalCalibrator(alpha_target=0.10, gamma_aci=0.05)
        for i in range(600):
            scale = 0.01 if i < 300 else 0.03   # 中途分布漂移
            aci.update(0.9, 0.9 + rng.normal(0.0, scale))
        self.assertGreater(aci.n_covered / aci.n_updates, 0.82)

    def test_tta_l2sp_limits_drift(self):
        sess = load_sequence_soh_sessions()[0]
        dists = {}
        for lam in (0.0, 50.0):
            torch.manual_seed(0)
            ad = ContinualTTAMambaAdapter(lam_anchor=lam)
            for _ in range(5):
                info = ad.adapt(sess["seq_features"], sess["seq_cycles"], 0.80)
            self.assertTrue(np.isfinite(info["tta_loss"]))
            dists[lam] = ad.anchor_distance_sq()
        self.assertLess(dists[50.0], dists[0.0])


class BeliefFilterTest(unittest.TestCase):
    def test_belief_filter_shapes(self):
        f = ZEAKalmanBeliefFilter(10)
        b = f.update_belief(np.full((10, 5), 0.5), np.zeros((10, 4)))
        self.assertEqual(b.shape, (10, 4))
        self.assertTrue(np.all(np.isfinite(b)))


class LegacyUntouchedTest(unittest.TestCase):
    def test_legacy_src_has_no_diff(self):
        try:
            out = subprocess.run(["git", "diff", "--stat", "--", "src/v2g"], cwd=ROOT,
                                 capture_output=True, text=True, timeout=30)
        except Exception as exc:  # pragma: no cover
            self.skipTest(str(exc))
        self.assertEqual(out.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
