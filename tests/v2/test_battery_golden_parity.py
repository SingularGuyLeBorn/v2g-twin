"""P1 电池孪生：与冻结 v1 的精确数值对拍（入库 golden，输入与输出均来自 make_golden_battery.py）。"""

import json
import unittest
from pathlib import Path

import numpy as np

from v2g_v2.core import make_legacy_random_state
from v2g_v2.problem.battery import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryFidelityConfig,
    BatteryThermalSpec,
    CalendarAgingLaw,
    create_initial_battery_state_true,
    load_pinn_soh_sessions,
    make_default_ev_fleet,
    step_battery_true_per_ev,
)
from v2g_v2.solvers.estimation import PinnSohEstimator, dual_ekf_step, ekf_step, initial_kalman_twin_state

GOLDEN = Path(__file__).resolve().parent / "golden" / "golden_v1_battery_cases.json"
ATOL = 1e-10


class GoldenParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = json.loads(GOLDEN.read_text(encoding="utf-8"))
        cls.e, cls.t, cls.a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
        cls.ev = make_default_ev_fleet(1, 0)[0]

    def _close(self, got, want, name):
        self.assertLess(abs(float(got) - float(want)), ATOL, f"{name}: {got} vs {want}")

    def _step(self, case, cfg):
        i = case["inputs"]
        st = create_initial_battery_state_true(self.ev, temp_c=i["init_temp_c"])
        rng = make_legacy_random_state(i["rng_seed"])
        r = step_battery_true_per_ev(self.ev, st, i["p_ac"], self.e, self.t, self.a, cfg, rng,
                                     temp_c=i["temp_c"], ambient_c=i["ambient_c"])
        u = r.u_true_v + rng.normal(0.0, 0.5)
        o = case["outputs"]
        self._close(u, o["u_meas"], "u_meas")
        self._close(r.p_dc_kw, o["p_dc"], "p_dc")
        self._close(r.delta_e_kwh, o["delta_e"], "delta_e")
        self._close(r.damage_pct, o["dmg"], "dmg")
        self._close(r.marginal_c_deg_cny_kwh, o["c_deg"], "c_deg")
        s, w = r.next_state, o["state"]
        for mine, key in [(s.soc, "z"), (s.v_rc1, "v_rc"), (s.soh, "h"), (s.t_surf_c, "temp_c"),
                          (s.t_core_c, "t_core_c"), (s.dod_acc, "dod_acc"), (s.v_rc2, "v_rc2"),
                          (s.s_hys, "s_hys"), (s.r0_eff_ohm, "r0_eff"), (s.latent_dmg_pct, "latent_dmg_pct"),
                          (s.sei_rel, "sei_rel"), (s.damage_pct, "damage_pct")]:
            self._close(mine, w[key], key)

    def test_fleet_matches_v1(self):
        for k, v in self.g["ev"].items():
            if k in ("index", "bus"):
                continue
            self._close(getattr(self.ev, k), v, k)

    def test_1rc_lumped_step(self):
        self._step(self.g["c1_1rc_lumped"], BatteryFidelityConfig.legacy_1rc_lumped())

    def test_2rc_full_step(self):
        self._step(self.g["c2_2rc_full"], BatteryFidelityConfig.high_fidelity_2rc())

    def _twin(self, i):
        return initial_kalman_twin_state(self.ev, make_legacy_random_state(i["init_rng_seed"]), self.e)

    def test_ekf_parity(self):
        c = self.g["c3_ekf"]; i = c["inputs"]
        tw = ekf_step(self.ev, self._twin(i), i["p_ac"], i["h_est"], i["u_meas"], self.e)
        self._close(tw.z_hat, c["outputs"]["z_hat"], "z_hat")
        self._close(tw.v_rc1_hat, c["outputs"]["v_rc_hat"], "v_rc_hat")

    def test_dual_ekf_parity(self):
        c = self.g["c4_dual_ekf"]; i = c["inputs"]
        tw = dual_ekf_step(self.ev, self._twin(i), i["p_ac"], i["h_prior"], i["u_meas"], self.e,
                           t_core_est_c=i["t_core_est"])
        self._close(tw.z_hat, c["outputs"]["z_hat"], "z_hat")
        self._close(tw.r0_hat_ohm, c["outputs"]["r0_hat"], "r0_hat")
        self._close(tw.h_cap_hat, c["outputs"]["h_cap_hat"], "h_cap_hat")

    def test_calendar_parity(self):
        c = self.g["c5_calendar"]; i = c["inputs"]
        for chem, want in c["outputs"].items():
            got = CalendarAgingLaw(chem, i["age_days"]).rate_pct_per_hour(i["soc"], i["temp_c"], i["age_days"])
            self._close(got, want, chem)

    def test_pinn_session0_parity(self):
        c = self.g["c6_pinn_session0"]
        s0 = load_pinn_soh_sessions()[0]
        np.testing.assert_allclose(s0["features"], c["inputs"]["features"], atol=0, rtol=0)
        self._close(PinnSohEstimator().predict(c["inputs"]["features"], c["inputs"]["cycle"]),
                    c["outputs"]["pred"], "pinn")


if __name__ == "__main__":
    unittest.main()
