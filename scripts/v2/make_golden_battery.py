"""使用 v2g.battery 基线模块生成电池对拍 golden 数据（输入与输出一并落盘）。

输出：tests/v2/golden/golden_v1_battery_cases.json（入库，供 tests/v2/test_battery_p1.py 读取）。
运行（PYTHONPATH 指向本工作树 src，以导入 v2g 包）：
    $env:PYTHONPATH='E:\\papers\\v2g-twin-refactor\\src'
    E:\\papers\\v2g-twin\\.venv\\Scripts\\python.exe scripts/v2/make_golden_battery.py
"""

import dataclasses
import json
from pathlib import Path

import numpy as np

from v2g.battery import twin as T
from v2g.battery.calendar_aging import CalendarAgingModel
from v2g.battery.pinn import PinnSoh
from v2g.battery.soh import load_soh_sessions
from v2g.core.model import AgingParams, BatteryParams, EVState, TwinState, make_fleet

OUT = Path(__file__).resolve().parents[2] / "tests" / "v2" / "golden" / "golden_v1_battery_cases.json"


def state_dict(st: EVState) -> dict:
    """EVState 转可序列化字典。"""
    return {k: float(v) for k, v in dataclasses.asdict(st).items()}


def main() -> None:
    p, ag = BatteryParams(), AgingParams()
    ev = make_fleet(1, 0)[0]
    ev_dict = {k: float(v) for k, v in dataclasses.asdict(ev).items()}
    cases = {"ev": ev_dict}

    # 案例 1：1RC + 单节点热
    in1 = dict(p_ac=6.0, temp_c=30.0, ambient_c=30.0, rng_seed=10, init_temp_c=25.0)
    st0, _ = T.initial_states(ev, np.random.RandomState(0), in1["init_temp_c"], p)  # 初始真值含 sei_rel 初值
    s1, u1, pdc1, de1, dmg1, cdeg1 = T.step_true(
        ev, st0, in1["p_ac"], p, ag, np.random.RandomState(in1["rng_seed"]),
        temp_c=in1["temp_c"], thermal=True, ambient_c=in1["ambient_c"])
    cases["c1_1rc_lumped"] = {"inputs": in1, "outputs": {
        "u_meas": float(u1), "p_dc": float(pdc1), "delta_e": float(de1), "dmg": float(dmg1),
        "c_deg": float(cdeg1), "state": state_dict(s1)}}

    # 案例 2：2RC + 迟滞 + 双节点热 + 非线性老化 + 潜伏析锂
    in2 = dict(p_ac=6.0, temp_c=10.0, ambient_c=10.0, rng_seed=11, init_temp_c=25.0)
    st0, _ = T.initial_states(ev, np.random.RandomState(0), in2["init_temp_c"], p)
    s2, u2, pdc2, de2, dmg2, cdeg2 = T.step_true(
        ev, st0, in2["p_ac"], p, ag, np.random.RandomState(in2["rng_seed"]),
        temp_c=in2["temp_c"], thermal=True, ambient_c=in2["ambient_c"], two_node_thermal=True,
        nonlinear_aging=True, dynamic_ecm=True, latent_aging=True)
    cases["c2_2rc_full"] = {"inputs": in2, "outputs": {
        "u_meas": float(u2), "p_dc": float(pdc2), "delta_e": float(de2), "dmg": float(dmg2),
        "c_deg": float(cdeg2), "state": state_dict(s2)}}

    # 案例 3：EKF（输入电压取案例 1 量测）
    in3 = dict(init_rng_seed=0, init_temp_c=25.0, p_ac=6.0, h_est=0.95, u_meas=float(u1))
    _, tw = T.initial_states(ev, np.random.RandomState(in3["init_rng_seed"]), in3["init_temp_c"], p)
    e = T.ekf_step(ev, tw, in3["p_ac"], in3["h_est"], in3["u_meas"], p)
    cases["c3_ekf"] = {"inputs": in3, "outputs": {"z_hat": float(e.z_hat), "v_rc_hat": float(e.v_rc_hat)}}

    # 案例 4：Dual-EKF（输入电压取案例 2 量测，t_core_est=10）
    in4 = dict(init_rng_seed=0, init_temp_c=25.0, p_ac=6.0, h_prior=0.95, u_meas=float(u2), t_core_est=10.0)
    _, tw = T.initial_states(ev, np.random.RandomState(in4["init_rng_seed"]), in4["init_temp_c"], p)
    d = T.dual_ekf_step(ev, tw, in4["p_ac"], in4["h_prior"], in4["u_meas"], p, t_core_est=in4["t_core_est"])
    cases["c4_dual_ekf"] = {"inputs": in4, "outputs": {
        "z_hat": float(d.z_hat), "r0_hat": float(d.r0_hat), "h_cap_hat": float(d.h_cap_hat)}}

    # 案例 5：Stanford 日历老化
    in5 = dict(soc=0.65, temp_c=32.0, age_days=365.0)
    cases["c5_calendar"] = {"inputs": in5, "outputs": {
        chem: float(CalendarAgingModel(chem, in5["age_days"]).rate_pct_per_hour(
            in5["soc"], in5["temp_c"], in5["age_days"])) for chem in ("NMC", "LFP", "NCA", "LCO")}}

    # 案例 6：PINN 会话 0
    s0 = load_soh_sessions()[0]
    cases["c6_pinn_session0"] = {"inputs": {"features": s0["features"], "cycle": s0["cycle"]},
                                 "outputs": {"pred": float(PinnSoh().predict(s0["features"], s0["cycle"]))}}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print("golden written:", OUT)


if __name__ == "__main__":
    main()
