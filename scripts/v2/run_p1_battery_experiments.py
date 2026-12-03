"""P1 电池建模实验 E0–E5（独立验证电池孪生模块）。

E0 数据与物理门禁：golden 对拍、387 芯清点、标定拟合摘要、守恒检查
E1 状态估计：EKF / Dual-EKF / 在线波形 在 2RC+迟滞真值（含电芯个体离散）上的跟踪
E2 保真度消融：1RC vs 2RC+迟滞、集总 vs 双节点热、老化模型开关的影响
E3 SOH 估计：387 芯同口径训练 6 个序列模型 + 评测 4 个已发布权重（PINN-24/387、Mamba、PG-Mamba）
E4 迁移与不确定度：留一实验室零样本 → 持续 TTA（L2-SP）→ Split Conformal vs ACI 覆盖率
E5 365 天老化曲面：Stanford 日历老化曲面、分箱循环折寿价曲面、10 区聚合车队全年轨迹

输出目录 results/v2/p1_battery/：e0..e5 JSON、history/*.csv（逐 epoch 训练过程）、ckpt/、p1_summary.md。
用法：
  python scripts/v2/run_p1_battery_experiments.py [--only E1,E3] [--use-cache] [--retrain]
        [--epochs 12] [--lolo-epochs 8] [--device auto] [--swanlab] [--quick]
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from v2g_v2.core import (
    EpochHistoryLogger,
    RESULTS_DIR,
    TrainingProgressMonitor,
    make_legacy_random_state,
    resolve_data_file,
)
from v2g_v2.problem.battery import (
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryFidelityConfig,
    BatteryThermalSpec,
    CalendarAgingLaw,
    MeasurementNoiseSpec,
    compute_binned_aging_rate,
    create_initial_aggregate_battery_state_true,
    create_initial_battery_state_true,
    inspect_nature2024_387_inventory,
    load_nature2024_cells,
    load_stanford_calendar_aging_fit,
    load_xjtu_cycle_aging_fit,
    make_default_ev_fleet,
    observe_single_battery_measurement,
    split_cells_stratified,
    step_battery_true_aggregate,
    step_battery_true_per_ev,
)
from v2g_v2.solvers.estimation import (
    ContinualTTAMambaAdapter,
    DualEKFVoltageObserver,
    EKFVoltageObserver,
    MambaSohNet,
    PinnSohEstimator,
    SeqCNN1D,
    SeqGRU,
    SeqGRULSTMEnsemble,
    SeqLSTM,
    SeqMLP,
    SeqTCN,
    SeqTransformer,
    SplitConformalCalibrator,
    WaveformR0VoltageObserver,
    build_sequence_input,
    load_mamba_checkpoint,
)

OUT_DIR = RESULTS_DIR / "v2" / "p1_battery"
SEQ_LEN = 16
MONO_TOL = 1e-4  # 单调违约判定容差（SOH 预测相邻上升超过该值计一次违约）


# ----------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------
def jsonable(obj: Any) -> Any:
    """递归转换 numpy 类型为 JSON 可序列化对象。"""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def save_json(name: str, data: Dict[str, Any]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.json"
    path.write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_cached(name: str) -> Optional[Dict[str, Any]]:
    path = OUT_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class SwanLogger:
    """可选 SwanLab 上报（未启用时静默）。"""

    def __init__(self, enabled: bool, run_name: str) -> None:
        self.run = None
        if enabled:
            import swanlab
            swanlab.init(project="v2g-twin", experiment_name=run_name)
            self.run = swanlab

    def log(self, data: Dict[str, float], step: int) -> None:
        if self.run is not None:
            self.run.log(data, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


# ----------------------------------------------------------------------
# E0 数据与物理门禁
# ----------------------------------------------------------------------
def run_e0(args: argparse.Namespace) -> Dict[str, Any]:
    golden_path = Path(__file__).resolve().parents[2] / "tests" / "v2" / "golden" / "golden_v1_battery_cases.json"
    g = json.loads(golden_path.read_text(encoding="utf-8"))
    e, t, a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
    ev = make_default_ev_fleet(1, 0)[0]

    def step(case: Dict[str, Any], cfg: BatteryFidelityConfig) -> float:
        i, o = case["inputs"], case["outputs"]
        st = create_initial_battery_state_true(ev, temp_c=i["init_temp_c"])
        rng = make_legacy_random_state(i["rng_seed"])
        r = step_battery_true_per_ev(ev, st, i["p_ac"], e, t, a, cfg, rng, temp_c=i["temp_c"], ambient_c=i["ambient_c"])
        u = r.u_true_v + rng.normal(0.0, 0.5)
        return float(max(abs(u - o["u_meas"]), abs(r.damage_pct - o["dmg"]),
                         abs(r.next_state.soh - o["state"]["h"]), abs(r.next_state.sei_rel - o["state"]["sei_rel"])))

    parity = {
        "case1_1rc_lumped_max_abs_diff": step(g["c1_1rc_lumped"], BatteryFidelityConfig.legacy_1rc_lumped()),
        "case2_2rc_full_max_abs_diff": step(g["c2_2rc_full"], BatteryFidelityConfig.high_fidelity_2rc()),
    }

    # 单车守恒：多步充放电后 ΔSOC·e_nom·SOH 与累计接纳能量一致
    st = create_initial_battery_state_true(ev, temp_c=25.0)
    cfg = BatteryFidelityConfig.high_fidelity_2rc()
    rng = make_legacy_random_state(0)
    soc0, e_sum, drift = st.soc, 0.0, 0.0
    for k in range(96):
        p = 6.0 if k < 30 else (-4.0 if k < 40 else 0.0)
        r = step_battery_true_per_ev(ev, st, p, e, t, a, cfg, rng, temp_c=25.0, ambient_c=25.0)
        drift = max(drift, abs((r.next_state.soc - st.soc) * ev.e_nom_kwh * st.soh - r.delta_e_kwh))
        e_sum += r.delta_e_kwh
        st = r.next_state
    conservation = {"max_step_energy_residual_kwh": drift, "net_energy_kwh": e_sum, "soc_start": soc0, "soc_end": st.soc}

    xjtu_spec, xjtu_raw = load_xjtu_cycle_aging_fit()
    cal_summary: Dict[str, Any] = {}
    _, cal_raw = load_stanford_calendar_aging_fit("NMC")
    for chem, v in cal_raw["by_chemistry"].items():
        cal_summary[chem] = {"cells": v["cells"], "points": v["points"], "r2": v["fit"]["r2"],
                             "rmse_pct": v["fit"]["rmse_pct"], **{k: v["params"][k] for k in v["params"]}}
    inv = inspect_nature2024_387_inventory()
    return {
        "experiment": "E0 数据与物理门禁",
        "parity_vs_v1": parity,
        "energy_conservation": conservation,
        "xjtu_cycle_aging": {"k_mid_pct_per_kwh": xjtu_spec.k_mid, "k_low": xjtu_spec.k_low, "k_high": xjtu_spec.k_high,
                             "cells": xjtu_raw["conditions"]["cells"], "slope_median": xjtu_raw["fit"]["slope_median"],
                             "r2_median": xjtu_raw["fit"]["r2_median"]},
        "stanford_calendar": cal_summary,
        "inventory_387": inv,
    }


# ----------------------------------------------------------------------
# E1 状态估计跟踪
# ----------------------------------------------------------------------
def _e1_v2g_profile(n_steps: int) -> List[float]:
    """动态多脉冲 V2G 充放工况，使 SOC 在 [0.25, 0.90] 区间内持续往复激励。"""
    prof = []
    for s in range(n_steps):
        if s < 14:
            prof.append(5.5)     # 快充上行
        elif s < 22:
            prof.append(0.0)     # 静置弛豫
        elif s < 40:
            prof.append(-5.5)    # V2G 反向放电
        elif s < 48:
            prof.append(0.0)     # 静置弛豫
        elif s < 68:
            prof.append(5.0)     # 再次补电
        elif s < 82:
            prof.append(-4.0)    # 晚高峰 V2G 调峰
        else:
            prof.append(2.0)     # 离站前缓充
    return prof


def _run_e1_single_noise(sigma_v_v: float, args: argparse.Namespace) -> Dict[str, Any]:
    e, t, a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
    cfg = BatteryFidelityConfig.high_fidelity_2rc()
    noise = MeasurementNoiseSpec(sigma_v_v=float(sigma_v_v))
    ambient_c, soh_prior = 12.0, 0.95  # 冷环境放大内阻差异；观测器对 SOH 的先验统一为标称 0.95
    n_steps, n_ev, seeds = 96, args.e1_n_ev, list(range(args.e1_seeds))
    p_profile = _e1_v2g_profile(n_steps)
    observers = {
        "EKF-Voltage": lambda u, rng: EKFVoltageObserver([u], soh_prior=soh_prior, rng=rng),
        "DualEKF-Voltage": lambda u, rng: DualEKFVoltageObserver([u], soh_prior=soh_prior, rng=rng),
        "WaveformR0-Voltage": lambda u, rng: WaveformR0VoltageObserver([u], soh_prior=soh_prior, rng=rng),
    }
    agg: Dict[str, Dict[str, List[float]]] = {
        k: {"soc_rmse": [], "r0_rmse_mohm": [], "r0_mape_pct": [], "soh_rmse": []} for k in observers
    }
    agg["Prior-Only"] = {"soc_rmse": [], "r0_rmse_mohm": [], "r0_mape_pct": [], "soh_rmse": []}
    scatter: Dict[str, List[float]] = {"r0_true": [], "r_cell_mult": [], **{f"r0_{k}": [] for k in observers}}
    example: Dict[str, Any] = {}
    monitor = TrainingProgressMonitor(f"E1(σV={sigma_v_v})", len(seeds) * n_ev, enabled=not args.quiet)
    done = 0
    for seed in seeds:
        rng_fleet = np.random.RandomState(1000 + seed)
        fleet = make_default_ev_fleet(n_ev, seed)
        for ev0 in fleet:
            r_mult = float(np.clip(np.exp(rng_fleet.normal(0.0, 0.25)), 0.6, 1.8))
            h0 = float(rng_fleet.uniform(0.80, 0.95))
            ev_true = dataclasses.replace(ev0, h0=h0)
            ev_pub = dataclasses.replace(ev0, h0=soh_prior)
            st = create_initial_battery_state_true(ev_true, temp_c=ambient_c, r_cell_mult=r_mult)
            rng_phys = make_legacy_random_state(seed * 997 + ev0.index)
            obs = {k: f(ev_pub, make_legacy_random_state(seed * 31 + ev0.index)) for k, f in observers.items()}
            traj: Dict[str, List[float]] = {"soc_true": [], "r0_true": [], "soh_true": [], "v_meas": []}
            for k in obs:
                traj[f"soc_{k}"], traj[f"r0_{k}"], traj[f"soh_{k}"] = [], [], []
            for step in range(n_steps):
                p_ac = p_profile[step]
                r = step_battery_true_per_ev(ev_true, st, p_ac, e, t, a, cfg, rng_phys, temp_c=ambient_c, ambient_c=ambient_c)
                st = r.next_state
                m = observe_single_battery_measurement(ev_true.index, p_ac, r, ambient_c, noise, rng_phys, step_idx=step)
                traj["soc_true"].append(float(st.soc)); traj["r0_true"].append(float(st.r0_eff_ohm))
                traj["soh_true"].append(float(st.soh)); traj["v_meas"].append(float(m.v_term_v[0]))
                for k, o in obs.items():
                    est = o.estimate(m)
                    traj[f"soc_{k}"].append(float(est.soc_est[0])); traj[f"r0_{k}"].append(float(est.r0_est_ohm[0]))
                    traj[f"soh_{k}"].append(float(est.soh_est[0]))
            soc_true = np.asarray(traj["soc_true"]); r0_true = np.asarray(traj["r0_true"])
            soh_true = np.asarray(traj["soh_true"])
            for k in obs:
                soc_e = np.asarray(traj[f"soc_{k}"])
                r0_e = np.asarray(traj[f"r0_{k}"])
                soh_e = np.asarray(traj[f"soh_{k}"])
                agg[k]["soc_rmse"].append(float(np.sqrt(np.mean((soc_e - soc_true) ** 2))))
                agg[k]["r0_rmse_mohm"].append(float(np.sqrt(np.mean((r0_e[n_steps // 2:] - r0_true[n_steps // 2:]) ** 2)) * 1000.0))
                agg[k]["r0_mape_pct"].append(float(100.0 * np.mean(np.abs(r0_e[n_steps // 2:] - r0_true[n_steps // 2:]) / r0_true[n_steps // 2:])))
                agg[k]["soh_rmse"].append(float(np.sqrt(np.mean((soh_e[n_steps // 2:] - soh_true[n_steps // 2:]) ** 2))))
                scatter[f"r0_{k}"].append(float(r0_e[-1]))
            agg["Prior-Only"]["soh_rmse"].append(float(np.sqrt(np.mean((soh_prior - soh_true[n_steps // 2:]) ** 2))))
            scatter["r0_true"].append(float(r0_true[-1])); scatter["r_cell_mult"].append(r_mult)
            if seed == 0 and ev0.index == 0:
                example = {k: v for k, v in traj.items()}
                example.update({"r_cell_mult": r_mult, "h0_true": h0, "p_ac_profile": p_profile})
            done += 1
            monitor.update(done)
    summary = {k: {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in d.items() if len(v) > 0}
               for k, d in agg.items()}
    corr = {k: float(np.corrcoef(scatter["r0_true"], scatter[f"r0_{k}"])[0, 1]) for k in observers}
    return {"sigma_v_v": sigma_v_v, "summary": summary, "r0_identification_corr": corr,
            "scatter": scatter, "example": example}


def run_e1(args: argparse.Namespace) -> Dict[str, Any]:
    main_res = _run_e1_single_noise(0.15, args)  # 典型车规 BMS 电压精度 (0.15 V)
    stress_res = _run_e1_single_noise(0.50, args)  # 高噪声压力测试 (0.50 V)
    return {
        "experiment": "E1 状态估计跟踪",
        "config": {"n_ev": args.e1_n_ev, "seeds": args.e1_seeds, "ambient_c": 12.0,
                   "sigma_v_main_v": 0.15, "sigma_v_stress_v": 0.50, "soh_prior": 0.95,
                   "r_cell_mult_sigma": 0.25, "h0_range": [0.80, 0.95]},
        "summary": main_res["summary"],
        "r0_identification_corr": main_res["r0_identification_corr"],
        "scatter": main_res["scatter"],
        "example": main_res["example"],
        "high_noise_050v": {"summary": stress_res["summary"],
                            "r0_identification_corr": stress_res["r0_identification_corr"]},
    }


# ----------------------------------------------------------------------
# E2 保真度消融
# ----------------------------------------------------------------------
def run_e2(args: argparse.Namespace) -> Dict[str, Any]:
    e, t, a = BatteryElectricalSpec(), BatteryThermalSpec(), BatteryAgingSpec()
    ev = make_default_ev_fleet(1, 0)[0]
    profile = [7.0] * 32 + [0.0] * 8 + [-5.0] * 16 + [0.0] * 40  # 快充 + 静置 + V2G + 静置，共 96 步
    variants = {
        "1RC+Isothermal": BatteryFidelityConfig(ecm_order="1rc", thermal_mode="isothermal"),
        "1RC+Lumped": BatteryFidelityConfig.legacy_1rc_lumped(),
        "2RC-Hys+Lumped": BatteryFidelityConfig(ecm_order="2rc_hys", thermal_mode="lumped_1node"),
        "2RC-Hys+2Node": BatteryFidelityConfig(ecm_order="2rc_hys", thermal_mode="core_surface_2node"),
        "2RC-Hys+2Node+NonlinAging": BatteryFidelityConfig(ecm_order="2rc_hys", thermal_mode="core_surface_2node", nonlinear_aging=True),
        "Full(+LatentPlating)": BatteryFidelityConfig.high_fidelity_2rc(),
        "Full+StanfordCalendar": BatteryFidelityConfig.high_fidelity_2rc(use_calendar_arrhenius=True),
    }
    law = CalendarAgingLaw("NMC", 365.0)
    out: Dict[str, Any] = {}
    ref_v: Optional[np.ndarray] = None
    for temp in (0.0, 25.0, 40.0):
        res: Dict[str, Any] = {}
        volts: Dict[str, np.ndarray] = {}
        for name, cfg in variants.items():
            st = create_initial_battery_state_true(ev, temp_c=temp)
            u, tcore, tsurf, dmg = [], [], [], 0.0
            for p in profile:
                r = step_battery_true_per_ev(ev, st, p, e, t, a, cfg, None, temp_c=temp, ambient_c=temp, calendar_law=law)
                st = r.next_state
                u.append(r.u_true_v); tcore.append(st.t_core_c); tsurf.append(st.t_surf_c); dmg += r.damage_pct
            volts[name] = np.asarray(u)
            res[name] = {"damage_pct_day": dmg, "peak_t_core_c": float(np.max(tcore)),
                         "peak_core_surface_gap_c": float(np.max(np.asarray(tcore) - np.asarray(tsurf))),
                         "final_soh": float(st.soh), "final_latent_pct": float(st.latent_dmg_pct)}
        ref = volts["Full(+LatentPlating)"]
        for name in variants:
            res[name]["voltage_rmse_vs_full_v"] = float(np.sqrt(np.mean((volts[name] - ref) ** 2)))
            res[name]["voltage_max_abs_vs_full_v"] = float(np.max(np.abs(volts[name] - ref)))
        out[f"ambient_{int(temp)}c"] = res
    return {"experiment": "E2 保真度消融", "profile_kw": "7kW x32 / 0 x8 / -5kW x16 / 0 x40（15 min 步）", "results": out}


# ----------------------------------------------------------------------
# E3 / E4 通用：序列窗口、训练、评测
# ----------------------------------------------------------------------
def build_windows(cells: Dict[str, Any], names: Sequence[str], mean: np.ndarray, std: np.ndarray,
                  t_max: float, seq_len: int = SEQ_LEN) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造 (N, L, 17) 输入窗口、(N, L, 1) 逐步 SOH 标签与每窗所属电芯序号。"""
    xs, ys, ids = [], [], []
    for ci, name in enumerate(names):
        x, y = cells[name]["hi"], cells[name]["soh_lab_ah"]
        n = len(y)
        if n < seq_len:
            continue
        xn = (x - mean) / std
        tn = np.clip(np.arange(n, dtype=np.float64) / t_max, 0.0, 1.2).reshape(-1, 1)
        xt = np.concatenate([xn, tn], axis=1)
        idx = np.arange(seq_len)[None, :] + np.arange(n - seq_len + 1)[:, None]
        xs.append(xt[idx].astype(np.float32)); ys.append(y[idx][..., None].astype(np.float32))
        ids.append(np.full(n - seq_len + 1, ci, dtype=np.int32))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def predict_last(model: torch.nn.Module, X: np.ndarray, device: torch.device, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(model(torch.as_tensor(X[s:s + bs], device=device)).detach().cpu().numpy().ravel())
    return np.concatenate(out)


def summarize_predictions(cells: Dict[str, Any], names: Sequence[str], preds_by_cell: Dict[str, np.ndarray],
                          seq_len: int = SEQ_LEN) -> Dict[str, Any]:
    """MAPE（全窗口平均）、RMSE、单调违约率 MVR、按实验室 MAPE。"""
    all_err, all_sq, mvrs, by_lab = [], [], [], {}
    for n in names:
        y = cells[n]["soh_lab_ah"][seq_len - 1:]
        p = preds_by_cell[n]
        err = np.abs(p - y) / np.maximum(y, 1e-6)
        all_err.append(err); all_sq.append((p - y) ** 2)
        mvrs.append(float(np.mean(np.diff(p) > MONO_TOL)) * 100.0 if len(p) > 1 else 0.0)
        by_lab.setdefault(cells[n]["lab"], []).append(float(100.0 * np.mean(err)))
    return {"mape_pct": float(100.0 * np.mean(np.concatenate(all_err))),
            "rmse": float(np.sqrt(np.mean(np.concatenate(all_sq)))),
            "mvr_pct": float(np.mean(mvrs)),
            "mape_by_lab_pct": {k: float(np.mean(v)) for k, v in by_lab.items()},
            "n_cells": len(names)}


def torch_model_predictions(model: torch.nn.Module, cells: Dict[str, Any], names: Sequence[str], mean: np.ndarray,
                            std: np.ndarray, t_max: float, device: torch.device,
                            seq_len: int = SEQ_LEN) -> Dict[str, np.ndarray]:
    out = {}
    for n in names:
        X, _, _ = build_windows(cells, [n], mean, std, t_max, seq_len)
        out[n] = predict_last(model, X, device)
    return out


def torch_latency_ms(model: torch.nn.Module, seq_len: int = SEQ_LEN, reps: int = 30) -> float:
    """单窗口 CPU 推理延迟（ms，代表边缘部署）。"""
    m = model.to("cpu").eval()  # 注意：会把传入模型永久移到 CPU，调用方应在评测完成后再测延迟
    x = torch.randn(1, seq_len, 17)
    with torch.no_grad():
        for _ in range(3):
            m(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            m(x)
    return float((time.perf_counter() - t0) / reps * 1000.0)


def pg_style_loss(model: MambaSohNet, xb: torch.Tensor, yb_seq: torch.Tensor, lam_traj: float,
                  lam_mono: float, lam_smooth: float, lam_mono_l1: float = 0.0) -> torch.Tensor:
    """PG-Mamba 联合损失：末步精度 + 全轨迹 + 单调惩罚(L2+L1铰链) + 差分平滑。"""
    u_seq = model.forward_sequence(xb)
    loss = torch.mean((u_seq[:, -1, :] - yb_seq[:, -1, :]) ** 2)
    if lam_traj > 0:
        loss = loss + lam_traj * torch.mean((u_seq - yb_seq) ** 2)
    du = u_seq[:, 1:, :] - u_seq[:, :-1, :]
    dy = yb_seq[:, 1:, :] - yb_seq[:, :-1, :]
    if lam_mono > 0:
        loss = loss + lam_mono * torch.mean(F.relu(du) ** 2)
    if lam_mono_l1 > 0:
        loss = loss + lam_mono_l1 * torch.mean(F.relu(du))
    if lam_smooth > 0:
        loss = loss + lam_smooth * torch.mean((du - dy) ** 2)
    return loss


MODEL_ZOO: Dict[str, Dict[str, Any]] = {
    "Mamba-Pure": {"build": lambda: MambaSohNet(16, 64, 2, 16), "kind": "mamba", "lam": (0.0, 0.0, 0.0, 0.0)},
    "PG-Mamba": {"build": lambda: MambaSohNet(16, 64, 2, 16), "kind": "mamba", "lam": (0.25, 2.0, 1.0, 0.08)},
    "SeqMLP": {"build": lambda: SeqMLP(SEQ_LEN), "kind": "plain"},
    "SeqCNN1D": {"build": lambda: SeqCNN1D(), "kind": "plain"},
    "SeqTCN": {"build": lambda: SeqTCN(), "kind": "plain"},
    "SeqGRU": {"build": lambda: SeqGRU(), "kind": "plain"},
    "SeqLSTM": {"build": lambda: SeqLSTM(), "kind": "plain"},
    "SeqTransformer": {"build": lambda: SeqTransformer(SEQ_LEN), "kind": "plain"},
    "SeqGRU-LSTM": {"build": lambda: SeqGRULSTMEnsemble(), "kind": "plain"},
}


def train_one_model(name: str, spec: Dict[str, Any], Xtr: np.ndarray, Ytr: np.ndarray, Xva: np.ndarray, Yva: np.ndarray,
                    epochs: int, batch: int, lr: float, seed: int, device: torch.device, hist_csv: Path,
                    swan: SwanLogger, quiet: bool) -> Tuple[torch.nn.Module, List[Dict[str, float]], float]:
    torch.manual_seed(seed)
    model = spec["build"]().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    xtr = torch.as_tensor(Xtr, device=device); ytr = torch.as_tensor(Ytr, device=device)
    n = xtr.size(0)
    rows: List[Dict[str, float]] = []
    monitor = TrainingProgressMonitor(f"E3 {name}", epochs, enabled=not quiet, non_tty_interval_steps=1)
    t_start = time.perf_counter()
    with EpochHistoryLogger(hist_csv, ["epoch", "train_loss", "val_mape_pct", "val_rmse", "epoch_seconds"]) as logger:
        for ep in range(1, epochs + 1):
            model.train()
            t_ep = time.perf_counter()
            perm = torch.randperm(n, device=device)
            tot = 0.0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                xb, yb_seq = xtr[idx], ytr[idx]
                if spec["kind"] == "mamba":
                    loss = pg_style_loss(model, xb, yb_seq, *spec["lam"])
                else:
                    loss = F.mse_loss(model(xb), yb_seq[:, -1, :])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.item()) * len(idx)
            sched.step()
            pv = predict_last(model, Xva, device)
            yv = Yva[:, -1, 0]
            row = {"epoch": ep, "train_loss": tot / n,
                   "val_mape_pct": float(100.0 * np.mean(np.abs(pv - yv) / np.maximum(yv, 1e-6))),
                   "val_rmse": float(np.sqrt(np.mean((pv - yv) ** 2))), "epoch_seconds": time.perf_counter() - t_ep}
            rows.append(row); logger.log(row)
            swan.log({f"{name}/train_loss": row["train_loss"], f"{name}/val_mape_pct": row["val_mape_pct"]}, ep)
            monitor.update(ep, {"loss": row["train_loss"], "val_mape%": row["val_mape_pct"]})
    return model, rows, time.perf_counter() - t_start


def save_ckpt(path: Path, model: MambaSohNet, mean: np.ndarray, std: np.ndarray, t_max: float, d_model: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "seq_len": SEQ_LEN, "feat_dim": 16, "d_model": d_model, "n_layers": 2, "d_state": 16,
                "feat_mean": mean, "feat_std": std, "t_max": t_max}, path)


def pinn_predictions(est: PinnSohEstimator, cells: Dict[str, Any], names: Sequence[str]) -> Dict[str, np.ndarray]:
    out = {}
    for n in names:
        hi = cells[n]["hi"]
        out[n] = np.array([est.predict(hi[i], float(i)) for i in range(SEQ_LEN - 1, len(hi))])
    return out


def run_e3(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    device = ctx["device"]
    cells = ctx["cells"]
    train_names, val_names, test_names = split_cells_stratified(cells)
    all_x = np.concatenate([cells[n]["hi"] for n in train_names])
    mean, std = all_x.mean(axis=0), all_x.std(axis=0) + 1e-8
    t_max = float(max(len(cells[n]["soh_lab_ah"]) - 1 for n in train_names))
    Xtr, Ytr, _ = build_windows(cells, train_names, mean, std, t_max)
    Xva, Yva, _ = build_windows(cells, val_names, mean, std, t_max)
    print(f"[E3] 电芯 train/val/test = {len(train_names)}/{len(val_names)}/{len(test_names)}；训练窗口 {len(Xtr)}", flush=True)
    swan = SwanLogger(args.swanlab, "p1_e3_soh")
    ckpt_dir = OUT_DIR / "ckpt"; hist_dir = OUT_DIR / "history"
    results: Dict[str, Any] = {}
    curves: Dict[str, Any] = {}
    preds_store: Dict[str, Dict[str, np.ndarray]] = {}

    for name, spec in MODEL_ZOO.items():
        ck = ckpt_dir / f"e3_{name}.pt"
        cache_hist = hist_dir / f"e3_{name}.csv"
        model = spec["build"]().to(device)
        if ck.exists() and args.use_cache and not args.retrain:
            model.load_state_dict(torch.load(ck, map_location=device))
            rows = []
            if cache_hist.exists():
                import csv
                rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(cache_hist, encoding="utf-8"))]
            train_s = float("nan")
            print(f"[E3] {name}: 使用缓存权重", flush=True)
        else:
            model, rows, train_s = train_one_model(name, spec, Xtr, Ytr, Xva, Yva, args.epochs, args.batch, args.lr,
                                                   args.seed, device, cache_hist, swan, args.quiet)
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ck)
        preds = torch_model_predictions(model, cells, test_names, mean, std, t_max, device)
        summ = summarize_predictions(cells, test_names, preds)
        summ.update({"train_seconds": train_s, "latency_cpu_ms": torch_latency_ms(model),
                     "params": int(sum(p.numel() for p in model.parameters())), "source": "trained_here"})
        results[name] = summ; curves[name] = rows; preds_store[name] = preds

    # 做法 2：在 PG-Mamba 输出端叠加因果非增包络（独立列报，不与原生网络 MVR 混为一谈）
    mono_preds = {n_cell: np.minimum.accumulate(p_arr) for n_cell, p_arr in preds_store["PG-Mamba"].items()}
    mono_summ = summarize_predictions(cells, test_names, mono_preds)
    mono_summ.update({
        "train_seconds": results["PG-Mamba"]["train_seconds"],
        "latency_cpu_ms": results["PG-Mamba"]["latency_cpu_ms"] + 0.001,
        "params": results["PG-Mamba"]["params"],
        "source": "trained_here+causal_filter",
    })
    results["PG-Mamba+MonoFilter"] = mono_summ; preds_store["PG-Mamba+MonoFilter"] = mono_preds

    # 线性岭回归基线（闭式解，末步 17 维 (16 HI, t)）
    X_lin = np.column_stack([Xtr[:, -1, :], np.ones(len(Xtr), dtype=np.float64)])
    y_lin = Ytr[:, -1, 0].astype(np.float64)
    t_lin0 = time.perf_counter()
    reg_mat = X_lin.T @ X_lin + 10.0 * np.eye(X_lin.shape[1])
    w_ridge = np.linalg.solve(reg_mat, X_lin.T @ y_lin)
    t_lin_train = time.perf_counter() - t_lin0
    ridge_preds = {}
    for n_cell in test_names:
        Xw, _, _ = build_windows(cells, [n_cell], mean, std, t_max)
        ridge_preds[n_cell] = Xw[:, -1, :] @ w_ridge[:-1] + w_ridge[-1]
    ridge_summ = summarize_predictions(cells, test_names, ridge_preds)
    t_l0 = time.perf_counter()
    x_probe = Xw[0, -1, :]
    for _ in range(500):
        _ = float(x_probe @ w_ridge[:-1] + w_ridge[-1])
    ridge_summ.update({"train_seconds": t_lin_train, "latency_cpu_ms": (time.perf_counter() - t_l0) / 500 * 1000.0,
                       "params": int(w_ridge.size), "source": "trained_here"})
    results["Ridge-HI"] = ridge_summ; preds_store["Ridge-HI"] = ridge_preds

    # 已发布权重（不重训，仅评测）
    for name, path in [("PINN-24cell", "pinn_soh_F.npz"), ("PINN-387cell", "pinn_soh_F_387.npz")]:
        est = PinnSohEstimator(resolve_data_file(path))
        preds = pinn_predictions(est, cells, test_names)
        summ = summarize_predictions(cells, test_names, preds)
        t0 = time.perf_counter()
        for _ in range(200):
            est.predict(cells[test_names[0]]["hi"][0], 0.0)
        summ.update({"train_seconds": float("nan"), "latency_cpu_ms": (time.perf_counter() - t0) / 200 * 1000.0,
                     "params": int(sum(w.size + b.size for w, b in est.weights)), "source": f"shipped:{path}"})
        results[name] = summ; preds_store[name] = preds
    for name, path in [("Mamba-387-shipped", "mamba_soh_387.pt"), ("PG-Mamba-387-shipped", "pg_mamba_soh_387.pt")]:
        net, meta = load_mamba_checkpoint(resolve_data_file(path), str(device))
        preds = torch_model_predictions(net, cells, test_names, meta["feat_mean"], meta["feat_std"], meta["t_max"], device)
        summ = summarize_predictions(cells, test_names, preds)
        summ.update({"train_seconds": float("nan"), "latency_cpu_ms": torch_latency_ms(net),
                     "params": int(sum(p.numel() for p in net.parameters())), "source": f"shipped:{path}"})
        results[name] = summ; preds_store[name] = preds

    # 四个实验室各取一个测试电芯的真值/预测轨迹（供轨迹图）
    traj: Dict[str, Any] = {}
    show = ["PG-Mamba", "Mamba-Pure", "SeqGRU-LSTM", "SeqTransformer", "PINN-387cell", "PINN-24cell"]
    for lab in sorted({cells[n]["lab"] for n in test_names}):
        cand = [n for n in test_names if cells[n]["lab"] == lab]
        cand.sort(key=lambda n: -len(cells[n]["soh_lab_ah"]))
        n0 = cand[len(cand) // 2]
        traj[lab] = {"cell": n0, "cycle": list(range(SEQ_LEN - 1, len(cells[n0]["soh_lab_ah"]))),
                     "true": cells[n0]["soh_lab_ah"][SEQ_LEN - 1:],
                     "pred": {m: preds_store[m][n0] for m in show}}
    swan.finish()
    return {"experiment": "E3 SOH 估计（387 芯）", "split": {"train": len(train_names), "val": len(val_names),
                                                              "test": len(test_names)},
            "config": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "seed": args.seed,
                       "seq_len": SEQ_LEN, "mono_tol": MONO_TOL},
            "models": results, "training_curves": curves, "trajectories_4labs": traj}


# ----------------------------------------------------------------------
# E4 迁移与不确定度
# ----------------------------------------------------------------------
def _batch_mape(model: torch.nn.Module, X: np.ndarray, Y: np.ndarray, device: torch.device) -> float:
    p = predict_last(model, X, device)
    y = Y[:, -1, 0]
    return float(100.0 * np.mean(np.abs(p - y) / np.maximum(y, 1e-6)))


def run_e4(args: argparse.Namespace, ctx: Dict[str, Any]) -> Dict[str, Any]:
    device, cells = ctx["device"], ctx["cells"]
    swan = SwanLogger(args.swanlab, "p1_e4_transfer")
    labs = sorted({c["lab"] for c in cells.values()})
    out_labs: Dict[str, Any] = {}
    spec = MODEL_ZOO["PG-Mamba"]
    for lab in labs:
        tr, va, te = split_cells_stratified(cells, holdout_lab=lab)
        all_x = np.concatenate([cells[n]["hi"] for n in tr])
        mean, std = all_x.mean(axis=0), all_x.std(axis=0) + 1e-8
        t_max = float(max(len(cells[n]["soh_lab_ah"]) - 1 for n in tr))
        ck = OUT_DIR / "ckpt" / f"e4_pg_mamba_lolo_{lab.split()[0]}.pt"
        Xtr, Ytr, _ = build_windows(cells, tr, mean, std, t_max)
        Xva, Yva, _ = build_windows(cells, va, mean, std, t_max)
        if ck.exists() and args.use_cache and not args.retrain:
            print(f"[E4] {lab}: 使用缓存留一权重", flush=True)
        else:
            print(f"[E4] 留出 {lab}：训练 PG-Mamba（{len(tr)} 芯，{len(Xtr)} 窗口）", flush=True)
            model, _, _ = train_one_model(f"PG-Mamba-LOLO-{lab.split()[0]}", spec, Xtr, Ytr, Xva, Yva,
                                          args.lolo_epochs, args.batch, args.lr, args.seed, device,
                                          OUT_DIR / "history" / f"e4_lolo_{lab.split()[0]}.csv", swan, args.quiet)
            save_ckpt(ck, model, mean, std, t_max)
        frozen, meta = load_mamba_checkpoint(ck, str(device))
        zs_preds = torch_model_predictions(frozen, cells, te, mean, std, t_max, device)
        zero_shot = summarize_predictions(cells, te, zs_preds)

        # 源域评测窗口（防遗忘与 Split Conformal 校准用）
        rng = np.random.RandomState(args.seed)
        sel = rng.choice(len(Xva), size=min(args.e4_src_windows, len(Xva)), replace=False)
        Xs, Ys = Xva[sel], Yva[sel]
        src_before = _batch_mape(frozen, Xs, Ys, device)
        src_res = np.abs(predict_last(frozen, Xs, device) - Ys[:, -1, 0])
        sc = SplitConformalCalibrator(alpha=0.10); q_split = sc.fit(Ys[:, -1, 0], Ys[:, -1, 0] + src_res)
        sc95 = SplitConformalCalibrator(alpha=0.05); q_split95 = sc95.fit(Ys[:, -1, 0], Ys[:, -1, 0] + src_res)

        # 目标域在线流：每个留出电芯按时间顺序，每隔 stride 个循环到来一个窗口并随后揭示实验室标签
        stream: List[Tuple[np.ndarray, np.ndarray, float]] = []
        pick = te[:: max(1, len(te) // args.e4_cells)][: args.e4_cells]
        for n in pick:
            hi, y = cells[n]["hi"], cells[n]["soh_lab_ah"]
            js = list(range(SEQ_LEN - 1, len(y), args.e4_stride))[: args.e4_max_windows]
            for j in js:
                stream.append((hi[j - SEQ_LEN + 1:j + 1], np.arange(j - SEQ_LEN + 1, j + 1, dtype=float), float(y[j])))
        y_stream = np.array([s[2] for s in stream])
        frozen_stream = np.array([float(np.clip(frozen(torch.as_tensor(build_sequence_input(
            s[0], s[1], SEQ_LEN, mean, std, t_max), dtype=torch.float32, device=device)).item(), 0.0, 1.2)) for s in stream])
        frozen_mape = float(100.0 * np.mean(np.abs(frozen_stream - y_stream) / y_stream))
        split_cov = float(np.mean(np.abs(frozen_stream - y_stream) <= q_split))
        split_cov95 = float(np.mean(np.abs(frozen_stream - y_stream) <= q_split95))

        variants: Dict[str, Any] = {}
        for tag, lam, alpha_t in (("tta_l2sp", args.e4_lam, 0.10),
                                  ("tta_no_anchor", 0.0, 0.10),
                                  ("tta_l2sp_95", args.e4_lam, 0.05)):
            ad = ContinualTTAMambaAdapter(ckpt_path=ck, device=str(device), lam_anchor=lam, alpha_target=alpha_t)
            ad.aci.seed_residuals(Ys[:, -1, 0], Ys[:, -1, 0] + src_res)
            preds, widths = [], []
            monitor = TrainingProgressMonitor(f"E4 {lab.split()[0]} {tag}", len(stream), enabled=not args.quiet)
            for i, (sf, sc_, yl) in enumerate(stream, 1):
                info = ad.adapt(sf, sc_, yl)
                preds.append(info["h_pred"]); widths.append(2.0 * info["q_hat"])
                monitor.update(i)
            preds = np.array(preds)
            variants[tag] = {
                "online_mape_pct": float(100.0 * np.mean(np.abs(preds - y_stream) / y_stream)),
                "source_mape_after_pct": _batch_mape(ad.model, Xs, Ys, device),
                "aci_coverage": float(ad.aci.n_covered / max(1, ad.aci.n_updates)),
                "aci_mean_width": float(np.mean(widths)),
                "anchor_distance_sq": ad.anchor_distance_sq(),
            }
        out_labs[lab] = {
            "n_train_cells": len(tr), "n_test_cells": len(te), "stream_windows": len(stream),
            "zero_shot_all_test": zero_shot, "frozen_stream_mape_pct": frozen_mape,
            "source_mape_before_pct": src_before,
            "split_conformal": {"q": q_split, "coverage": split_cov, "width": 2.0 * q_split},
            "split_conformal_95": {"q": q_split95, "coverage": split_cov95, "width": 2.0 * q_split95},
            "variants": variants,
        }
    swan.finish()
    return {"experiment": "E4 留一实验室迁移与不确定度", "config": {
        "lolo_epochs": args.lolo_epochs, "tta_lam_anchor": args.e4_lam, "stream_stride": args.e4_stride,
        "stream_cells_per_lab": args.e4_cells, "alpha_target": 0.10}, "labs": out_labs}


# ----------------------------------------------------------------------
# E5 365 天老化曲面
# ----------------------------------------------------------------------
def run_e5(args: argparse.Namespace) -> Dict[str, Any]:
    soc_grid = np.linspace(0.1, 1.0, 19)
    temp_grid = np.linspace(0.0, 45.0, 19)
    cal_surface: Dict[str, Any] = {}
    for chem in ("NMC", "LFP", "NCA", "LCO"):
        law = CalendarAgingLaw(chem, 365.0)
        cal_surface[chem] = [[law.cumulative_loss_pct(s, tc, 365.0) for tc in temp_grid] for s in soc_grid]
    a = BatteryAgingSpec()
    cycle_price = [[compute_binned_aging_rate(s, a, tc)[2] for tc in temp_grid] for s in soc_grid]

    e, t = BatteryElectricalSpec(), BatteryThermalSpec()
    law = CalendarAgingLaw("NMC", 365.0)
    z, days = 10, args.e5_days
    st = create_initial_aggregate_battery_state_true(z, electrical_spec=e)
    n_ev = np.full(z, 40.0); eta = np.full(z, 0.95)
    hour_shape = np.array([0.2, 0.1, 0.1, 0.1, 0.1, 0.2, 0.5, 1.0, 1.4, 1.2, 1.0, 0.9, 0.9, 0.9, 1.0, 1.1,
                           1.3, 1.6, 1.5, 1.2, 0.9, 0.6, 0.4, 0.3])
    hour_shape = hour_shape / hour_shape.sum()
    charge_shape = np.roll(hour_shape, 3)
    zone_scale = np.linspace(0.8, 1.3, z)
    soh_daily, cyc_cum, cal_cum, temp_daily, soc_daily = [], [], [], [], []
    for d in range(days):
        amb_mean = 15.0 + 12.0 * np.sin(2 * np.pi * (d - 100) / 365.0)
        for h in range(24):
            amb = amb_mean + 5.0 * np.sin(2 * np.pi * (h - 9) / 24.0)
            arr = 240.0 * zone_scale * hour_shape[h]                    # 到站带走的能耗（kWh/h）
            # 充电负荷整体后移 3 h（谷电偏好），日总量与能耗平衡（0.94 为到站能耗折算比例）
            p_ac = 0.94 * 240.0 * zone_scale * charge_shape[h] / eta
            r = step_battery_true_aggregate(st, p_ac, arr, n_ev, eta, eta, amb, e, t, a, law, dt_hours=1.0)
            st = r.next_state
        st = dataclasses.replace(st, age_days=st.age_days + 1.0)
        soh_daily.append(np.asarray(st.soh).copy()); cyc_cum.append(np.asarray(st.cycle_damage_pct).copy())
        cal_cum.append(np.asarray(st.calendar_damage_pct).copy()); temp_daily.append(float(amb_mean))
        soc_daily.append(np.asarray(st.soc).copy())
    return {"experiment": "E5 365 天老化曲面", "soc_grid": soc_grid, "temp_grid_c": temp_grid,
            "calendar_loss_pct_365d_surface": cal_surface, "cycle_c_deg_cny_kwh_surface": cycle_price,
            "fleet_365d": {"days": days, "soh": np.array(soh_daily), "cycle_damage_pct": np.array(cyc_cum),
                           "calendar_damage_pct": np.array(cal_cum), "ambient_daily_mean_c": temp_daily,
                           "soc": np.array(soc_daily)}}


# ----------------------------------------------------------------------
# 汇总（无表格）
# ----------------------------------------------------------------------
def write_summary(results: Dict[str, Dict[str, Any]]) -> Path:
    L: List[str] = ["# P1 电池建模实验摘要", ""]
    if "E0" in results:
        r = results["E0"]
        L += [
            "## E0 数据与物理门禁",
            f"- 1RC 对拍最大绝对误差：`{r['parity_vs_v1']['case1_1rc_lumped_max_abs_diff']:.2e}`",
            f"- 2RC 全模型对拍最大绝对误差：`{r['parity_vs_v1']['case2_2rc_full_max_abs_diff']:.2e}`",
            f"- 单步能量守恒残差上界：`{r['energy_conservation']['max_step_energy_residual_kwh']:.2e} kWh`",
            f"- 387 芯数据集清点：合计 `{r['inventory_387']['total_csv_files']}` 个 CSV（"
            + "，".join(f"{k.replace(' data', '')} {v['csv_count']}" for k, v in r["inventory_387"]["by_lab"].items())
            + "）",
            "",
        ]
    if "E1" in results:
        r = results["E1"]
        L += [
            "## E1 状态估计跟踪（12°C，2RC+迟滞真值，含因果核心温度估计）",
            "",
            "| 观测器 (σ_V=0.15 V) | 全程 SOC RMSE | 后半程 R0 RMSE (mΩ) | 后半程 R0 MAPE (%) | 末时刻 R0 相关系数 | 后半程 SOH RMSE |",
            "|---|---|---|---|---|---|",
        ]
        for k, v in r["summary"].items():
            soc_s = f"{v['soc_rmse']['mean']:.4f} ± {v['soc_rmse']['std']:.4f}" if "soc_rmse" in v else "-"
            r0_r = f"{v['r0_rmse_mohm']['mean']:.2f} ± {v['r0_rmse_mohm']['std']:.2f}" if "r0_rmse_mohm" in v else "-"
            r0_m = f"{v['r0_mape_pct']['mean']:.2f} ± {v['r0_mape_pct']['std']:.2f}" if "r0_mape_pct" in v else "-"
            corr_s = f"{r['r0_identification_corr'][k]:.3f}" if k in r["r0_identification_corr"] else "-"
            soh_s = f"{v['soh_rmse']['mean']:.4f} ± {v['soh_rmse']['std']:.4f}"
            L.append(f"| {k} | {soc_s} | {r0_r} | {r0_m} | {corr_s} | {soh_s} |")
        if "high_noise_050v" in r:
            hn = r["high_noise_050v"]
            d_hn = hn["summary"]["DualEKF-Voltage"]
            L += [
                "",
                f"- 高噪声压力测试（σ_V=0.50 V）DualEKF-Voltage：SOC RMSE `{d_hn['soc_rmse']['mean']:.4f}`，"
                f"R0 RMSE `{d_hn['r0_rmse_mohm']['mean']:.2f} mΩ`（相关系数 `{hn['r0_identification_corr']['DualEKF-Voltage']:.3f}`），"
                f"SOH RMSE `{d_hn['soh_rmse']['mean']:.4f}`",
            ]
        L.append("")
    if "E2" in results:
        r = results["E2"]["results"]
        L += [
            "## E2 保真度消融（25°C 环境代表工况）",
            "",
            "| 保真度档位 | 单日损伤 (pct) | 核心峰值温度 (°C) | 核心-表面温差 (°C) | 相对全模型端电压 RMSE (V) |",
            "|---|---|---|---|---|",
        ]
        for k, v in r["ambient_25c"].items():
            L.append(
                f"| {k} | {v['damage_pct_day']:.5f} | {v['peak_t_core_c']:.2f} | "
                f"{v['peak_core_surface_gap_c']:.2f} | {v['voltage_rmse_vs_full_v']:.3f} |"
            )
        L.append("")
    if "E3" in results:
        r = results["E3"]
        L += [
            f"## E3 SOH 估计（387 芯按电芯分层留出：测试 {r['split']['test']} 芯）",
            "",
            "| 模型 | 测试集 MAPE (%) | 测试集 RMSE | 单调违约率 MVR (%) | CPU 单窗口耗时 (ms) | 参数量 | 来源 |",
            "|---|---|---|---|---|---|---|",
        ]
        for k, v in sorted(r["models"].items(), key=lambda kv: kv[1]["mape_pct"]):
            L.append(
                f"| {k} | {v['mape_pct']:.3f} | {v['rmse']:.4f} | {v['mvr_pct']:.1f} | "
                f"{v['latency_cpu_ms']:.3f} | {v['params']} | {v['source']} |"
            )
        L.append("")
    if "E4" in results:
        L += [
            "## E4 留一实验室零样本迁移、持续 TTA 与不确定度校准",
            "",
            "| 留出实验室 | 零样本 MAPE (%) | TTA(L2-SP) MAPE (%) | TTA(无锚点) MAPE (%) | 源域遗忘前→后(L2-SP / 无锚点) | Split 90% 覆盖(宽) | ACI 90% 覆盖(宽) | ACI 95% 覆盖(宽) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for lab, v in results["E4"]["labs"].items():
            t1, t0 = v["variants"]["tta_l2sp"], v["variants"]["tta_no_anchor"]
            t95 = v["variants"].get("tta_l2sp_95", {})
            sc = v["split_conformal"]
            a95 = f"{t95['aci_coverage']:.2f} ({t95['aci_mean_width']:.3f})" if t95 else "-"
            L.append(
                f"| {lab.replace(' data', '')} | {v['frozen_stream_mape_pct']:.2f} | {t1['online_mape_pct']:.2f} | "
                f"{t0['online_mape_pct']:.2f} | {v['source_mape_before_pct']:.2f}→{t1['source_mape_after_pct']:.2f} / "
                f"{t0['source_mape_after_pct']:.2f} | {sc['coverage']:.2f} ({sc['width']:.3f}) | "
                f"{t1['aci_coverage']:.2f} ({t1['aci_mean_width']:.3f}) | {a95} |"
            )
        L.append("")
    if "E5" in results:
        f = results["E5"]["fleet_365d"]
        soh = np.asarray(f["soh"])
        L += [
            "## E5 365 天老化曲面与 10 区聚合车队轨迹",
            f"- 10 区车队 {f['days']} 天末 SOH 范围：`{soh[-1].min():.4f} ~ {soh[-1].max():.4f}`",
            f"- 累计循环损伤均值：`{np.mean(f['cycle_damage_pct'][-1]):.3f} pt`",
            f"- 累计日历损伤均值：`{np.mean(f['calendar_damage_pct'][-1]):.3f} pt`",
            "",
        ]
    path = OUT_DIR / "p1_summary.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="P1 电池建模实验 E0–E5")
    p.add_argument("--only", default="E0,E1,E2,E3,E4,E5")
    p.add_argument("--use-cache", action="store_true", help="已有 JSON/权重直接复用")
    p.add_argument("--retrain", action="store_true", help="强制重训 E3/E4 模型")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lolo-epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--swanlab", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--quick", action="store_true", help="冒烟：少量电芯、1 个 epoch，输出到 p1_battery_quick")
    p.add_argument("--e1-n-ev", type=int, default=12)
    p.add_argument("--e1-seeds", type=int, default=3)
    p.add_argument("--e4-lam", type=float, default=0.05)
    p.add_argument("--e4-cells", type=int, default=6)
    p.add_argument("--e4-stride", type=int, default=4)
    p.add_argument("--e4-max-windows", type=int, default=120)
    p.add_argument("--e4-src-windows", type=int, default=1500)
    p.add_argument("--e5-days", type=int, default=365)
    args = p.parse_args()

    global OUT_DIR
    if args.quick:
        OUT_DIR = RESULTS_DIR / "v2" / "p1_battery_quick"
        args.epochs, args.lolo_epochs, args.e1_n_ev, args.e1_seeds = 1, 1, 3, 1
        args.e4_cells, args.e4_max_windows, args.e4_src_windows, args.e5_days = 2, 10, 300, 30
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    todo = [s.strip().upper() for s in args.only.split(",") if s.strip()]
    print(f"[P1] 设备 {device}；输出 {OUT_DIR}；实验 {todo}", flush=True)

    ctx: Dict[str, Any] = {"device": device}
    if any(x in todo for x in ("E3", "E4")):
        ctx["cells"] = load_nature2024_cells(max_cells_per_lab=8 if args.quick else None)
        print(f"[P1] 载入电芯 {len(ctx['cells'])} 个", flush=True)

    runners: Dict[str, Callable[[], Dict[str, Any]]] = {
        "E0": lambda: run_e0(args), "E1": lambda: run_e1(args), "E2": lambda: run_e2(args),
        "E3": lambda: run_e3(args, ctx), "E4": lambda: run_e4(args, ctx), "E5": lambda: run_e5(args),
    }
    results: Dict[str, Dict[str, Any]] = {}
    for key in todo:
        cached = load_cached(key.lower()) if args.use_cache else None
        if cached is not None and key not in ("E3", "E4"):
            print(f"[P1] {key}: 使用缓存 JSON", flush=True)
            results[key] = cached
            continue
        t0 = time.perf_counter()
        print(f"[P1] ===== {key} 开始 =====", flush=True)
        results[key] = runners[key]()
        save_json(key.lower(), results[key])
        print(f"[P1] {key} 完成，用时 {time.perf_counter() - t0:.1f}s", flush=True)
    for key in ("E0", "E1", "E2", "E3", "E4", "E5"):
        if key not in results:
            c = load_cached(key.lower())
            if c is not None:
                results[key] = c
    print("[P1] 摘要：", write_summary(results), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    if device.type == "cuda":
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        os._exit(0)


if __name__ == "__main__":
    main()
