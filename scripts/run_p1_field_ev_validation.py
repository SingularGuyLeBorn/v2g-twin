"""P1 扩展实验 E6：Nature Communications 2025 实车局部充电三模态验证 + 改进版 MultiModalPhysicsPINN + 跨里程 TTA/ACI。

数据来源：external/nature2025_multimodal_soh/（官方 280 辆实车 OCV 基准 + 917 MB 实车 96 芯遥测）。
输出：results/p1_battery/e6_field_ev_validation.json 与 e6_field_ev_summary.md。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from v2g.core.paths import REPO_ROOT, RESULTS_DIR
from v2g.solvers.estimation import (
    AdaptiveConformalCalibrator,
    CausalMonotoneFilter,
    ContinualTTAMultiModalAdapter,
    FieldPartialChargeObserver,
    MambaSohNet,
    MultiModalMambaSohNet,
    MultiModalPhysicsPINN,
    PaperMultiModalResNet,
    SplitConformalCalibrator,
    compute_monotonicity_violation_rate,
    compute_multimodal_pinn_loss,
    extract_field_charging_segments,
    summarize_field_telemetry_faults,
)
from v2g.solvers.estimation.multimodal_soh_models import ResBlock1D


EXT_DIR = REPO_ROOT / "external" / "nature2025_multimodal_soh"
OUT_DIR = RESULTS_DIR / "p1_battery"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {"MAE": mae, "RMSE": rmse, "MAPE_pct": mape, "R2": r2}


def _train_loop(model: torch.nn.Module, loss_fn: Callable[[torch.nn.Module], torch.Tensor], epochs: int = 150, lr: float = 2e-3) -> None:
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def lr_lambda(ep: int) -> float:
        if ep < 10:
            return (ep + 1) / 10.0
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (ep - 10) / max(1, epochs - 10)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    model.train()
    for _ in range(epochs):
        loss = loss_fn(model)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()


class _PaperResNet1D(torch.nn.Module):
    def __init__(self, in_c: int = 1, hidden: int = 48) -> None:
        super().__init__()
        self.stem = torch.nn.Sequential(torch.nn.Conv1d(in_c, 32, 7, padding=3), torch.nn.BatchNorm1d(32), torch.nn.SiLU())
        self.b1 = ResBlock1D(32, 32, stride=2)
        self.b2 = ResBlock1D(32, hidden, stride=2)
        self.b3 = ResBlock1D(hidden, hidden, stride=2)
        self.head = torch.nn.Sequential(torch.nn.Linear(hidden, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.b3(self.b2(self.b1(self.stem(x)))).mean(dim=-1))


def run_e6a_280ev_benchmark() -> Dict[str, Any]:
    """官方 280 辆实车 OCV 标定 1D 基准测试 + Split vs ACI 不确定度评估。"""
    t0 = time.perf_counter()
    f3b = pd.read_csv(EXT_DIR / "Source Data & Code" / "Fig 3" / "Figure 3(b).csv")
    y_all = f3b.iloc[:, 1].values.astype(np.float32)
    seq_all = f3b.iloc[:, 2:].values.astype(np.float32)  # (280, 151)

    n_bins = 25
    seq_binned = np.array_split(seq_all, n_bins, axis=1)
    q_mean = np.stack([b.mean(axis=1) for b in seq_binned], axis=1)
    q_diff = np.diff(q_mean, axis=1, prepend=q_mean[:, :1])
    pos = np.broadcast_to(np.linspace(0.0, 1.0, n_bins, dtype=np.float32), q_mean.shape)
    seq_p1 = np.stack([q_mean, q_diff, pos], axis=-1)

    x_tab = np.column_stack([
        seq_all.max(axis=1), seq_all.mean(axis=1), seq_all.std(axis=1),
        seq_all[:, 75], seq_all[:, 100] - seq_all[:, 25], seq_all[:, -1] - seq_all[:, 50],
    ]).astype(np.float32)
    # 15D dummy padding so MultiModalPhysicsPINN runs uniformly without 2D branch
    x_pt15 = np.zeros((len(y_all), 15), dtype=np.float32)
    x_pt15[:, 1:7] = x_tab

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = {k: np.zeros_like(y_all) for k in ["RFR", "GPR", "Paper-ResNet1D", "v2g-Mamba", "v2g-PhysicsPINN-1D"]}

    for tr, te in kf.split(seq_all):
        sc = StandardScaler().fit(x_tab[tr])
        preds["RFR"][te] = RandomForestRegressor(n_estimators=200, random_state=42).fit(sc.transform(x_tab[tr]), y_all[tr]).predict(sc.transform(x_tab[te]))
        preds["GPR"][te] = GaussianProcessRegressor(kernel=Matern(nu=1.5) + WhiteKernel(1e-3), normalize_y=True, random_state=42).fit(sc.transform(x_tab[tr]), y_all[tr]).predict(sc.transform(x_tab[te]))

        mu1, sd1 = seq_all[tr].mean(axis=0, keepdims=True), seq_all[tr].std(axis=0, keepdims=True) + 1e-5
        s1_tr = torch.tensor((seq_all[tr] - mu1) / sd1, device=DEVICE).unsqueeze(1)
        s1_te = torch.tensor((seq_all[te] - mu1) / sd1, device=DEVICE).unsqueeze(1)
        yt_tr = torch.tensor(y_all[tr], device=DEVICE)

        torch.manual_seed(42)
        rn = _PaperResNet1D(in_c=1, hidden=48)
        _train_loop(rn, lambda m: F.smooth_l1_loss(m(s1_tr).squeeze(-1), yt_tr, beta=0.02), epochs=140, lr=3e-3)
        with torch.no_grad():
            preds["Paper-ResNet1D"][te] = rn(s1_te).squeeze(-1).cpu().numpy()

        # Mamba on (B, 25, 3)
        mup, sdp = seq_p1[tr, :, :2].mean(axis=(0, 1), keepdims=True), seq_p1[tr, :, :2].std(axis=(0, 1), keepdims=True) + 1e-5
        sp_tr, sp_te = seq_p1[tr].copy(), seq_p1[te].copy()
        sp_tr[:, :, :2] = (sp_tr[:, :, :2] - mup) / sdp
        sp_te[:, :, :2] = (sp_te[:, :, :2] - mup) / sdp
        torch.manual_seed(42)
        mamba = MambaSohNet(feat_dim=2, d_model=48, n_layers=2, d_state=12)
        tp_tr, tp_te = torch.tensor(sp_tr, device=DEVICE), torch.tensor(sp_te, device=DEVICE)
        _train_loop(mamba, lambda m: F.smooth_l1_loss(m(tp_tr).squeeze(-1), yt_tr, beta=0.02), epochs=140, lr=3e-3)
        with torch.no_grad():
            preds["v2g-Mamba"][te] = mamba(tp_te).squeeze(-1).cpu().numpy()

        # Upgraded MultiModalPhysicsPINN (1D + Point Physics mode)
        sc15 = StandardScaler().fit(x_pt15[tr])
        pt_tr = torch.tensor(sc15.transform(x_pt15[tr]), dtype=torch.float32, device=DEVICE)
        pt_te = torch.tensor(sc15.transform(x_pt15[te]), dtype=torch.float32, device=DEVICE)
        dummy_2d_tr = torch.zeros((len(tr), 1, 8, 8), dtype=torch.float32, device=DEVICE)
        dummy_2d_te = torch.zeros((len(te), 1, 8, 8), dtype=torch.float32, device=DEVICE)
        y_mu, y_sd = float(y_all[tr].mean()), float(y_all[tr].std() + 1e-5)
        yn_tr = torch.tensor((y_all[tr] - y_mu) / y_sd, dtype=torch.float32, device=DEVICE)
        age_tr = torch.tensor(-y_all[tr], dtype=torch.float32, device=DEVICE)

        torch.manual_seed(42)
        pinn = MultiModalPhysicsPINN(use_2d=False, seq_in_c=1, pt_dim=15, drop_mileage=True)
        _train_loop(pinn, lambda m: compute_multimodal_pinn_loss(m, dummy_2d_tr, s1_tr, pt_tr, yn_tr, age_order=age_tr, lam_mono=0.25), epochs=140, lr=3e-3)
        with torch.no_grad():
            preds["v2g-PhysicsPINN-1D"][te] = pinn(dummy_2d_te, s1_te, pt_te).cpu().numpy() * y_sd + y_mu

    order = np.argsort(-y_all)
    y_ord, p_ord = y_all[order], preds["v2g-PhysicsPINN-1D"][order]
    cal_n = 100
    split_cal = SplitConformalCalibrator(alpha=0.10)
    split_cal.fit(y_ord[:cal_n], p_ord[:cal_n])
    aci_cal = AdaptiveConformalCalibrator(alpha_target=0.10, gamma_aci=0.04, window_len=48)
    aci_cal.seed_residuals(y_ord[:cal_n], p_ord[:cal_n])
    s_cov, a_cov, s_w, a_w = [], [], [], []
    for yt, yp in zip(y_ord[cal_n:], p_ord[cal_n:]):
        ls, hs = split_cal.bounds(float(yp))
        s_cov.append(float(ls <= yt <= hs)); s_w.append(hs - ls)
        la, ha = aci_cal.bounds(float(yp))
        a_cov.append(float(la <= yt <= ha)); a_w.append(ha - la)
        aci_cal.update(float(yt), float(yp))

    out = {k: _metrics(y_all, v) for k, v in preds.items()}
    out["uq_shifted_stream"] = {
        "n_eval": len(y_ord) - cal_n,
        "split_90_coverage": float(np.mean(s_cov)), "split_90_width": float(np.mean(s_w)),
        "aci_90_coverage": float(np.mean(a_cov)), "aci_90_width": float(np.mean(a_w)),
    }
    out["runtime_s"] = round(time.perf_counter() - t0, 2)
    return out


def _eval_split(x2d, x1d, xpt, y, odo, tr_idx, te_idx, *, epochs: int = 160):
    m2 = x2d[tr_idx].mean(axis=(0, 2, 3), keepdims=True)
    s2 = x2d[tr_idx].std(axis=(0, 2, 3), keepdims=True) + 1e-5
    m1 = x1d[tr_idx].mean(axis=(0, 2), keepdims=True)
    s1 = x1d[tr_idx].std(axis=(0, 2), keepdims=True) + 1e-5
    mpt = xpt[tr_idx].mean(axis=0, keepdims=True)
    spt = xpt[tr_idx].std(axis=0, keepdims=True) + 1e-5
    y_mu, y_sd = float(y[tr_idx].mean()), float(y[tr_idx].std() + 1e-5)

    t2_tr = torch.tensor((x2d[tr_idx] - m2) / s2, dtype=torch.float32, device=DEVICE)
    t2_te = torch.tensor((x2d[te_idx] - m2) / s2, dtype=torch.float32, device=DEVICE)
    t1_tr = torch.tensor((x1d[tr_idx] - m1) / s1, dtype=torch.float32, device=DEVICE)
    t1_te = torch.tensor((x1d[te_idx] - m1) / s1, dtype=torch.float32, device=DEVICE)
    tp_tr_np = (xpt[tr_idx] - mpt) / spt
    tp_te_np = (xpt[te_idx] - mpt) / spt
    tp_tr = torch.tensor(tp_tr_np, dtype=torch.float32, device=DEVICE)
    tp_te = torch.tensor(tp_te_np, dtype=torch.float32, device=DEVICE)
    yt_tr = torch.tensor((y[tr_idx] - y_mu) / y_sd, dtype=torch.float32, device=DEVICE)
    age_tr = torch.tensor(odo[tr_idx], dtype=torch.float32, device=DEVICE)

    metrics_out: Dict[str, Dict[str, float]] = {}
    preds_out: Dict[str, np.ndarray] = {}
    models_out: Dict[str, torch.nn.Module] = {}

    for mname, reg in [
        ("SVR(15-Point)", SVR(C=5.0, epsilon=0.1)),
        ("RFR(15-Point)", RandomForestRegressor(n_estimators=200, random_state=42)),
        ("GPR(15-Point)", GaussianProcessRegressor(kernel=Matern(nu=1.5) + WhiteKernel(0.1), normalize_y=True, random_state=42)),
    ]:
        yp = reg.fit(tp_tr_np, y[tr_idx]).predict(tp_te_np)
        metrics_out[mname] = _metrics(y[te_idx], yp)
        preds_out[mname] = yp

    specs = [
        ("Paper-1Modal(Point)", lambda: PaperMultiModalResNet(use_2d=False, use_1d=False, use_pt=True, drop_mileage=False), False),
        ("Paper-2Modal(1D+Point)", lambda: PaperMultiModalResNet(use_2d=False, use_1d=True, use_pt=True, drop_mileage=False), False),
        ("Paper-3Modal(withMileage)", lambda: PaperMultiModalResNet(use_2d=True, use_1d=True, use_pt=True, drop_mileage=False), False),
        ("Paper-3Modal(DropMileage)", lambda: PaperMultiModalResNet(use_2d=True, use_1d=True, use_pt=True, drop_mileage=True), False),
        ("v2g-MultiModalMamba", lambda: MultiModalMambaSohNet(drop_mileage=True), False),
        ("v2g-MultiModalPhysicsPINN", lambda: MultiModalPhysicsPINN(use_2d=True, drop_mileage=True), True),
    ]
    for mname, ctor, is_pinn in specs:
        torch.manual_seed(42)
        net = ctor()
        if is_pinn:
            _train_loop(net, lambda m: compute_multimodal_pinn_loss(m, t2_tr, t1_tr, tp_tr, yt_tr, age_order=age_tr, lam_mono=0.20, lam_thermal=0.02), epochs=epochs, lr=2e-3)
        else:
            _train_loop(net, lambda m: F.smooth_l1_loss(m(t2_tr, t1_tr, tp_tr), yt_tr, beta=0.5), epochs=epochs, lr=2e-3)
        with torch.no_grad():
            if is_pinn:
                yh_t, da_t, rt_t = net.forward_decomposed(t2_te, t1_te, tp_te)
                yp = yh_t.cpu().numpy() * y_sd + y_mu
                # 只对剥离了可逆温敏偏置后的不可逆健康基线 (c_ref - d_aging) 施加因果单调滤波
                y_irrev = (net.c_ref.item() - da_t.cpu().numpy()) * y_sd + y_mu
                res_th_ah = rt_t.cpu().numpy() * y_sd
            else:
                yp = net(t2_te, t1_te, tp_te).cpu().numpy() * y_sd + y_mu
        metrics_out[mname] = _metrics(y[te_idx], yp)
        metrics_out[mname]["MVR_pct"] = compute_monotonicity_violation_rate(yp[np.argsort(odo[te_idx])])
        preds_out[mname] = yp
        models_out[mname] = net

    # Apply causal monotone filter strictly on PINN's irreversible baseline component, preserving thermal compensation
    ord_te = np.argsort(odo[te_idx])
    inv_ord = np.argsort(ord_te)
    irrev_sorted = CausalMonotoneFilter(alpha_ema=0.35, max_rebound=0.0).filter_stream(y_irrev[ord_te])
    pinn_filt = irrev_sorted[inv_ord] + res_th_ah
    metrics_out["v2g-MultiModalPhysicsPINN+IrrevMono"] = _metrics(y[te_idx], pinn_filt)
    metrics_out["v2g-MultiModalPhysicsPINN+IrrevMono"]["MVR_pct"] = compute_monotonicity_violation_rate(irrev_sorted)

    norm_stats = {"m2": m2, "s2": s2, "m1": m1, "s1": s1, "mpt": mpt, "spt": spt, "y_mu": y_mu, "y_sd": y_sd}
    return metrics_out, models_out, norm_stats


def run_e6bc_real_ev_validation() -> Dict[str, Any]:
    """917 MB 实车 96 芯三模态验证 + 跨里程 TTA(L2-SP)+ACI + 无 OCV 观测器测试。"""
    t0 = time.perf_counter()
    sample_dir = EXT_DIR / "unpacked_sample"
    fault_stats = summarize_field_telemetry_faults(sample_dir)
    segs = extract_field_charging_segments(sample_dir)

    x2d = np.stack([s.map_2d for s in segs])
    x1d = np.stack([s.seq_1d for s in segs])
    xpt = np.stack([s.point_15 for s in segs])
    y = np.array([s.q_full_ah for s in segs], dtype=np.float32)
    odo = np.array([s.odometer_km for s in segs], dtype=np.float32)
    n = len(segs)

    # 1. 5-Fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc: Dict[str, List[Dict[str, float]]] = {}
    for tr, te in kf.split(xpt):
        m_out, _, _ = _eval_split(x2d, x1d, xpt, y, odo, tr, te)
        for k, v in m_out.items():
            cv_acc.setdefault(k, []).append(v)
    cv_summary = {
        m: {k: float(np.mean([fd[k] for fd in fds])) for k in fds[0]}
        for m, fds in cv_acc.items()
    }

    # 2. Chronological Future Mileage Holdout (first 70% -> last 30%) + Continual TTA L2-SP & ACI
    split = int(0.70 * n)
    tr_ch, te_ch = np.arange(0, split), np.arange(split, n)
    ch_metrics, ch_models, norm_stats = _eval_split(x2d, x1d, xpt, y, odo, tr_ch, te_ch)

    tta_results: Dict[str, Any] = {}
    cal_tail = max(8, split - 30)
    for mname in ["Paper-3Modal(DropMileage)", "v2g-MultiModalMamba", "v2g-MultiModalPhysicsPINN"]:
        adapter = ContinualTTAMultiModalAdapter(
            ch_models[mname],
            norm_stats=norm_stats,
            device=str(DEVICE),
            tta_lr=2.5e-3,
            lam_anchor=0.04,
            lam_mono=0.0,
            alpha_target=0.10,
            gamma_aci=0.05,
            aci_window=40,
        )
        adapter.seed_calibration(x2d[cal_tail:split], x1d[cal_tail:split], xpt[cal_tail:split], y[cal_tail:split])
        yp_list, q_hats, covs = [], [], []
        for idx in te_ch:
            step_info = adapter.adapt(x2d[idx : idx + 1], x1d[idx : idx + 1], xpt[idx : idx + 1], float(y[idx]), n_inner=1)
            yp_list.append(step_info["y_pred"])
            q_hats.append(step_info["q_hat"])
            covs.append(step_info["covered"])
        yp_arr = np.asarray(yp_list, dtype=np.float32)
        res_m = _metrics(y[te_ch], yp_arr)
        res_m["MVR_pct"] = compute_monotonicity_violation_rate(yp_arr)
        res_m["aci_90_coverage"] = float(np.mean(covs))
        res_m["aci_mean_q_hat_ah"] = float(np.mean(q_hats))
        res_m["aci_norm_delta_soh"] = float(np.mean(q_hats) / 38.0)
        res_m["anchor_dist_sq"] = adapter.anchor_distance_sq()
        tta_results[f"{mname}+TTA(L2-SP)+ACI"] = res_m

    # Verify FieldPartialChargeObserver contract compliance
    obs_adapter = ContinualTTAMultiModalAdapter(
        ch_models["v2g-MultiModalPhysicsPINN"], norm_stats=norm_stats, device=str(DEVICE), tta_lr=1e-3, lam_anchor=0.08
    )
    obs_adapter.seed_calibration(x2d[cal_tail:split], x1d[cal_tail:split], xpt[cal_tail:split], y[cal_tail:split])
    field_obs = FieldPartialChargeObserver(n_zones=10, q_ref_ah=38.0, tta_adapter=obs_adapter, use_mono_filter=True)
    contract_sample = field_obs.observe_field_segment(segs[split], zone_idx=0, revealed_q_ah=float(y[split]))

    return {
        "telemetry_fault_summary": fault_stats,
        "dataset_summary": {
            "n_segments": int(n),
            "train_odo_max_km": float(odo[split - 1]),
            "test_odo_range_km": [float(odo[split]), float(odo[-1])],
            "q_full_mean_ah": float(y.mean()),
            "q_full_std_ah": float(y.std()),
        },
        "five_fold_cv": cv_summary,
        "chronological_future_holdout": ch_metrics,
        "chronological_continual_tta_aci": tta_results,
        "field_observer_contract_check": {
            "method": contract_sample.method,
            "is_oracle": bool(contract_sample.is_oracle),
            "soh_est_z0": float(contract_sample.soh_est[0]),
            "soh_uncertainty_z0": float(contract_sample.soh_uncertainty[0]),
            "cell_spread_v_z0": float(field_obs.last_cell_spread_v[0]),
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running P1 E6 Field EV Validation on device={DEVICE}...")
    e6a = run_e6a_280ev_benchmark()
    e6bc = run_e6bc_real_ev_validation()
    payload = {"device": str(DEVICE), "e6a_280ev_benchmark": e6a, "e6bc_real_1ev_telemetry": e6bc}
    json_path = OUT_DIR / "e6_field_ev_validation.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# P1 E6 实车多模态验证与 MultiModalPhysicsPINN 结果摘要\n"]
    lines.append("## E6-A 官方 280 辆实车 OCV 基准（5-Fold SOH）")
    for k, v in e6a.items():
        if isinstance(v, dict) and "MAPE_pct" in v:
            lines.append(f"- {k}: MAE={v['MAE']:.4f}, RMSE={v['RMSE']:.4f}, MAPE={v['MAPE_pct']:.3f}%, R2={v['R2']:.4f}")
    lines.append(f"- UQ Shifted (n={e6a['uq_shifted_stream']['n_eval']}): Split Cov={e6a['uq_shifted_stream']['split_90_coverage']:.3f} (width={e6a['uq_shifted_stream']['split_90_width']:.4f}) vs ACI Cov={e6a['uq_shifted_stream']['aci_90_coverage']:.3f} (width={e6a['uq_shifted_stream']['aci_90_width']:.4f})\n")

    lines.append("## E6-B 917 MB 实车 96 芯三模态 5-Fold CV")
    for k, v in e6bc["five_fold_cv"].items():
        lines.append(f"- {k}: MAE={v['MAE']:.3f} Ah, RMSE={v['RMSE']:.3f} Ah, MAPE={v['MAPE_pct']:.2f}%, R2={v['R2']:.4f}")

    lines.append("\n## E6-C 跨里程未来外推（前 70% -> 后 30%）静态 vs TTA(L2-SP)+ACI")
    for k, v in e6bc["chronological_future_holdout"].items():
        lines.append(f"- [Static] {k}: RMSE={v['RMSE']:.3f} Ah, MAPE={v['MAPE_pct']:.2f}%, MVR={v.get('MVR_pct', 0.0):.1f}%")
    for k, v in e6bc["chronological_continual_tta_aci"].items():
        lines.append(f"- [TTA+ACI] {k}: RMSE={v['RMSE']:.3f} Ah, MAPE={v['MAPE_pct']:.2f}%, MVR={v['MVR_pct']:.1f}%, ACI Cov={v['aci_90_coverage']:.3f}, dSOH={v['aci_norm_delta_soh']:.4f}")

    md_path = OUT_DIR / "e6_field_ev_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
