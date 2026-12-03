"""精确 DistFlow 非线性分支潮流 SLSQP 优化器。"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from ...problem.dispatch.grid_model import ExactDistFlowResult, GridFeederSpec


def solve_exact_distflow_slsqp(
    feeder: GridFeederSpec,
    p_by_bus: Optional[Dict[int, float]] = None,
    load_mult: float = 1.0,
    pv_kw: float = 0.0,
    q_max_kvar: float = 40.0,
    optimize_p: bool = False,
    p_bounds_by_bus: Optional[Dict[int, Tuple[float, float]]] = None,
    loss_weight: float = 8.0,
) -> ExactDistFlowResult:
    """基于 SLSQP 的精确非线性 DistFlow 网损与无功/有功协调优化。"""
    zones = sorted((p_by_bus or {}).keys()) if p_by_bus else list(feeder.zone_indices)
    nz = len(zones)
    scale_kw = 1000.0 * feeder.base_mva
    p_base = feeder.bus_p_kw * float(load_mult) / scale_kw
    q_base = feeder.bus_q_kvar * float(load_mult) / scale_kw
    if feeder.pv_bus_idx >= 0:
        p_base[feeder.pv_bus_idx] -= float(pv_kw) / scale_kw

    p_ref = np.array([float((p_by_bus or {}).get(z, 0.0)) / scale_kw for z in zones], dtype=np.float64)
    r, x = feeder.r_arr, feeder.x_arr
    z2 = r ** 2 + x ** 2
    rates_pu_sq = (feeder.rates / feeder.base_mva) ** 2
    v_min_sq, v_max_sq = feeder.v_min ** 2, feeder.v_max ** 2
    q_max_pu = float(q_max_kvar) / scale_kw

    def _exact_distflow(vec: np.ndarray):
        if optimize_p:
            p_z, q_z = np.asarray(vec[:nz], dtype=np.float64), np.asarray(vec[nz:2 * nz], dtype=np.float64)
        else:
            p_z, q_z = p_ref, np.asarray(vec[:nz], dtype=np.float64)
        p_bus, q_bus = p_base.copy(), q_base.copy()
        for i, z in enumerate(zones):
            p_bus[z] += p_z[i]
            q_bus[z] += q_z[i]
        p_lin = feeder.m_sub @ p_bus
        q_lin = feeder.m_sub @ q_bus
        ell = np.zeros(len(r), dtype=np.float64)
        for _ in range(6):
            p_br = p_lin + feeder.e_sub @ (r * ell)
            q_br = q_lin + feeder.e_sub @ (x * ell)
            v_sq = 1.0 - 2.0 * (feeder.d_path @ (r * p_br + x * q_br)) + feeder.d_path @ (z2 * ell)
            ell = (p_br ** 2 + q_br ** 2) / np.maximum(0.45, v_sq[feeder.from_idx])
        p_br = p_lin + feeder.e_sub @ (r * ell)
        q_br = q_lin + feeder.e_sub @ (x * ell)
        v_sq = 1.0 - 2.0 * (feeder.d_path @ (r * p_br + x * q_br)) + feeder.d_path @ (z2 * ell)
        return p_z, q_z, ell, p_br, q_br, v_sq

    def _obj(vec: np.ndarray) -> float:
        p_z, q_z, ell, _, _, v_sq = _exact_distflow(vec)
        p_loss = float(np.sum(r * ell)) * scale_kw
        track = float(np.sum(((p_z - p_ref) * scale_kw) ** 2)) * 0.08 if optimize_p else 0.0
        v_dev = float(np.mean((v_sq - 1.0) ** 2)) * 100.0
        q_reg = 0.002 * float(np.sum((q_z * scale_kw) ** 2))
        return loss_weight * p_loss + track + v_dev + q_reg

    def _ineq(vec: np.ndarray) -> np.ndarray:
        _, _, _, p_br, q_br, v_sq = _exact_distflow(vec)
        return np.concatenate([
            (rates_pu_sq - (p_br ** 2 + q_br ** 2)) * 10.0,
            (v_sq[1:] - v_min_sq) * 100.0,
            (v_max_sq - v_sq[1:]) * 100.0,
        ])

    q0_z = np.zeros(nz, dtype=np.float64)
    if optimize_p:
        x0 = np.concatenate([p_ref, q0_z])
        bnds = []
        for z in zones:
            if p_bounds_by_bus and z in p_bounds_by_bus:
                lo_p, hi_p = p_bounds_by_bus[z]
                bnds.append((min(lo_p, hi_p) / scale_kw, max(lo_p, hi_p) / scale_kw))
            else:
                bnds.append((-0.04, 0.04))
        bnds += [(-q_max_pu, q_max_pu)] * nz
    else:
        x0, bnds = q0_z, [(-q_max_pu, q_max_pu)] * nz

    x0 = np.array([np.clip(x0[i], bnds[i][0], bnds[i][1]) for i in range(len(x0))], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = minimize(
            _obj, x0, method="SLSQP", bounds=bnds,
            constraints=[{"type": "ineq", "fun": _ineq}],
            options={"maxiter": 45, "ftol": 1e-7},
        )
    x_sol = np.array([np.clip(res.x[i], bnds[i][0], bnds[i][1]) for i in range(len(res.x))], dtype=np.float64)
    p_z, q_z, ell, p_br, q_br, v_sq = _exact_distflow(x_sol)
    v_pu = np.sqrt(np.clip(v_sq, 0.0, None))
    s_mva = np.sqrt(p_br ** 2 + q_br ** 2) * feeder.base_mva
    loading = np.divide(s_mva, feeder.rates, out=np.full_like(s_mva, np.inf), where=feeder.rates > 0)
    cone_gap = np.abs(v_sq[feeder.from_idx] * ell - (p_br ** 2 + q_br ** 2))
    feasible = bool(
        np.all(v_pu[1:] >= feeder.v_min - 1e-4)
        and np.all(v_pu[1:] <= feeder.v_max + 1e-4)
        and np.all(s_mva <= feeder.rates + 1e-4)
    )
    return ExactDistFlowResult(
        v_pu=v_pu,
        p_branch_kw=p_br * scale_kw,
        q_branch_kvar=q_br * scale_kw,
        ell_pu=ell,
        p_loss_kw=float(np.sum(r * ell) * scale_kw),
        cone_gap_max=float(np.max(cone_gap)),
        p_ev_kw={int(z + 1): float(p_z[i] * scale_kw) for i, z in enumerate(zones)},
        q_ev_kvar={int(z + 1): float(q_z[i] * scale_kw) for i, z in enumerate(zones)},
        feasible=feasible,
        v_min=float(v_pu.min()),
        v_max=float(v_pu.max()),
        max_loading=float(loading.max()),
        converged=bool(res.success),
    )
