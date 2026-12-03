"""辐射状配电网精确前推回代 AC 潮流审计求解器。

返回 convergence_residual（迭代收敛残差）与 ldf_ac_gap（相对 LinDistFlow 电压偏差），
并在 require_converged=True 且未达到容差时抛出 RuntimeError。
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ...problem.dispatch.grid_model import ACResult, GridFeederSpec
from .lindistflow_solver import LinDistFlowSolver


def solve_ac(
    feeder: GridFeederSpec,
    p_zone_kw: float = 0.0,
    load_mult: float = 1.0,
    pv_kw: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = 80,
    require_converged: bool = False,
) -> ACResult:
    """单区域注入精确前推回代 AC 潮流复核。"""
    return solve_ac_multi(
        feeder,
        p_by_bus={feeder.zone_idx: p_zone_kw},
        load_mult=load_mult,
        pv_kw=pv_kw,
        tol=tol,
        max_iter=max_iter,
        require_converged=require_converged,
    )


def solve_ac_multi(
    feeder: GridFeederSpec,
    p_by_bus: Optional[Dict[int, float]] = None,
    load_mult: float = 1.0,
    pv_kw: float = 0.0,
    q_by_bus: Optional[Dict[int, float]] = None,
    tol: float = 1e-9,
    max_iter: int = 80,
    require_converged: bool = False,
) -> ACResult:
    """多节点有功/无功注入精确前推回代 AC 潮流。"""
    n = feeder.n_bus
    p = feeder.bus_p_kw * float(load_mult) / 1000.0 / feeder.base_mva
    q = feeder.bus_q_kvar * float(load_mult) / 1000.0 / feeder.base_mva
    for idx, pk in (p_by_bus or {}).items():
        p[int(idx)] += float(pk) / 1000.0 / feeder.base_mva
    for idx, qk in (q_by_bus or {}).items():
        q[int(idx)] += float(qk) / 1000.0 / feeder.base_mva
    if feeder.pv_bus_idx >= 0:
        p[feeder.pv_bus_idx] -= float(pv_kw) / 1000.0 / feeder.base_mva

    z = np.array([br.r_pu + 1j * br.x_pu for br in feeder.branches], dtype=np.complex128)
    v = np.ones(n, dtype=np.complex128)
    converged = False
    iterations = 0
    error = float("inf")
    for iterations in range(1, max_iter + 1):
        s = p + 1j * q
        i_load = np.conj(s / np.where(np.abs(v) > 1e-6, v, 1e-6 + 0j))
        i_branch = np.zeros(len(feeder.branches), dtype=np.complex128)
        for bi in feeder.reverse_order:
            j = feeder.branches[bi].to_bus - 1
            child_sum = sum(i_branch[cb] for cb in feeder.children[j])
            i_branch[bi] = i_load[j] + child_sum

        v_new = np.ones(n, dtype=np.complex128)
        for bi in feeder.branch_order:
            i = feeder.branches[bi].from_bus - 1
            j = feeder.branches[bi].to_bus - 1
            v_new[j] = v_new[i] - z[bi] * i_branch[bi]

        error = float(np.max(np.abs(v_new - v)))
        v = v_new
        if error < tol:
            converged = True
            break

    if require_converged and not converged:
        raise RuntimeError(f"AC 前推回代在 {max_iter} 步内未收敛，残差 {error:.3e} > {tol:.3e}")

    v_mag = np.abs(v)
    lin = LinDistFlowSolver(feeder).solve_multi(
        p_by_bus=p_by_bus, load_mult=load_mult, pv_kw=pv_kw, q_by_bus=q_by_bus
    )
    return ACResult(
        v_pu=v_mag,
        iterations=iterations,
        converged=converged,
        convergence_residual=error,
        ldf_ac_gap=float(np.max(np.abs(v_mag - lin.v_pu))),
    )
