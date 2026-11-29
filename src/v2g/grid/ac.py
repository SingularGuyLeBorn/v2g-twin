"""辐射状配电网的 AC 潮流复核（前推回代）。

LinDistFlow 用于优化，最终要核对 AC 电压。这里用同一套 case33 参数做
前推回代，只用于验证和报告，不替换优化里的线性潮流。
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class ACResult:
    """AC 前推回代结果。"""

    v_pu: np.ndarray          # 各节点复电压幅值（标幺值）
    iterations: int           # 实际迭代次数
    converged: bool           # 是否收敛到 tol
    max_voltage_error: float  # 末次迭代的最大电压修正量（收敛判据）


def solve_ac(case, p_zone_kw=0.0, load_mult=1.0, pv_kw=0.0,
             tol=1e-9, max_iter=80) -> ACResult:
    """用恒功率负荷做前推回代，返回节点电压幅值（p.u.）。"""
    return solve_ac_multi(
        case,
        p_by_bus={case.zone_idx: p_zone_kw},
        load_mult=load_mult,
        pv_kw=pv_kw,
        tol=tol,
        max_iter=max_iter,
    )


def solve_ac_multi(case, p_by_bus=None, load_mult=1.0, pv_kw=0.0,
                   q_by_bus=None, tol=1e-9, max_iter=80) -> ACResult:
    """多节点有功/无功注入精确前推回代 AC 潮流（用于 SOCP/LinDistFlow 复核）。"""
    n = case.n_bus
    p = case.bus_p_kw * load_mult / 1000.0 / case.base_mva
    q = case.bus_q_kvar * load_mult / 1000.0 / case.base_mva
    for idx, pk in (p_by_bus or {}).items():
        p[int(idx)] += float(pk) / 1000.0 / case.base_mva
    for idx, qk in (q_by_bus or {}).items():
        q[int(idx)] += float(qk) / 1000.0 / case.base_mva
    if case.pv_bus_idx >= 0:
        p[case.pv_bus_idx] -= pv_kw / 1000.0 / case.base_mva

    z = np.array([br.r_pu + 1j * br.x_pu for br in case.branches])
    v = np.ones(n, dtype=complex)
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        s = p + 1j * q
        i_load = np.conj(s / v)
        i_branch = np.zeros(len(case.branches), dtype=complex)
        for bi in case.reverse_order:
            j = case.branches[bi].to_bus - 1
            child_sum = sum(i_branch[cb] for cb in case.children[j])
            i_branch[bi] = i_load[j] + child_sum

        v_new = np.ones(n, dtype=complex)
        for bi in case.branch_order:
            i = case.branches[bi].from_bus - 1
            j = case.branches[bi].to_bus - 1
            v_new[j] = v_new[i] - z[bi] * i_branch[bi]

        error = float(np.max(np.abs(v_new - v)))
        v = v_new
        if error < tol:
            converged = True
            break

    v_mag = np.abs(v)
    lin = case.solve_multi(p_by_bus=p_by_bus, load_mult=load_mult, pv_kw=pv_kw, q_by_bus=q_by_bus)
    return ACResult(
        v_pu=v_mag,
        iterations=iterations,
        converged=converged,
        max_voltage_error=float(np.max(np.abs(v_mag - lin.v_pu))),
    )
