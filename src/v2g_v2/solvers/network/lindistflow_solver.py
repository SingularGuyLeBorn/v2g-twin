"""辐射状配电网 LinDistFlow 线性潮流与电压灵敏度矩阵求解器。"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from ...problem.dispatch.grid_model import GridFeederSpec, GridResult


class LinDistFlowSolver:
    """基于 GridFeederSpec 的辐射状配电网 LinDistFlow 求解器。"""

    def __init__(self, feeder: GridFeederSpec) -> None:
        self.feeder = feeder

    def solve(self, p_zone_kw: float = 0.0, load_mult: float = 1.0, pv_kw: float = 0.0) -> GridResult:
        """单区域注入下的 LinDistFlow 快速潮流计算。"""
        return self.solve_multi({self.feeder.zone_idx: p_zone_kw}, load_mult=load_mult, pv_kw=pv_kw)

    def solve_multi(
        self,
        p_by_bus: Optional[Dict[int, float]] = None,
        load_mult: float = 1.0,
        pv_kw: float = 0.0,
        q_by_bus: Optional[Dict[int, float]] = None,
        volt_var: bool = False,
        q_max_kvar: float = 35.0,
    ) -> GridResult:
        """多节点注入 LinDistFlow；支持无功注入 q_by_bus 与 Volt-VAR 下垂调压。"""
        f = self.feeder

        def _run_once(q_extra: Dict[int, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            p_net_kw = f.bus_p_kw * float(load_mult)
            q_net_kvar = f.bus_q_kvar * float(load_mult)
            for idx, p_kw in (p_by_bus or {}).items():
                if not (0 <= int(idx) < f.n_bus):
                    raise ValueError(f"注入节点编号越界: {idx}")
                p_net_kw[int(idx)] += float(p_kw)
            for idx, q_kvar in q_extra.items():
                if 0 <= int(idx) < f.n_bus:
                    q_net_kvar[int(idx)] += float(q_kvar)
            if f.pv_bus_idx >= 0:
                p_net_kw[f.pv_bus_idx] -= float(pv_kw)

            p_pu = p_net_kw / 1000.0 / f.base_mva
            q_pu = q_net_kvar / 1000.0 / f.base_mva
            p_branch = f.m_sub @ p_pu
            q_branch = f.m_sub @ q_pu
            v_sq = 1.0 - 2.0 * (f.d_path @ (f.r_arr * p_branch + f.x_arr * q_branch))
            return p_branch, q_branch, v_sq

        q_inj = dict(q_by_bus or {})
        p_branch, q_branch, v_sq = _run_once(q_inj)
        if volt_var:
            v_pre = np.sqrt(np.clip(v_sq, 0.0, None))
            for idx in (p_by_bus.keys() if p_by_bus else f.zone_indices):
                dv = float(v_pre[int(idx)]) - 0.99
                if dv < -0.015:
                    q_auto = max(-q_max_kvar, 1200.0 * (dv + 0.015))
                elif dv > 0.025:
                    q_auto = min(q_max_kvar, 1200.0 * (dv - 0.025))
                else:
                    q_auto = 0.0
                q_inj[int(idx)] = q_inj.get(int(idx), 0.0) + q_auto
            p_branch, q_branch, v_sq = _run_once(q_inj)

        s_mva = np.sqrt(p_branch ** 2 + q_branch ** 2) * f.base_mva
        v_pu = np.sqrt(np.clip(v_sq, 0.0, None))
        loading = np.divide(s_mva, f.rates, out=np.full_like(s_mva, np.inf), where=f.rates > 0)
        feasible = bool(
            np.all(v_sq >= f.v_min ** 2 - 1e-12)
            and np.all(v_sq <= f.v_max ** 2 + 1e-12)
            and np.all(s_mva <= f.rates + 1e-9)
        )
        return GridResult(
            v_pu=v_pu,
            p_branch_kw=p_branch * 1000.0 * f.base_mva,
            q_branch_kvar=q_branch * 1000.0 * f.base_mva,
            s_branch_mva=s_mva,
            feasible=feasible,
            v_min=float(v_pu.min()),
            v_max=float(v_pu.max()),
            max_loading=float(loading.max()),
        )

    def compute_voltage_sensitivity_v2_per_kw(self, target_bus: int, zea_buses: np.ndarray) -> np.ndarray:
        """提取指定薄弱母线对各区有功注入的线性电压平方灵敏度 -d(V^2)/dP_z（(Z,), >0）。"""
        f = self.feeder
        path_r = f.d_path[int(target_bus)] * f.r_arr
        return np.maximum(2.0 * (path_r @ f.m_sub[:, zea_buses]) / (1000.0 * f.base_mva), 1e-9)

    def feasible_interval(
        self,
        load_mult: float,
        pv_kw: float,
        lo: float = -200.0,
        hi: float = 300.0,
        n: int = 241,
    ) -> Tuple[float, float]:
        """扫描主分区节点的配电网可行有功注入区间 (L, H)（kW）。"""
        return self.feasible_interval_at_bus(self.feeder.zone_idx, load_mult, pv_kw, lo, hi, n)

    def feasible_interval_at_bus(
        self,
        bus_idx: int,
        load_mult: float,
        pv_kw: float,
        lo: float = -200.0,
        hi: float = 300.0,
        n: int = 241,
    ) -> Tuple[float, float]:
        """扫描指定节点注入功率，返回包含 0 的可行区间 (L, H)（kW）。"""
        grid = np.linspace(lo, hi, n)
        ok = np.array([
            self.solve_multi({int(bus_idx): float(p)}, load_mult=load_mult, pv_kw=pv_kw).feasible
            for p in grid
        ])
        if not ok.any():
            return float("nan"), float("nan")
        zero_idx = int(np.argmin(np.abs(grid)))
        if ok[zero_idx]:
            start, end = zero_idx, zero_idx
            while start > 0 and ok[start - 1]:
                start -= 1
            while end < n - 1 and ok[end + 1]:
                end += 1
        else:
            best_start, best_end, s = 0, -1, None
            for i, flag in enumerate(ok):
                if flag and s is None:
                    s = i
                if not flag and s is not None:
                    if i - 1 - s > best_end - best_start:
                        best_start, best_end = s, i - 1
                    s = None
            if s is not None and n - 1 - s > best_end - best_start:
                best_start, best_end = s, n - 1
            start, end = best_start, best_end
        return float(grid[start]), float(grid[end])
