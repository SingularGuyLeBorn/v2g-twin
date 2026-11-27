"""IEEE 33 节点辐射状配电网的 LinDistFlow 潮流与并网可行区间。

模型是线性的：给定各节点净注入功率，从叶向根累加支路功率，再从根向叶
计算电压幅值平方。它忽略网损，适合最小闭环；重载和反送场景应再用完整
AC 潮流复核。
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Branch:
    from_bus: int
    to_bus: int
    r_pu: float
    x_pu: float
    rate_mva: float


@dataclass
class GridResult:
    v_pu: np.ndarray
    p_branch_kw: np.ndarray
    q_branch_kvar: np.ndarray
    s_branch_mva: np.ndarray
    feasible: bool
    v_min: float
    v_max: float
    max_loading: float


class Case33:
    """辐射状馈线。节点编号 1..N，内部转成 0..N-1。"""

    def __init__(self, bus_p_kw, bus_q_kvar, branches, zone_bus=18,
                 zone_buses=None, base_mva=10.0, v_min=0.94, v_max=1.06):
        self.bus_p_kw = np.asarray(bus_p_kw, dtype=float)
        self.bus_q_kvar = np.asarray(bus_q_kvar, dtype=float)
        self.branches = list(branches)
        buses = zone_buses if zone_buses is not None else (zone_bus,)
        self.zone_indices = [int(b) - 1 for b in buses]
        self.zone_idx = self.zone_indices[0]
        self.pv_bus_idx = 18 - 1 if len(bus_p_kw) >= 18 else -1
        self.base_mva = float(base_mva)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.n_bus = len(self.bus_p_kw)
        if len(self.bus_q_kvar) != self.n_bus:
            raise ValueError("bus_p_kw 与 bus_q_kvar 长度不一致")
        self._build_tree()

    def _build_tree(self):
        """按 from_bus 建立父子关系，并生成根到叶的遍历顺序。"""
        self.children = [[] for _ in range(self.n_bus)]
        for bi, br in enumerate(self.branches):
            parent = br.from_bus - 1
            child = br.to_bus - 1
            if not (0 <= parent < self.n_bus and 0 <= child < self.n_bus):
                raise ValueError("支路节点编号越界")
            self.children[parent].append(bi)

        order = []
        seen = {0}
        queue = [0]
        while queue:
            u = queue.pop(0)
            for bi in self.children[u]:
                v = self.branches[bi].to_bus - 1
                if v in seen:
                    raise ValueError("支路不构成树")
                seen.add(v)
                order.append(bi)
                queue.append(v)
        if len(order) != len(self.branches):
            raise ValueError("存在未连通的节点或支路")
        self.branch_order = order
        self.reverse_order = list(reversed(order))

    def solve(self, p_zone_kw: float = 0.0, load_mult: float = 1.0,
              pv_kw: float = 0.0) -> GridResult:
        """给定分区功率、负荷倍率和光伏出力，算潮流。"""
        return self.solve_multi({self.zone_idx: p_zone_kw}, load_mult, pv_kw)

    def solve_multi(self, p_by_bus=None, load_mult: float = 1.0,
                    pv_kw: float = 0.0, q_by_bus=None,
                    volt_var: bool = False, q_max_kvar: float = 35.0) -> GridResult:
        """多节点注入的 LinDistFlow；支持 Imp-11 有功-无功 ``q_by_bus`` 与 Volt-VAR 下垂调压。

        ``p > 0`` 表示从电网取电，``pv_kw > 0`` 表示在 18 号节点注入。
        ``volt_var=True`` 时根据首次前推电压自动产生逆变器感/容性无功 ``Q`` 支撑电压。
        """
        def _run_once(q_extra):
            p_net_kw = self.bus_p_kw * load_mult
            q_net_kvar = self.bus_q_kvar * load_mult
            for idx, p_kw in (p_by_bus or {}).items():
                if not (0 <= int(idx) < self.n_bus):
                    raise ValueError("注入节点越界")
                p_net_kw[int(idx)] += float(p_kw)
            for idx, q_kvar in (q_extra or {}).items():
                if 0 <= int(idx) < self.n_bus:
                    q_net_kvar[int(idx)] += float(q_kvar)
            if self.pv_bus_idx >= 0:
                p_net_kw[self.pv_bus_idx] -= pv_kw

            p_pu = p_net_kw / 1000.0 / self.base_mva
            q_pu = q_net_kvar / 1000.0 / self.base_mva
            n_branch = len(self.branches)
            p_branch = np.zeros(n_branch)
            q_branch = np.zeros(n_branch)
            for bi in self.reverse_order:
                br = self.branches[bi]
                j = br.to_bus - 1
                p_branch[bi] = p_pu[j] + sum(p_branch[cb] for cb in self.children[j])
                q_branch[bi] = q_pu[j] + sum(q_branch[cb] for cb in self.children[j])
            v_sq = np.ones(self.n_bus)
            for bi in self.branch_order:
                br = self.branches[bi]
                i = br.from_bus - 1
                j = br.to_bus - 1
                v_sq[j] = v_sq[i] - 2.0 * (br.r_pu * p_branch[bi] + br.x_pu * q_branch[bi])
            return p_branch, q_branch, v_sq

        q_inj = dict(q_by_bus or {})
        p_branch, q_branch, v_sq = _run_once(q_inj)
        if volt_var:
            v_pre = np.sqrt(np.clip(v_sq, 0.0, None))
            for idx in (p_by_bus.keys() if p_by_bus else self.zone_indices):
                # 欠压发出容性无功（q_net 减小），过压吸收感性无功（q_net 增大）
                dv = float(v_pre[int(idx)]) - 0.99
                if dv < -0.015:
                    q_auto = max(-q_max_kvar, 1200.0 * (dv + 0.015))
                elif dv > 0.025:
                    q_auto = min(q_max_kvar, 1200.0 * (dv - 0.025))
                else:
                    q_auto = 0.0
                q_inj[int(idx)] = q_inj.get(int(idx), 0.0) + q_auto
            p_branch, q_branch, v_sq = _run_once(q_inj)

        s_mva = np.sqrt(p_branch ** 2 + q_branch ** 2) * self.base_mva
        v_pu = np.sqrt(np.clip(v_sq, 0.0, None))
        rates = np.array([br.rate_mva for br in self.branches])
        loading = np.divide(s_mva, rates, out=np.full_like(s_mva, np.inf),
                            where=rates > 0)

        feasible = bool(
            np.all(v_sq >= self.v_min ** 2 - 1e-12)
            and np.all(v_sq <= self.v_max ** 2 + 1e-12)
            and np.all(s_mva <= rates + 1e-9)
        )
        return GridResult(
            v_pu=v_pu,
            p_branch_kw=p_branch * 1000.0 * self.base_mva,
            q_branch_kvar=q_branch * 1000.0 * self.base_mva,
            s_branch_mva=s_mva,
            feasible=feasible,
            v_min=float(v_pu.min()),
            v_max=float(v_pu.max()),
            max_loading=float(loading.max()),
        )

    def feasible_interval(self, load_mult: float, pv_kw: float,
                          lo: float = -200.0, hi: float = 300.0,
                          n: int = 241):
        """扫描第一个分区节点的功率，返回包含 0 的可行区间。"""
        return self.feasible_interval_at_bus(
            self.zone_idx, load_mult, pv_kw, lo, hi, n
        )

    def feasible_interval_at_bus(self, bus_idx: int, load_mult: float,
                                 pv_kw: float, lo: float = -200.0,
                                 hi: float = 300.0, n: int = 241):
        """扫描单个节点注入功率，返回包含 0 的可行区间 (L, H)，单位 kW。"""
        grid = np.linspace(lo, hi, n)
        ok = np.array([
            self.solve_multi(
                {bus_idx: float(p)}, load_mult=load_mult, pv_kw=pv_kw
            ).feasible
            for p in grid
        ])
        if not ok.any():
            return float("nan"), float("nan")

        # 找到包含 0 的连续可行段；0 不可行时取最长的一段。
        zero_idx = int(np.argmin(np.abs(grid)))
        if ok[zero_idx]:
            start = zero_idx
            end = zero_idx
            while start > 0 and ok[start - 1]:
                start -= 1
            while end < n - 1 and ok[end + 1]:
                end += 1
        else:
            best_start, best_end = 0, -1
            s = None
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


def load_case33(data_dir=None, zone_buses=None) -> Case33:
    """从 data/ 读取 33 节点参数。"""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir = Path(data_dir)

    bus_p, bus_q = [], []
    with open(data_dir / "bus.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bus_p.append(float(row["p_kw"]))
            bus_q.append(float(row["q_kvar"]))

    branches = []
    with open(data_dir / "branch.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            branches.append(
                Branch(
                    from_bus=int(row["from_bus"]),
                    to_bus=int(row["to_bus"]),
                    r_pu=float(row["r_pu"]),
                    x_pu=float(row["x_pu"]),
                    rate_mva=float(row["rate_mva"]),
                )
            )
    return Case33(bus_p, bus_q, branches, zone_buses=zone_buses)
