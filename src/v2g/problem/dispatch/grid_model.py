"""P3 配电网物理规格与拓扑结构定义（纯定义，潮流数值计算位于 solvers/network/）。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from ...core.paths import resolve_data_file


@dataclass(frozen=True)
class Branch:
    """一条辐射状馈线支路（标幺值阻抗参数与热稳容量上限）。"""

    from_bus: int    # 父节点（靠电源侧，1..N）
    to_bus: int      # 子节点（靠负荷侧，1..N）
    r_pu: float      # 支路电阻（标幺值）
    x_pu: float      # 支路电抗（标幺值）
    rate_mva: float  # 热稳定容量上限（MVA）


@dataclass
class GridResult:
    """一次 LinDistFlow 潮流计算的结果快照。"""

    v_pu: np.ndarray           # (N_bus,) 各节点电压幅值（p.u.）
    p_branch_kw: np.ndarray    # (N_br,) 各支路有功潮流（kW）
    q_branch_kvar: np.ndarray  # (N_br,) 各支路无功潮流（kvar）
    s_branch_mva: np.ndarray   # (N_br,) 各支路视在功率（MVA）
    feasible: bool             # 电压与支路热稳约束是否全部满足
    v_min: float               # 最低节点电压（p.u.）
    v_max: float               # 最高节点电压（p.u.）
    max_loading: float         # 最大支路负载率（s / rate）


@dataclass
class ACResult:
    """精确前推回代 AC 潮流结果（包含迭代收敛残差 convergence_residual 与 LinDistFlow 偏差 ldf_ac_gap）。"""

    v_pu: np.ndarray              # (N_bus,) 各节点复电压幅值（p.u.）
    iterations: int               # 实际前推回代迭代次数
    converged: bool               # 是否在 tol 内收敛
    convergence_residual: float   # 末次迭代最大节点电压修正量（真正收敛判据）
    ldf_ac_gap: float             # 与 LinDistFlow 电压幅值的最大偏差（p.u.）


@dataclass
class ExactDistFlowResult:
    """精确 DistFlow 非线性分支潮流优化结果。"""

    v_pu: np.ndarray
    p_branch_kw: np.ndarray
    q_branch_kvar: np.ndarray
    ell_pu: np.ndarray
    p_loss_kw: float
    cone_gap_max: float
    p_ev_kw: Dict[int, float]
    q_ev_kvar: Dict[int, float]
    feasible: bool
    v_min: float
    v_max: float
    max_loading: float
    converged: bool


@runtime_checkable
class FeederSolverProtocol(Protocol):
    """配电网潮流求解器抽象协议（problem 层通过此协议调用网络求解）。"""

    def solve_multi(
        self,
        p_by_bus: Optional[Dict[int, float]] = None,
        load_mult: float = 1.0,
        pv_kw: float = 0.0,
        q_by_bus: Optional[Dict[int, float]] = None,
        volt_var: bool = False,
        q_max_kvar: float = 35.0,
    ) -> GridResult:
        ...


class GridFeederSpec:
    """辐射状配电网规格与树拓扑关联矩阵（节点编号 1..N，内部转 0..N-1）。"""

    def __init__(
        self,
        bus_p_kw: np.ndarray | list,
        bus_q_kvar: np.ndarray | list,
        branches: list[Branch],
        zone_bus: int = 18,
        zone_buses: Optional[Tuple[int, ...]] = None,
        base_mva: float = 10.0,
        v_min: float = 0.94,
        v_max: float = 1.06,
    ) -> None:
        self.bus_p_kw = np.asarray(bus_p_kw, dtype=np.float64)
        self.bus_q_kvar = np.asarray(bus_q_kvar, dtype=np.float64)
        self.branches = list(branches)
        buses = zone_buses if zone_buses is not None else (zone_bus,)
        self.zone_indices = [int(b) - 1 for b in buses]
        self.zone_idx = self.zone_indices[0]
        self.pv_bus_idx = 18 - 1 if len(self.bus_p_kw) >= 18 else -1
        self.base_mva = float(base_mva)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.n_bus = len(self.bus_p_kw)
        if len(self.bus_q_kvar) != self.n_bus:
            raise ValueError("bus_p_kw 与 bus_q_kvar 长度不一致")
        self._build_tree()

    def _build_tree(self) -> None:
        """构建父子邻接关系与子树/路径稀疏结构矩阵（供 LinDistFlow / 灵敏度 / AC 复用）。"""
        self.children: list[list[int]] = [[] for _ in range(self.n_bus)]
        for bi, br in enumerate(self.branches):
            parent, child = br.from_bus - 1, br.to_bus - 1
            if not (0 <= parent < self.n_bus and 0 <= child < self.n_bus):
                raise ValueError("支路节点编号越界")
            self.children[parent].append(bi)

        order: list[int] = []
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

        nb = len(self.branches)
        self.from_idx = np.array([b.from_bus - 1 for b in self.branches], dtype=int)
        self.to_idx = np.array([b.to_bus - 1 for b in self.branches], dtype=int)
        self.r_arr = np.array([b.r_pu for b in self.branches], dtype=np.float64)
        self.x_arr = np.array([b.x_pu for b in self.branches], dtype=np.float64)
        self.rates = np.array([b.rate_mva for b in self.branches], dtype=np.float64)

        m_sub = np.zeros((nb, self.n_bus), dtype=np.float64)
        e_sub = np.zeros((nb, nb), dtype=np.float64)
        d_path = np.zeros((self.n_bus, nb), dtype=np.float64)
        parent_branch: Dict[int, int] = {b.to_bus - 1: bi for bi, b in enumerate(self.branches)}
        for bus_j in range(1, self.n_bus):
            cur = bus_j
            while cur in parent_branch:
                bi = parent_branch[cur]
                d_path[bus_j, bi] = 1.0
                m_sub[bi, bus_j] = 1.0
                cur = self.branches[bi].from_bus - 1
        for bi in range(nb):
            e_sub[bi, bi] = 1.0
            for bi2 in range(nb):
                if m_sub[bi, self.to_idx[bi2]] > 0.5:
                    e_sub[bi, bi2] = 1.0
        self.m_sub = m_sub
        self.e_sub = e_sub
        self.d_path = d_path

    def adjacency_matrix(self, self_loops: bool = True) -> np.ndarray:
        """返回无向归一化图邻接矩阵（供 GNN-MAPPO 拓扑感知）。"""
        adj = np.eye(self.n_bus, dtype=np.float32) if self_loops else np.zeros((self.n_bus, self.n_bus), dtype=np.float32)
        for br in self.branches:
            u, v = br.from_bus - 1, br.to_bus - 1
            adj[u, v] = 1.0
            adj[v, u] = 1.0
        deg = np.maximum(1.0, adj.sum(axis=1, keepdims=True))
        return adj / np.sqrt(deg @ deg.T)

    def build_zea_hop_adjacency(self, zea_bus_indices: list[int], decay: float = 0.28) -> np.ndarray:
        """按馈线树上母线间最短跳数构建区域图归一化邻接矩阵 (Z, Z)。"""
        tree_adj = np.zeros((self.n_bus, self.n_bus), dtype=np.float64)
        for br in self.branches:
            u, v = br.from_bus - 1, br.to_bus - 1
            tree_adj[u, v] = tree_adj[v, u] = 1.0
        hop_dist = np.full((self.n_bus, self.n_bus), 99, dtype=int)
        for src in range(self.n_bus):
            hop_dist[src, src] = 0
            q = [src]
            while q:
                u = q.pop(0)
                for v in np.where(tree_adj[u] > 0)[0]:
                    if hop_dist[src, v] > hop_dist[src, u] + 1:
                        hop_dist[src, v] = hop_dist[src, u] + 1
                        q.append(int(v))
        nz = len(zea_bus_indices)
        weights = np.zeros((nz, nz), dtype=np.float64)
        for i in range(nz):
            for j in range(nz):
                weights[i, j] = float(np.exp(-decay * hop_dist[zea_bus_indices[i], zea_bus_indices[j]]))
        return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)

    def reconfigure_tie(
        self,
        open_edge: Tuple[int, int] = (11, 12),
        close_edge: Tuple[int, int] = (22, 12),
        r_pu: float = 0.04,
        x_pu: float = 0.04,
        rate_mva: float = 3.0,
    ) -> "GridFeederSpec":
        """构造开关重构或故障转供后的新径向拓扑 GridFeederSpec。"""
        o_pair = {int(open_edge[0]), int(open_edge[1])}
        undirected: Dict[int, list[int]] = {i: [] for i in range(1, self.n_bus + 1)}
        edge_attr: Dict[frozenset[int], Tuple[float, float, float]] = {}
        for br in self.branches:
            pair = frozenset((br.from_bus, br.to_bus))
            if set(pair) == o_pair:
                continue
            undirected[br.from_bus].append(br.to_bus)
            undirected[br.to_bus].append(br.from_bus)
            edge_attr[pair] = (br.r_pu, br.x_pu, br.rate_mva)
        c_u, c_v = int(close_edge[0]), int(close_edge[1])
        undirected[c_u].append(c_v)
        undirected[c_v].append(c_u)
        edge_attr[frozenset((c_u, c_v))] = (float(r_pu), float(x_pu), float(rate_mva))

        new_branches: list[Branch] = []
        seen = {1}
        q = [1]
        while q:
            u = q.pop(0)
            for v in sorted(undirected[u]):
                if v not in seen:
                    seen.add(v)
                    r, x, rate = edge_attr[frozenset((u, v))]
                    new_branches.append(Branch(from_bus=u, to_bus=v, r_pu=r, x_pu=x, rate_mva=rate))
                    q.append(v)
        zones = tuple(idx + 1 for idx in self.zone_indices)
        return GridFeederSpec(
            self.bus_p_kw, self.bus_q_kvar, new_branches, zone_buses=zones,
            base_mva=self.base_mva, v_min=self.v_min, v_max=self.v_max,
        )


def load_case33_spec(
    data_dir: Optional[str | Path] = None,
    zone_buses: Optional[Tuple[int, ...]] = None,
    v_min: float = 0.94,
    v_max: float = 1.06,
) -> GridFeederSpec:
    """从 data/bus.csv 与 data/branch.csv 读取 IEEE 33 节点配电网规格。"""
    if data_dir is None:
        bus_path = resolve_data_file("bus.csv")
        branch_path = resolve_data_file("branch.csv")
    else:
        d = Path(data_dir)
        bus_path, branch_path = d / "bus.csv", d / "branch.csv"

    bus_p, bus_q = [], []
    with open(bus_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bus_p.append(float(row["p_kw"]))
            bus_q.append(float(row["q_kvar"]))
    branches: list[Branch] = []
    with open(branch_path, newline="", encoding="utf-8") as f:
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
    return GridFeederSpec(bus_p, bus_q, branches, zone_buses=zone_buses, v_min=v_min, v_max=v_max)


def build_reinforced_ieee33_spec(
    zone_bus_indices: list[int],
    v_min_pu: float = 0.940,
    v_max_pu: float = 1.060,
    impedance_scale: float = 0.32,
) -> GridFeederSpec:
    """构建面向 10-ZEA 城网的 20 kV 强化 IEEE 33 节点辐射状馈线规格。"""
    base = load_case33_spec(v_min=v_min_pu, v_max=v_max_pu)
    reinforced = [
        Branch(br.from_bus, br.to_bus, br.r_pu * impedance_scale, br.x_pu * impedance_scale,
               9.0 if br.from_bus <= 6 else 4.8)
        for br in base.branches
    ]
    return GridFeederSpec(
        bus_p_kw=base.bus_p_kw.copy(),
        bus_q_kvar=base.bus_q_kvar.copy(),
        branches=reinforced,
        zone_buses=tuple(int(idx) + 1 for idx in zone_bus_indices),
        base_mva=base.base_mva,
        v_min=v_min_pu,
        v_max=v_max_pu,
    )
