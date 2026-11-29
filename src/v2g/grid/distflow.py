"""IEEE 33 节点辐射状配电网的 LinDistFlow 潮流与并网可行区间。

模型是线性的：给定各节点净注入功率，从叶向根累加支路功率，再从根向叶
计算电压幅值平方。它忽略网损，适合最小闭环；重载和反送场景应再用完整
AC 潮流复核。
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from ..core.paths import DATA_DIR


@dataclass(frozen=True)
class Branch:
    """一条馈线支路（标幺值参数 + 热稳定容量）。"""

    from_bus: int    # 父节点（靠电源侧，1..33）
    to_bus: int      # 子节点（靠负荷侧）
    r_pu: float      # 电阻（标幺值）
    x_pu: float      # 电抗（标幺值）
    rate_mva: float  # 热稳定容量上限（MVA）


@dataclass
class GridResult:
    """一次潮流计算的结果快照。"""

    v_pu: np.ndarray          # 各节点电压幅值（标幺值）
    p_branch_kw: np.ndarray   # 各支路有功潮流（kW，父→子为正）
    q_branch_kvar: np.ndarray # 各支路无功潮流（kvar）
    s_branch_mva: np.ndarray  # 各支路视在功率（MVA）
    feasible: bool            # 电压与热约束是否全部满足
    v_min: float              # 最低节点电压（标幺）
    v_max: float              # 最高节点电压（标幺）
    max_loading: float        # 最大支路负载率（s / rate）


@dataclass
class SOCPResult:
    """二阶锥松弛支路潮流（DistFlow SOCP-OPF）结果。"""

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

        # 预计算三个稀疏结构矩阵，把"沿树累加"的循环代数化，
        # 供 LinDistFlow / SOCP-OPF 全向量化复用：
        #   m_sub[e, j] = 1  若节点 j 在支路 e 的子树内（支路潮流 = 子树净注入和）
        #   e_sub[e, e2] = 1 若支路 e2 在支路 e 下游（网损沿路径累积）
        #   d_path[j, e] = 1 若支路 e 在根到节点 j 的路径上（电压沿路径跌落）
        nb = len(self.branches)
        self._from_idx = np.array([b.from_bus - 1 for b in self.branches], dtype=int)
        self._to_idx = np.array([b.to_bus - 1 for b in self.branches], dtype=int)
        self._r_arr = np.array([b.r_pu for b in self.branches], dtype=float)
        self._x_arr = np.array([b.x_pu for b in self.branches], dtype=float)
        self._rates = np.array([b.rate_mva for b in self.branches], dtype=float)

        m_sub = np.zeros((nb, self.n_bus), dtype=float)
        e_sub = np.zeros((nb, nb), dtype=float)
        d_path = np.zeros((self.n_bus, nb), dtype=float)

        parent_branch = {}
        for bi, b in enumerate(self.branches):
            parent_branch[b.to_bus - 1] = bi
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
                if m_sub[bi, self._to_idx[bi2]] > 0.5:
                    e_sub[bi, bi2] = 1.0

        self._m_sub = m_sub
        self._e_sub = e_sub
        self._d_path = d_path

    def solve(self, p_zone_kw: float = 0.0, load_mult: float = 1.0,
              pv_kw: float = 0.0) -> GridResult:
        """给定分区功率、负荷倍率和光伏出力，算潮流。"""
        return self.solve_multi({self.zone_idx: p_zone_kw}, load_mult, pv_kw)

    def solve_multi(self, p_by_bus=None, load_mult: float = 1.0,
                    pv_kw: float = 0.0, q_by_bus=None,
                    volt_var: bool = False, q_max_kvar: float = 35.0) -> GridResult:
        """多节点注入的 LinDistFlow；支持 有功-无功 ``q_by_bus`` 与 Volt-VAR 下垂调压。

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
        # Volt-VAR 下垂：先按无功为零前推一遍电压，再按欠/过压产生无功支撑并重算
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

    def adjacency_matrix(self, self_loops: bool = True) -> np.ndarray:
        """返回无向归一化图邻接矩阵（供 GNN-MAPPO 拓扑感知）。"""
        adj = np.eye(self.n_bus, dtype=np.float32) if self_loops else np.zeros((self.n_bus, self.n_bus), dtype=np.float32)
        for br in self.branches:
            u, v = br.from_bus - 1, br.to_bus - 1
            adj[u, v] = 1.0
            adj[v, u] = 1.0
        deg = np.maximum(1.0, adj.sum(axis=1, keepdims=True))
        return adj / np.sqrt(deg @ deg.T)

    def reconfigure_tie(
        self,
        open_edge: Tuple[int, int] = (11, 12),
        close_edge: Tuple[int, int] = (22, 12),
        r_pu: float = 0.04,
        x_pu: float = 0.04,
        rate_mva: float = 3.0,
    ) -> "Case33":
        """构造开关重构/故障转供后的径向新拓扑 ``Case33``。"""
        o_pair = {int(open_edge[0]), int(open_edge[1])}
        undirected = {i: [] for i in range(1, self.n_bus + 1)}
        edge_attr = {}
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

        new_branches = []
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
        return Case33(self.bus_p_kw, self.bus_q_kvar, new_branches, zone_buses=zones,
                      base_mva=self.base_mva, v_min=self.v_min, v_max=self.v_max)

    def solve_socp_multi(
        self,
        p_by_bus: Optional[Dict[int, float]] = None,
        load_mult: float = 1.0,
        pv_kw: float = 0.0,
        q_max_kvar: float = 40.0,
        optimize_p: bool = False,
        p_bounds_by_bus: Optional[Dict[int, Tuple[float, float]]] = None,
        loss_weight: float = 8.0,
    ) -> SOCPResult:
        """精确支路潮流二阶锥松弛最优化（DistFlow SOCP-OPF）。

        同时计及支路有功/无功网损（``r*ell``, ``x*ell``）、旋转二阶锥松弛
        （``v_i * ell_e = P_e^2 + Q_e^2`` 收敛至紧界）、电压幅值与支路容量热约束。
        """
        import warnings

        zones = sorted((p_by_bus or {}).keys()) if p_by_bus else list(self.zone_indices)
        nz = len(zones)
        scale_kw = 1000.0 * self.base_mva

        p_base = self.bus_p_kw * load_mult / scale_kw
        q_base = self.bus_q_kvar * load_mult / scale_kw
        if self.pv_bus_idx >= 0:
            p_base[self.pv_bus_idx] -= pv_kw / scale_kw

        p_ref = np.array([float((p_by_bus or {}).get(z, 0.0)) / scale_kw for z in zones], dtype=float)
        r, x = self._r_arr, self._x_arr
        z2 = r ** 2 + x ** 2
        rates_pu_sq = (self._rates / self.base_mva) ** 2
        v_min_sq = self.v_min ** 2
        v_max_sq = self.v_max ** 2
        q_max_pu = float(q_max_kvar) / scale_kw

        def _exact_distflow(vec):
            if optimize_p:
                p_z = np.asarray(vec[:nz], dtype=float)
                q_z = np.asarray(vec[nz:2 * nz], dtype=float)
            else:
                p_z = p_ref
                q_z = np.asarray(vec[:nz], dtype=float)
            p_bus = p_base.copy()
            q_bus = q_base.copy()
            for i, z in enumerate(zones):
                p_bus[z] += p_z[i]
                q_bus[z] += q_z[i]
            p_lin = self._m_sub @ p_bus
            q_lin = self._m_sub @ q_bus
            # DistFlow 方程的不动点迭代（6 步收敛）：
            #   支路潮流 P,Q = 线性子树和 + 下游网损 r·ℓ, x·ℓ
            #   电压 v² = 1 - 2(rP+xQ) 路径和 + |z|²ℓ 路径和
            #   电流平方 ℓ = (P²+Q²)/v_from —— 即二阶锥 v·ℓ ≥ P²+Q² 收紧后的等式
            ell = np.zeros(len(r), dtype=float)
            for _ in range(6):
                P = p_lin + self._e_sub @ (r * ell)
                Q = q_lin + self._e_sub @ (x * ell)
                v_sq = 1.0 - 2.0 * (self._d_path @ (r * P + x * Q)) + self._d_path @ (z2 * ell)
                v_from = np.maximum(0.45, v_sq[self._from_idx])
                ell = (P ** 2 + Q ** 2) / v_from
            P = p_lin + self._e_sub @ (r * ell)
            Q = q_lin + self._e_sub @ (x * ell)
            v_sq = 1.0 - 2.0 * (self._d_path @ (r * P + x * Q)) + self._d_path @ (z2 * ell)
            return p_z, q_z, ell, P, Q, v_sq

        def _obj(vec):
            # 目标 = 网损 + EV 计划跟踪偏差 + 电压偏移 + 无功正则（权重经量纲调平）
            p_z, q_z, ell, _, _, v_sq = _exact_distflow(vec)
            p_loss = float(np.sum(r * ell)) * scale_kw
            track_err = float(np.sum(((p_z - p_ref) * scale_kw) ** 2)) * 0.08 if optimize_p else 0.0
            v_dev = float(np.mean((v_sq - 1.0) ** 2)) * 100.0
            q_reg = 0.002 * float(np.sum((q_z * scale_kw) ** 2))
            return loss_weight * p_loss + track_err + v_dev + q_reg

        def _ineq_cons(vec):
            _, _, _, P, Q, v_sq = _exact_distflow(vec)
            s_sq = P ** 2 + Q ** 2
            therm = (rates_pu_sq - s_sq) * 10.0
            v_lo = (v_sq[1:] - v_min_sq) * 100.0
            v_hi = (v_max_sq - v_sq[1:]) * 100.0
            return np.concatenate([therm, v_lo, v_hi])

        q0_z = np.zeros(nz, dtype=float)
        if optimize_p:
            x0 = np.concatenate([p_ref, q0_z])
            bnds = []
            for i, z in enumerate(zones):
                if p_bounds_by_bus and z in p_bounds_by_bus:
                    lo_p, hi_p = p_bounds_by_bus[z]
                    bnds.append((min(lo_p, hi_p) / scale_kw, max(lo_p, hi_p) / scale_kw))
                else:
                    bnds.append((-0.04, 0.04))
            bnds += [(-q_max_pu, q_max_pu)] * nz
        else:
            x0 = q0_z
            bnds = [(-q_max_pu, q_max_pu)] * nz

        # 按可行域裁剪初值，避免 SLSQP 边界微调告警
        x0 = np.array([np.clip(x0[i], bnds[i][0], bnds[i][1]) for i in range(len(x0))], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = minimize(
                _obj, x0, method="SLSQP", bounds=bnds,
                constraints=[{"type": "ineq", "fun": _ineq_cons}],
                options={"maxiter": 45, "ftol": 1e-7},
            )
        x_sol = np.array([np.clip(res.x[i], bnds[i][0], bnds[i][1]) for i in range(len(res.x))], dtype=float)
        p_z, q_z, ell, P, Q, v_sq = _exact_distflow(x_sol)
        v_pu = np.sqrt(np.clip(v_sq, 0.0, None))
        s_mva = np.sqrt(P ** 2 + Q ** 2) * self.base_mva
        loading = np.divide(s_mva, self._rates, out=np.full_like(s_mva, np.inf), where=self._rates > 0)
        cone_gap = np.abs(v_sq[self._from_idx] * ell - (P ** 2 + Q ** 2))
        feasible = bool(
            np.all(v_pu[1:] >= self.v_min - 1e-4)
            and np.all(v_pu[1:] <= self.v_max + 1e-4)
            and np.all(s_mva <= self._rates + 1e-4)
        )
        return SOCPResult(
            v_pu=v_pu,
            p_branch_kw=P * scale_kw,
            q_branch_kvar=Q * scale_kw,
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


def load_case33(data_dir=None, zone_buses=None) -> Case33:
    """从 data/ 读取 33 节点参数。"""
    if data_dir is None:
        data_dir = DATA_DIR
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
