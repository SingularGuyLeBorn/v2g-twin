"""多区分布式一致性 ADMM 与异步 Gossip ADMM 协调策略（启发式共识，不承诺凸收敛）。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...core.timebase import DT_15MIN_HOURS
from ...problem.dispatch.edge_workload import ZEAConfig
from ...problem.dispatch.information_contracts import Observation


class DistributedADMMPolicy:
    """多区启发式一致性 ADMM 协调策略（同时支持单站多母线与全年 ZEA 架构）。"""

    name = "distributed_admm"
    style = "projected"

    def __init__(
        self,
        zone_buses: Tuple[int, ...] = (6, 18, 30),
        rho: float = 0.08,
        n_iters: int = 12,
        eta_c: float = 0.95,
        eta_d: float = 0.95,
        zeas: Optional[Sequence[ZEAConfig]] = None,
    ) -> None:
        self.zone_buses = tuple(int(b) for b in zone_buses)
        self.rho = float(rho)
        self.n_iters = int(n_iters)
        self.eta_c = float(eta_c)
        self.eta_d = float(eta_d)
        self.zeas: Optional[List[ZEAConfig]] = list(zeas) if zeas is not None else None
        self.bus_shadow = np.array([0.02 * (b / 30.0) for b in self.zone_buses], dtype=np.float64)

    def act(self, obs: Any) -> np.ndarray:
        """根据输入是全年 Observation 还是单站观测字典自动分派。"""
        if isinstance(obs, Observation):
            return self._act_annual(obs)
        return self._act_single_station(obs)

    def _act_single_station(self, obs: Dict[str, Any]) -> np.ndarray:
        if obs["present_count"] <= 0:
            return np.zeros(3, dtype=np.float64)
        lo, hi = float(obs["lo_kw"]), float(obs["hi_kw"])
        if hi <= lo + 1e-9:
            return np.array([lo, 0.0, 0.0], dtype=np.float64)

        k = min(int(obs["step_idx"]), len(obs["buy_curve"]) - 1)
        p_buy = float(obs["buy_curve"][k])
        p_sell = float(obs["sell_curve"][k])
        p_res = float(obs["reserve_curve"][k])
        c_deg = float(obs["c_deg"])
        gap_kwh = float(obs["gap_kwh"])

        n_z = max(1, len(self.zone_buses))
        lo_z, hi_z = lo / n_z, hi / n_z
        p_z = np.full(n_z, np.clip(gap_kwh / max(1.0, n_z * 2.0), lo_z, hi_z), dtype=np.float64)
        z_bar = float(np.mean(p_z))
        u_dual = np.zeros(n_z, dtype=np.float64)

        slope_chg = (p_buy + c_deg * self.eta_c) * DT_15MIN_HOURS
        slope_dis = (-p_sell + c_deg / self.eta_d) * DT_15MIN_HOURS
        req_fill = max(0.0, gap_kwh / max(0.25, 4.0 * n_z))

        for _ in range(self.n_iters):
            for zi in range(n_z):
                target_zi = req_fill if gap_kwh > 0.1 else (lo_z * 0.15 if slope_dis < 0 else 0.0)
                if p_buy <= 0.68 and gap_kwh > 0.1:
                    target_zi = hi_z * 0.75
                elif p_buy >= 0.95 and gap_kwh > 0.1:
                    target_zi = lo_z
                adj = -(slope_chg + self.bus_shadow[zi]) * 5.0
                cand = (target_zi + self.rho * (z_bar - u_dual[zi]) + 0.1 * adj) / (1.0 + self.rho)
                p_z[zi] = float(np.clip(cand, lo_z, hi_z))
            z_new = float(np.clip(np.mean(p_z + u_dual), lo_z, hi_z))
            if gap_kwh <= 0.1 and p_res > 0.0:
                z_new = float(np.clip(0.5 * z_new + 0.5 * (0.5 * (lo_z + hi_z)), lo_z, hi_z))
            u_dual += p_z - z_new
            z_bar = z_new

        base = float(np.clip(np.sum(p_z), lo, hi))
        return np.array([base, max(0.0, base - lo), max(0.0, hi - base)], dtype=np.float64)

    def _act_annual(self, obs: Observation) -> np.ndarray:
        assert self.zeas is not None
        Z = len(self.zeas)
        da = obs.day_ahead_slot
        flex = obs.battery_flex
        max_ev = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        max_sv = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        max_vfc = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)

        ev_need = np.clip(0.55 * obs.belief_state[:, 0] + 0.45 * obs.raw_telemetry_norm[:, 0], 0.0, 2.0) * max_ev
        lam_v = max(0.0, (0.948 - obs.grid_obs.prev_v_min_pu) * 200.0)
        p_ev = np.clip(ev_need - lam_v * 0.5, flex.lo_kw, flex.hi_kw)
        for _ in range(self.n_iters):
            mean_ev = float(np.mean(p_ev))
            p_ev = np.clip((ev_need + self.rho * mean_ev - lam_v * 0.25) / (1.0 + self.rho), flex.lo_kw, flex.hi_kw)

        sv_need = np.clip(obs.raw_telemetry_norm[:, 1] + 0.4 * obs.belief_state[:, 1], 0.0, 1.5) * max_sv
        mig = np.clip(0.30 * np.maximum(sv_need - da["s_ref"], 0.0), 0.0, da["b_mig_bar"])
        sv = np.clip(sv_need - mig, 0.0, da["u_sv_hi"])
        vfc = np.clip(0.20 * np.maximum(sv_need - sv - mig, 0.0), 0.0, max_vfc)
        return np.column_stack([p_ev, sv, mig, vfc]).astype(np.float64)


class AsyncGossipADMMPolicy(DistributedADMMPolicy):
    """异步点对点 Gossip-ADMM（每步随机局部邻居交换，应对弱通信链路）。"""

    name = "async_gossip_admm"

    def __init__(self, *args: Any, drop_prob: float = 0.20, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.drop_prob = float(drop_prob)
        self._rng = np.random.default_rng(int(seed))

    def _act_annual(self, obs: Observation) -> np.ndarray:
        res = super()._act_annual(obs)
        # 模拟 Gossip 链路随机丢包下的保守平滑融合
        keep = self._rng.random(len(self.zeas)) >= self.drop_prob
        da = obs.day_ahead_slot
        res[:, 0] = np.where(keep, res[:, 0], 0.5 * (res[:, 0] + da["p_ref_ch"]))
        return res
