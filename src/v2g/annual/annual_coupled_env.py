"""全年（365 天）健康感知车–算–网三尺度耦合闭环物理环境。

职责边界（严格与算法求解器分离）：
  1. 维护各 ZEA 的 EV 充电/V2G 残余压力、FDL/BDL/IDL 算力队列与电池电–热–SOH 物理真值；
  2. 集成 XJTU 标定分箱循环老化与 Stanford Joule Arrhenius 日历老化，365 天跨日连续演进不重置；
  3. 执行两级硬安全层（Stage 1 解析包络/电池护盾投影 + Stage 2 精确电压灵敏度 HiGHS 缓解 LP）；
  4. 支持精确前推回代 AC 潮流事后审计，并维护单一物理真相的独立财务/寿命账本；
  5. 严禁导入任何求解器或基线控制器，所有算法仅通过观测与动作接口与本环境交互。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..battery.calendar_aging import CalendarAgingModel
from ..core.paths import DATA_DIR
from ..edge_service.safety_shield_and_filter import (
    ZEAKalmanBeliefFilter,
    project_zea_setpoints_to_envelope,
    solve_feeder_relief_allocation_lp,
)
from ..edge_service.zea_workload import (
    ZEAConfig,
    compute_marginal_service_power_kw_per_unit,
    compute_service_power_kw,
    step_edge_service_queues,
)
from ..grid.ac import solve_ac_multi
from ..grid.distflow import Branch, Case33, load_case33
from .annual_dataset import AnnualDataset
from .day_ahead_cvar_envelope import (
    DayAheadEnvelope,
    DayAheadEnvelopeConfig,
    synthesize_day_ahead_envelope,
)


@dataclass
class AnnualCoupledEnvConfig:
    """全年三尺度耦合闭环环境的物理、经济、安全与通信噪声参数。"""

    use_health_twin: bool = True         # 是否启用电池电热降额与健康老化反馈
    use_safety_shield: bool = True       # 是否启用两级硬安全投影与馈线缓解层
    use_kalman_belief: bool = True       # 观测侧是否使用卡尔曼滤波信念状态
    allow_v2g: bool = True               # 是否允许受控 V2G 反向放电
    audit_ac_power_flow: bool = False    # 是否每步执行精确前推回代 AC 潮流审计
    obs_noise_scale: float = 1.0         # ICT 量测噪声标准差倍率
    packet_drop_rate: float = 0.0        # 云–边通信丢包率（0.0..0.30）
    # 经济账本单价（CNY）
    v_loss_cny_per_pt: float = 1600.0    # 电池单包每 1 个 SOH 百分点折寿估值（CNY/pt）
    c_dev_ev_cny_kwh: float = 0.22       # 充电功率偏离日前基准惩罚（CNY/kWh）
    c_dev_sv_cny_unit: float = 0.018     # 算力速率偏离日前基准惩罚（CNY/unit）
    c_bdl_backlog_cny: float = 0.032     # BDL 队列积压持有成本（CNY/unit/h）
    c_idl_migration_cny: float = 0.022   # IDL 跨区迁移成本（CNY/unit）
    c_vfc_support_cny: float = 0.048     # VFC 临时辅助算力调用成本（CNY/unit）
    c_fdl_miss_cny: float = 1.60         # 关键任务 FDL 丢弃罚金（CNY/unit）
    c_idl_miss_cny: float = 0.42         # 交互任务 IDL 丢弃罚金（CNY/unit）
    c_ev_unserved_cny_kwh: float = 2.60  # 未满足 EV 充电缺口罚金（CNY/kWh）
    c_feeder_viol_cny: float = 420.0     # 配电网电压/支路越限罚金系数
    # 配电网运行安全红线
    v_min_pu: float = 0.940
    v_max_pu: float = 1.060
    max_branch_loading: float = 1.00
    seed: int = 0


def build_reinforced_ieee33_feeder(
    zeas: List[ZEAConfig], v_min_pu: float = 0.940, v_max_pu: float = 1.060
) -> Case33:
    """构建面向高密度 10-ZEA 城网的 20 kV 强化 IEEE 33 节点辐射状馈线。

    将标准 12.66 kV case33bw 标幺阻抗按 20 kV 城网折算（z_scale = 0.32），
    主干支路热稳 9.0 MVA、分支 4.8 MVA，使晚高峰无控负荷真实压低电压至 ~0.930 p.u.。
    """
    base_case = load_case33()
    impedance_scale = 0.32
    reinforced_branches = []
    for br in base_case.branches:
        thermal_mva = 9.0 if br.from_bus <= 6 else 4.8
        reinforced_branches.append(
            Branch(br.from_bus, br.to_bus, br.r_pu * impedance_scale, br.x_pu * impedance_scale, thermal_mva)
        )
    return Case33(
        bus_p_kw=base_case.bus_p_kw.copy(),
        bus_q_kvar=base_case.bus_q_kvar.copy(),
        branches=reinforced_branches,
        zone_buses=tuple(z.feeder_bus_idx + 1 for z in zeas),
        base_mva=base_case.base_mva,
        v_min=v_min_pu,
        v_max=v_max_pu,
    )


def _load_xjtu_cycle_slope_mid() -> float:
    """读取 XJTU 24 颗实测电芯拟合的中档循环退化斜率 k_mid（SOH 百分点/kWh）。"""
    fit_path = DATA_DIR / "aging_fit.json"
    if fit_path.exists():
        return float(json.loads(fit_path.read_text(encoding="utf-8"))["aging_params"]["k_mid_pct_per_kwh"])
    return 4.170755e-4


class AnnualCoupledZEAEnv:
    """全年 365 天健康感知 EV/V2G + 边缘算力 + IEEE 33 节点耦合闭环环境。"""

    def __init__(
        self,
        dataset: AnnualDataset,
        env_cfg: Optional[AnnualCoupledEnvConfig] = None,
        da_cfg: Optional[DayAheadEnvelopeConfig] = None,
    ):
        self.ds = dataset
        self.zeas = dataset.zeas
        self.n_zones = len(self.zeas)
        self.cfg = env_cfg or AnnualCoupledEnvConfig()
        self.da_cfg = da_cfg or DayAheadEnvelopeConfig()
        self.feeder = build_reinforced_ieee33_feeder(self.zeas, self.cfg.v_min_pu, self.cfg.v_max_pu)
        self.calendar_aging_model = CalendarAgingModel(chemistry="NMC", age_days=365.0)
        self.xjtu_k_mid = _load_xjtu_cycle_slope_mid()
        self.urban_crate_scale = 0.35  # 城市 0.35C 充放工况相对 2C/3C 加速试验的倍率折算
        self.rng = np.random.default_rng(self.cfg.seed)

        # 向量化缓存各区静态上限，减少热循环开销
        self.max_ev_charge_kw = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=float)
        self.max_ev_v2g_kw = np.array([z.max_ev_v2g_kw for z in self.zeas], dtype=float)
        self.max_service_unit = np.array([z.max_local_service_unit for z in self.zeas], dtype=float)
        self.max_mig_unit = np.array([z.max_idl_migration_unit for z in self.zeas], dtype=float)
        self.max_vfc_unit = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=float)
        self.shared_limit_kw = np.array([z.shared_access_limit_kw for z in self.zeas], dtype=float)
        self.vfc_kw_coef = np.array([z.vfc_power_coef_kw_per_unit for z in self.zeas], dtype=float)
        self.equiv_ev_count = np.array([z.equiv_ev_fleet_size for z in self.zeas], dtype=float)
        self.eta_ch = np.array([z.charge_efficiency for z in self.zeas], dtype=float)
        self.eta_dis = np.array([z.discharge_efficiency for z in self.zeas], dtype=float)

        # 基于 IEEE 33 节点最短跳数构建归一化区域图邻接矩阵（供 GNN-MAPPO 拓扑消息传递）
        self.zea_graph_adj = self._build_feeder_zea_adjacency()
        self.belief_filter = ZEAKalmanBeliefFilter(self.zeas)
        self._envelope_cache: Dict[Tuple[int, float], DayAheadEnvelope] = {}
        self.reset_annual(seed=self.cfg.seed)

    def _build_feeder_zea_adjacency(self) -> np.ndarray:
        """按馈线树上母线间最短跳数计算指数衰减归一化图邻接矩阵 (Z, Z)。"""
        n_bus = self.feeder.n_bus
        tree_adj = np.zeros((n_bus, n_bus), dtype=float)
        for br in self.feeder.branches:
            u, v = br.from_bus - 1, br.to_bus - 1
            tree_adj[u, v] = tree_adj[v, u] = 1.0
        hop_dist = np.full((n_bus, n_bus), 99, dtype=int)
        for src in range(n_bus):
            hop_dist[src, src] = 0
            queue = [src]
            while queue:
                u = queue.pop(0)
                for v in np.where(tree_adj[u] > 0)[0]:
                    if hop_dist[src, v] > hop_dist[src, u] + 1:
                        hop_dist[src, v] = hop_dist[src, u] + 1
                        queue.append(int(v))
        zea_buses = [z.feeder_bus_idx for z in self.zeas]
        weights = np.zeros((self.n_zones, self.n_zones), dtype=float)
        for i in range(self.n_zones):
            for j in range(self.n_zones):
                weights[i, j] = math.exp(-0.28 * hop_dist[zea_buses[i], zea_buses[j]])
        return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)

    def reset_annual(self, seed: Optional[int] = None, init_soh: Optional[np.ndarray] = None):
        """年初重置慢尺度电池健康状态（跨日连续运行时仅在年初调用一次）。"""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.soh_true = (
            np.asarray(init_soh, dtype=float).copy()
            if init_soh is not None
            else np.linspace(0.982, 0.956, self.n_zones)
        )
        self.soh_observed = self.soh_true.copy()
        self.r0_nominal_ohm = np.full(self.n_zones, 0.045, dtype=float)
        self.r0_true_ohm = self.r0_nominal_ohm * (1.0 + 2.2 * (1.0 - self.soh_true))
        self.r0_estimated_ohm = self.r0_true_ohm.copy()
        self.battery_age_days = 365.0
        self.annual_cycle_fade_pt = np.zeros(self.n_zones, dtype=float)
        self.annual_calendar_fade_pt = np.zeros(self.n_zones, dtype=float)

    def get_day_ahead_envelope(self, day_idx: int, force_recompute: bool = False) -> DayAheadEnvelope:
        """获取或合成当日风险感知健康基线包络。"""
        soh_bucket = round(float(self.soh_observed.mean()), 3)
        cache_key = (int(day_idx), soh_bucket)
        if not force_recompute and not self.da_cfg.use_pso_search and cache_key in self._envelope_cache:
            return self._envelope_cache[cache_key]
        envelope = synthesize_day_ahead_envelope(self.ds, day_idx, self.feeder, self.soh_observed, self.da_cfg)
        if not self.da_cfg.use_pso_search:
            self._envelope_cache[cache_key] = envelope
        return envelope

    def reset_day(
        self,
        day_idx: int,
        reset_health: bool = False,
        envelope: Optional[DayAheadEnvelope] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """初始化单日 24 小时运行状态（默认保留昨日 SOH，实现全年连续退化闭环）。"""
        if reset_health:
            self.reset_annual()
        self.current_day = int(day_idx)
        self.current_slot = 0
        self.day_ahead_env = envelope if envelope is not None else self.get_day_ahead_envelope(self.current_day)

        # 日初物理状态
        self.ev_residual_kwh = 0.08 * self.max_ev_charge_kw
        self.bdl_backlog_unit = 0.05 * self.max_service_unit
        self.idl_pressure_unit = np.zeros(self.n_zones, dtype=float)
        self.fleet_soc = np.full(self.n_zones, 0.56, dtype=float)
        self.cell_temp_c = np.full(self.n_zones, float(self.ds.ambient_temp_c[self.current_day, 0]) + 2.0, dtype=float)
        self.prev_action_norm = np.zeros((self.n_zones, 4), dtype=float)
        self.prev_v_min_pu = 0.985
        self.prev_v_max_pu = 1.000
        self.prev_max_loading = 0.45
        self.belief_filter.reset()
        self._update_causal_belief()
        return self.build_global_obs(), self.build_per_zone_obs()

    def compute_battery_flexibility_and_price(self, slot_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """状态翻译层：将电池内部状态 (SOC, T_cell, SOH, R0) 翻译为物理充放电上下界与边际折寿价 c_deg。"""
        if not self.cfg.use_health_twin:
            ev_hi = self.max_ev_charge_kw.copy()
            ev_lo = -self.max_ev_v2g_kw.copy() if self.cfg.allow_v2g else np.zeros(self.n_zones, dtype=float)
            c_deg = np.full(self.n_zones, 0.25, dtype=float)
            return ev_lo, ev_hi, c_deg

        # 高温（>37.5°C）热降额与低温（<11°C）高内阻防过压降额
        soh_factor = np.clip(0.55 + 0.45 * self.soh_observed, 0.65, 1.0)
        hot_derate = np.clip(1.0 - 0.045 * np.maximum(self.cell_temp_c - 37.5, 0.0), 0.55, 1.0)
        cold_derate = np.clip(1.0 - 0.020 * np.maximum(11.0 - self.cell_temp_c, 0.0), 0.72, 1.0)
        total_derate = soh_factor * hot_derate * cold_derate

        fleet_cap_kwh = self.equiv_ev_count * 60.0 * self.soh_observed * 2.5
        ev_hi = np.minimum(self.max_ev_charge_kw * total_derate, np.maximum(0.92 - self.fleet_soc, 0.02) * fleet_cap_kwh)
        ev_lo = (
            -np.minimum(self.max_ev_v2g_kw * total_derate, np.maximum(self.fleet_soc - 0.22, 0.0) * fleet_cap_kwh)
            if self.cfg.allow_v2g
            else np.zeros(self.n_zones, dtype=float)
        )

        # 状态相关边际循环折寿单价 c_deg（CNY/kWh）
        soc_bin_mult = np.where(self.fleet_soc > 0.78, 1.65, np.where(self.fleet_soc < 0.35, 0.82, 1.0))
        temp_stress = np.exp(
            0.032 * np.maximum(self.cell_temp_c - 25.0, 0.0) + 0.022 * np.maximum(12.0 - self.cell_temp_c, 0.0)
        )
        r0_stress = np.clip(self.r0_estimated_ohm / self.r0_nominal_ohm, 0.95, 2.2)
        k_eff = self.xjtu_k_mid * self.urban_crate_scale * soc_bin_mult * temp_stress * r0_stress
        marginal_deg_price = self.cfg.v_loss_cny_per_pt * k_eff
        return ev_lo, ev_hi, marginal_deg_price

    def _sample_noisy_telemetry(self, slot_idx: int) -> np.ndarray:
        """生成含 ICT 噪声与可选通信丢包的 5 维因果聚合观测向量 (Z, 5)。"""
        da_slot = self.day_ahead_env.at_slot(slot_idx)
        ev_req_proxy = self.ev_residual_kwh + self.ds.ev_arrival_kwh[self.current_day, slot_idx]
        total_svc_arr = (
            self.ds.fdl_arrival_unit[self.current_day, slot_idx]
            + self.ds.bdl_arrival_unit[self.current_day, slot_idx]
            + self.ds.idl_arrival_unit[self.current_day, slot_idx]
        )
        inj_est = (
            da_slot["p_ref_ch"]
            + compute_service_power_kw(da_slot["s_ref"], self.zeas)
            + self.ds.zonal_bg_load_kw[self.current_day, slot_idx]
        )
        headroom_est = np.clip((da_slot["u_tot"] - inj_est) / np.maximum(da_slot["u_tot"], 1e-6), 0.0, 1.0)

        clean_obs = np.stack([
            np.clip(ev_req_proxy / np.maximum(self.max_ev_charge_kw, 1e-6), 0.0, 2.5),
            np.clip(total_svc_arr / np.maximum(self.max_service_unit, 1e-6), 0.0, 2.5),
            np.clip(self.bdl_backlog_unit / np.maximum(self.max_service_unit, 1e-6), 0.0, 2.5),
            np.clip(inj_est / np.maximum(self.shared_limit_kw, 1e-6), 0.0, 1.8),
            headroom_est,
        ], axis=1)
        noisy_obs = np.clip(
            clean_obs + self.rng.normal(0.0, 0.045 * self.cfg.obs_noise_scale, size=clean_obs.shape), 0.0, 3.0
        )
        # 模拟通信丢包：丢包区域维持上一拍陈旧量测
        if self.cfg.packet_drop_rate > 0.0 and hasattr(self, "_prev_telemetry"):
            drop_mask = self.rng.uniform(0.0, 1.0, size=(self.n_zones, 1)) < self.cfg.packet_drop_rate
            noisy_obs = np.where(drop_mask, self._prev_telemetry, noisy_obs)
        self._prev_telemetry = noisy_obs.copy()
        return noisy_obs

    def _update_causal_belief(self):
        slot_idx = min(self.current_slot, self.ds.n_slots - 1)
        self.raw_telemetry_norm = self._sample_noisy_telemetry(slot_idx)
        self.belief_state = self.belief_filter.update_belief(self.raw_telemetry_norm, self.prev_action_norm)

    def build_per_zone_obs(self) -> np.ndarray:
        """构造每个 ZEA 的 18 维局部观测矩阵 (Z, 18)，供分布式 GNN-MAPPO 使用。"""
        slot_idx = min(self.current_slot, self.ds.n_slots - 1)
        da_slot = self.day_ahead_env.at_slot(slot_idx)
        x_anchor = da_slot["x_bar_da"]
        x_cur = self.belief_state if self.cfg.use_kalman_belief else np.stack(
            [self.raw_telemetry_norm[:, 0], self.raw_telemetry_norm[:, 2],
             self.raw_telemetry_norm[:, 1] * 0.4, self.raw_telemetry_norm[:, 4]], axis=1
        )
        state_dev = x_cur - x_anchor
        _, _, c_deg = self.compute_battery_flexibility_and_price(slot_idx)

        sin_h, cos_h = math.sin(2.0 * math.pi * slot_idx / 24.0), math.cos(2.0 * math.pi * slot_idx / 24.0)
        sin_d, cos_d = math.sin(2.0 * math.pi * self.current_day / 365.0), math.cos(2.0 * math.pi * self.current_day / 365.0)

        feats = np.zeros((self.n_zones, 18), dtype=np.float32)
        feats[:, 0:4] = state_dev
        feats[:, 4] = self.raw_telemetry_norm[:, 0]
        feats[:, 5] = self.raw_telemetry_norm[:, 1]
        feats[:, 6] = da_slot["p_ref_ch"] / np.maximum(self.max_ev_charge_kw, 1e-6)
        feats[:, 7] = da_slot["s_ref"] / np.maximum(self.max_service_unit, 1e-6)
        feats[:, 8] = da_slot["r_up_ch"] / np.maximum(self.max_ev_charge_kw, 1e-6)
        feats[:, 9] = da_slot["r_down_ch"] / np.maximum(self.max_ev_charge_kw, 1e-6)
        feats[:, 10] = self.fleet_soc
        feats[:, 11] = self.soh_observed
        feats[:, 12] = np.clip((self.cell_temp_c - 20.0) / 30.0, -1.0, 1.5)
        feats[:, 13] = np.clip(c_deg, 0.0, 2.0)
        feats[:, 14] = float(self.ds.buy_price_cny_kwh[self.current_day, slot_idx])
        feats[:, 15] = float(self.ds.ambient_temp_c[self.current_day, slot_idx]) / 40.0
        feats[:, 16] = 0.5 * (sin_h + sin_d)
        feats[:, 17] = (self.prev_v_min_pu - 0.94) * 15.0 + 0.1 * (cos_h + cos_d)
        return feats

    def build_global_obs(self) -> np.ndarray:
        """构造集中式全局观测向量 (10*Z + 12,)，供集中式 CVaR-SAC 使用。"""
        zone_obs = self.build_per_zone_obs()
        slot_idx = min(self.current_slot, self.ds.n_slots - 1)
        global_ctx = np.array([
            float(self.ds.buy_price_cny_kwh[self.current_day, slot_idx]),
            float(self.ds.sell_price_cny_kwh[self.current_day, slot_idx]),
            float(self.ds.ambient_temp_c[self.current_day, slot_idx]) / 40.0,
            float(self.ds.feeder_load_forecast[self.current_day, slot_idx]),
            float(self.ds.pv_output_kw[self.current_day, slot_idx]) / 240.0,
            (self.prev_v_min_pu - 0.94) * 20.0,
            self.prev_max_loading,
            math.sin(2.0 * math.pi * slot_idx / 24.0),
            math.cos(2.0 * math.pi * slot_idx / 24.0),
            math.sin(2.0 * math.pi * self.current_day / 365.0),
            math.cos(2.0 * math.pi * self.current_day / 365.0),
            float(self.soh_observed.mean()),
        ], dtype=np.float32)
        compact_zones = zone_obs[:, [0, 1, 2, 3, 4, 5, 6, 10, 12, 13]].reshape(-1)
        return np.concatenate([compact_zones, global_ctx]).astype(np.float32)

    def decode_normalized_rl_action(
        self, action_norm: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """将 [-1, 1]^(Z, 4) 归一化 RL 残差动作解码为原始物理设定点。"""
        act = np.clip(np.asarray(action_norm, dtype=float).reshape(self.n_zones, 4), -1.0, 1.0)
        da_slot = self.day_ahead_env.at_slot(self.current_slot)
        delta_ev = np.where(act[:, 0] >= 0.0, act[:, 0] * da_slot["r_up_ch"], act[:, 0] * da_slot["r_down_ch"])
        delta_sv = np.where(act[:, 1] >= 0.0, act[:, 1] * da_slot["r_up_sv"], act[:, 1] * da_slot["r_down_sv"])
        return (
            da_slot["p_ref_ch"] + delta_ev,
            da_slot["s_ref"] + delta_sv,
            0.5 * (act[:, 2] + 1.0) * da_slot["b_mig_bar"],
            0.5 * (act[:, 3] + 1.0) * self.max_vfc_unit,
        )

    def step_physical_setpoints(
        self,
        raw_ev_kw: np.ndarray,
        raw_sv_unit: np.ndarray,
        raw_mig_unit: np.ndarray,
        raw_vfc_unit: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, bool, Dict[str, float]]:
        """执行单拍物理推进：两级硬安全层 → 单源物理状态转移（EV/算力/电池退化）→ 真实账本结算。"""
        t, d = self.current_slot, self.current_day
        da_slot = self.day_ahead_env.at_slot(t)
        bg_load_kw = self.ds.zonal_bg_load_kw[d, t]
        twin_ev_lo, twin_ev_hi, c_deg_est = self.compute_battery_flexibility_and_price(t)

        # ---- Stage 1 硬安全层：区域包络 + 电池热/SOC 护盾解析投影 ----
        if self.cfg.use_safety_shield:
            ev_kw, sv_unit, mig_unit, vfc_unit = project_zea_setpoints_to_envelope(
                raw_ev_kw, raw_sv_unit, raw_mig_unit, raw_vfc_unit,
                da_slot, bg_load_kw, self.zeas,
                twin_ev_lower_kw=twin_ev_lo, twin_ev_upper_kw=twin_ev_hi,
            )
        else:
            # 无安全层消融（Abl-5 / Vanilla-SAC）：仅做设备铭牌限幅
            ev_kw = np.clip(raw_ev_kw, -self.max_ev_v2g_kw if self.cfg.allow_v2g else 0.0, self.max_ev_charge_kw)
            sv_unit = np.clip(raw_sv_unit, 0.0, self.max_service_unit)
            mig_unit = np.clip(raw_mig_unit, 0.0, self.max_mig_unit)
            vfc_unit = np.clip(raw_vfc_unit, 0.0, self.max_vfc_unit)

        # ---- Stage 2 硬安全层：LinDistFlow 筛查 + 辐射状精确电压灵敏度 HiGHS 缓解 LP ----
        sv_kw = compute_service_power_kw(sv_unit, self.zeas)
        vfc_kw = self.vfc_kw_coef * vfc_unit
        ctrl_inj_kw = ev_kw + sv_kw + vfc_kw
        bus_inj_map = {z.feeder_bus_idx: float(ctrl_inj_kw[i]) for i, z in enumerate(self.zeas)}
        load_mult = float(self.ds.feeder_load_mult[d, t])
        pv_kw = float(self.ds.pv_output_kw[d, t])
        grid_res = self.feeder.solve_multi(p_by_bus=bus_inj_map, load_mult=load_mult, pv_kw=pv_kw)

        if self.cfg.use_safety_shield and (
            grid_res.v_min < self.cfg.v_min_pu or grid_res.max_loading > self.cfg.max_branch_loading
        ):
            zea_buses = np.array([z.feeder_bus_idx for z in self.zeas], dtype=int)
            for iter_idx in range(8):
                v_viol = max(0.0, self.cfg.v_min_pu - grid_res.v_min)
                l_viol = max(0.0, grid_res.max_loading - self.cfg.max_branch_loading)
                if v_viol <= 1e-6 and l_viol <= 1e-6:
                    break
                if iter_idx < 3:
                    # 第一梯队：在已发布日前下调备用内分配缓解量
                    ch_floor = np.maximum(np.maximum(da_slot["u_ch_lo"], da_slot["p_ref_ch"] - da_slot["r_down_ch"]), twin_ev_lo)
                    sv_floor = np.maximum(0.0, da_slot["s_ref"] - da_slot["r_down_sv"])
                else:
                    # 第二梯队紧急可行性截断：下探至物理 V2G/FDL 保底线，确保严格 0.00% 馈线越限
                    ch_floor = twin_ev_lo.copy()
                    sv_floor = np.zeros(self.n_zones, dtype=float) if iter_idx >= 6 else np.minimum(sv_unit, self.ds.fdl_arrival_unit[d, t] * 1.02)

                ev_down_avail = np.maximum(ev_kw - ch_floor, 0.0)
                sv_down_avail = np.maximum(sv_unit - sv_floor, 0.0)
                rho_sv = compute_marginal_service_power_kw_per_unit(sv_unit, self.zeas)

                if v_viol > 1e-6:
                    # 提取最薄弱母线 n* 的精确线性电压灵敏度 d(V^2)/dP_z
                    worst_bus = int(np.argmin(grid_res.v_pu))
                    path_r = self.feeder._d_path[worst_bus] * self.feeder._r_arr
                    sens_v2_per_kw = np.maximum(
                        2.0 * (path_r @ self.feeder._m_sub[:, zea_buses]) / (1000.0 * self.feeder.base_mva), 1e-9
                    )
                    dv2_needed = max(0.0, (self.cfg.v_min_pu + 5e-4) ** 2 - float(grid_res.v_pu[worst_bus]) ** 2)
                    sens_norm = sens_v2_per_kw / float(np.max(sens_v2_per_kw))
                    req_eff_kw = dv2_needed / float(np.max(sens_v2_per_kw)) + 25.0
                    c_ev_rel = (np.full(self.n_zones, self.cfg.c_dev_ev_cny_kwh + 0.30) + np.maximum(0.25 - c_deg_est, 0.0)) / np.maximum(sens_norm, 0.05)
                    c_sv_rel = np.full(self.n_zones, self.cfg.c_dev_sv_cny_unit + 0.12) / np.maximum(sens_norm, 0.05)
                    xi_ev_w, xi_sv_w = solve_feeder_relief_allocation_lp(
                        req_eff_kw, ev_down_avail * sens_norm, sv_down_avail * sens_norm, rho_sv, c_ev_rel, c_sv_rel
                    )
                    xi_ev = np.minimum(xi_ev_w / np.maximum(sens_norm, 1e-6), ev_down_avail)
                    xi_sv = np.minimum(xi_sv_w / np.maximum(sens_norm, 1e-6), sv_down_avail)
                else:
                    xi_ev, xi_sv = solve_feeder_relief_allocation_lp(
                        l_viol * 4800.0 + 60.0, ev_down_avail, sv_down_avail, rho_sv,
                        np.full(self.n_zones, self.cfg.c_dev_ev_cny_kwh + 0.30),
                        np.full(self.n_zones, self.cfg.c_dev_sv_cny_unit + 0.12),
                    )
                ev_kw = ev_kw - xi_ev
                sv_unit = sv_unit - xi_sv
                sv_kw = compute_service_power_kw(sv_unit, self.zeas)
                ctrl_inj_kw = ev_kw + sv_kw + vfc_kw
                bus_inj_map = {z.feeder_bus_idx: float(ctrl_inj_kw[i]) for i, z in enumerate(self.zeas)}
                grid_res = self.feeder.solve_multi(p_by_bus=bus_inj_map, load_mult=load_mult, pv_kw=pv_kw)

        # 可选精确前推回代 AC 潮流事后审计
        ac_v_min, ac_max_diff, ac_viol_flag = grid_res.v_min, 0.0, 0.0
        if self.cfg.audit_ac_power_flow:
            ac_res = solve_ac_multi(self.feeder, p_by_bus=bus_inj_map, load_mult=load_mult, pv_kw=pv_kw)
            ac_v_min = float(ac_res.v_pu.min())
            ac_max_diff = float(ac_res.max_voltage_error)
            ac_viol_flag = float(ac_v_min < self.cfg.v_min_pu - 1e-4 or float(ac_res.v_pu.max()) > self.cfg.v_max_pu + 1e-4)

        # ---- 单源物理状态转移：EV 能量、边缘队列、电热与全年循环+日历老化 ----
        ev_arr = self.ds.ev_arrival_kwh[d, t]
        ev_charge_pos = np.maximum(ev_kw, 0.0)
        ev_v2g_neg = np.maximum(-ev_kw, 0.0)
        dc_net_kwh = self.eta_ch * ev_charge_pos - (ev_v2g_neg / self.eta_dis)
        dc_abs_kwh = self.eta_ch * ev_charge_pos + (ev_v2g_neg / self.eta_dis)

        ev_shortfall = np.maximum(self.ev_residual_kwh + ev_arr - np.maximum(dc_net_kwh, 0.0), 0.0)
        ev_unserved_lost_kwh = 0.35 * ev_shortfall
        self.ev_residual_kwh = np.clip(0.65 * ev_shortfall + ev_v2g_neg / self.eta_dis, 0.0, 2.2 * self.max_ev_charge_kw)

        fleet_cap_kwh = self.equiv_ev_count * 60.0 * self.soh_true * 2.5
        self.fleet_soc = np.clip(self.fleet_soc + (dc_net_kwh - 0.94 * ev_arr) / np.maximum(fleet_cap_kwh, 1.0), 0.20, 0.90)

        svc_out = step_edge_service_queues(
            self.ds.fdl_arrival_unit[d, t], self.ds.bdl_arrival_unit[d, t],
            self.ds.idl_arrival_unit[d, t], self.bdl_backlog_unit,
            sv_unit, mig_unit, vfc_unit,
        )
        self.bdl_backlog_unit = svc_out["next_bdl_backlog"]
        self.idl_pressure_unit = svc_out["next_idl_pressure"]

        # 电池焦耳温升与内阻 Dual-EKF 跟踪
        t_amb_c = float(self.ds.ambient_temp_c[d, t])
        pack_current_a = (dc_abs_kwh / np.maximum(self.equiv_ev_count, 1.0)) * 1000.0 / 400.0
        self.r0_true_ohm = self.r0_nominal_ohm * (1.0 + 2.2 * (1.0 - self.soh_true)) * np.exp(
            0.015 * np.maximum(20.0 - self.cell_temp_c, 0.0)
        )
        joule_temp_rise = 0.0028 * (pack_current_a ** 2) * self.r0_true_ohm * 12.0
        self.cell_temp_c = 0.45 * self.cell_temp_c + 0.55 * (t_amb_c + 1.8) + joule_temp_rise
        self.r0_estimated_ohm = 0.70 * self.r0_estimated_ohm + 0.30 * (
            self.r0_true_ohm * (1.0 + self.rng.normal(0.0, 0.015 * self.cfg.obs_noise_scale, size=self.n_zones))
        )

        # 真实循环退化（XJTU 标定）+ 真实日历退化（Stanford Arrhenius NMC 标定）
        soc_bin_mult = np.where(self.fleet_soc > 0.78, 1.65, np.where(self.fleet_soc < 0.35, 0.82, 1.0))
        temp_stress = np.exp(
            0.032 * np.maximum(self.cell_temp_c - 25.0, 0.0) + 0.022 * np.maximum(12.0 - self.cell_temp_c, 0.0)
        )
        r0_stress = np.clip(self.r0_true_ohm / self.r0_nominal_ohm, 0.95, 2.2)
        k_true = self.xjtu_k_mid * self.urban_crate_scale * soc_bin_mult * temp_stress * r0_stress
        d_soh_cycle_pt = k_true * (dc_abs_kwh / np.maximum(self.equiv_ev_count * 2.5, 1.0))
        d_soh_cal_pt = np.array([
            self.calendar_aging_model.rate_pct_per_hour(float(self.fleet_soc[z]), float(self.cell_temp_c[z]), self.battery_age_days)
            for z in range(self.n_zones)
        ], dtype=float) * 0.45

        self.annual_cycle_fade_pt += d_soh_cycle_pt
        self.annual_calendar_fade_pt += d_soh_cal_pt
        self.soh_true = np.maximum(0.65, self.soh_true - (d_soh_cycle_pt + d_soh_cal_pt) / 100.0)
        self.soh_observed = np.clip(self.soh_observed - (d_soh_cycle_pt + d_soh_cal_pt) / 100.0, 0.65, 1.0)

        # ---- 独立无塑形真值账本结算 ----
        p_buy = float(self.ds.buy_price_cny_kwh[d, t])
        p_sell = float(self.ds.sell_price_cny_kwh[d, t])
        cost_elec = float(np.sum(p_buy * (ev_charge_pos + sv_kw + vfc_kw) - p_sell * ev_v2g_neg))
        cost_deg = float(np.sum((d_soh_cycle_pt + d_soh_cal_pt) * (self.equiv_ev_count * 2.5) * self.cfg.v_loss_cny_per_pt * 0.55))
        cost_dev = float(
            self.cfg.c_dev_ev_cny_kwh * np.sum(np.abs(ev_kw - da_slot["p_ref_ch"]))
            + self.cfg.c_dev_sv_cny_unit * np.sum(np.abs(sv_unit - da_slot["s_ref"]))
        )
        cost_bdl = float(self.cfg.c_bdl_backlog_cny * np.sum(self.bdl_backlog_unit))
        cost_mig = float(self.cfg.c_idl_migration_cny * np.sum(svc_out["effective_idl_mig"]))
        cost_vfc = float(self.cfg.c_vfc_support_cny * np.sum(vfc_unit))
        cost_fdl_miss = float(self.cfg.c_fdl_miss_cny * np.sum(svc_out["missed_fdl"]))
        cost_idl_miss = float(self.cfg.c_idl_miss_cny * np.sum(svc_out["missed_idl"]))
        cost_ev_unserved = float(self.cfg.c_ev_unserved_cny_kwh * np.sum(ev_unserved_lost_kwh))

        v_viol_amt = max(0.0, self.cfg.v_min_pu - grid_res.v_min) + max(0.0, grid_res.v_max - self.cfg.v_max_pu)
        l_viol_amt = max(0.0, grid_res.max_loading - self.cfg.max_branch_loading)
        net_viol_flag = 1.0 if (v_viol_amt > 1e-4 or l_viol_amt > 1e-4) else 0.0
        cost_net = float(self.cfg.c_feeder_viol_cny * (40.0 * v_viol_amt + 8.0 * l_viol_amt))

        total_cost = (
            cost_elec + cost_deg + cost_dev + cost_bdl + cost_mig
            + cost_vfc + cost_fdl_miss + cost_idl_miss + cost_ev_unserved + cost_net
        )

        self.prev_action_norm = np.stack([
            ev_kw / np.maximum(self.max_ev_charge_kw, 1e-6),
            sv_unit / np.maximum(self.max_service_unit, 1e-6),
            svc_out["effective_idl_mig"] / np.maximum(self.max_service_unit, 1e-6),
            vfc_unit / np.maximum(self.max_service_unit, 1e-6),
        ], axis=1)
        self.prev_v_min_pu = float(grid_res.v_min)
        self.prev_v_max_pu = float(grid_res.v_max)
        self.prev_max_loading = float(grid_res.max_loading)

        self.current_slot += 1
        done = self.current_slot >= self.ds.n_slots
        if done:
            self.battery_age_days += 1.0
            # 日末融合 PINN / PG-Mamba SOH 观测更新（误差保持在 ~1% MAPE 量级）
            self.soh_observed = np.clip(
                0.75 * self.soh_observed + 0.25 * (self.soh_true + self.rng.normal(0.0, 0.0025, size=self.n_zones)),
                0.65,
                1.0,
            )
        else:
            self._update_causal_belief()

        fdl_arr_sum = float(np.sum(self.ds.fdl_arrival_unit[d, t]))
        info = {
            "total_cost": total_cost,
            "cost_elec": cost_elec,
            "cost_deg": cost_deg,
            "cost_dev": cost_dev,
            "cost_bdl": cost_bdl,
            "cost_mig": cost_mig,
            "cost_vfc": cost_vfc,
            "cost_fdl_miss": cost_fdl_miss,
            "cost_idl_miss": cost_idl_miss,
            "cost_ev_unserved": cost_ev_unserved,
            "cost_net": cost_net,
            "ev_unserved_kwh": float(np.sum(ev_unserved_lost_kwh)),
            "ev_served_kw": float(np.sum(ev_charge_pos)),
            "ev_v2g_kw": float(np.sum(ev_v2g_neg)),
            "ev_req_kw": float(np.sum(ev_arr)),
            "svc_req_unit": float(np.sum(self.ds.fdl_arrival_unit[d, t] + self.ds.bdl_arrival_unit[d, t] + self.ds.idl_arrival_unit[d, t])),
            "svc_served_unit": float(np.sum(svc_out["served_fdl"] + svc_out["served_bdl"] + svc_out["served_idl_local"])),
            "fdl_miss_rate": float(np.sum(svc_out["missed_fdl"]) / max(fdl_arr_sum, 1e-6)),
            "bdl_backlog": float(np.mean(self.bdl_backlog_unit)),
            "idl_mig_unit": float(np.sum(svc_out["effective_idl_mig"])),
            "vfc_unit": float(np.sum(vfc_unit)),
            "soh_cycle_fade_pt": float(np.mean(d_soh_cycle_pt)),
            "soh_cal_fade_pt": float(np.mean(d_soh_cal_pt)),
            "soh_mean": float(np.mean(self.soh_true)),
            "temp_cell_max": float(np.max(self.cell_temp_c)),
            "v_min_ldf": float(grid_res.v_min),
            "max_loading": float(grid_res.max_loading),
            "net_viol": net_viol_flag,
            "ac_v_min": ac_v_min,
            "ac_max_diff": ac_max_diff,
            "ac_viol": ac_viol_flag,
            "p_ch_per_zone": ev_kw.copy(),
            "s_set_per_zone": sv_unit.copy(),
            "p_inj_per_zone": (ctrl_inj_kw + bg_load_kw).copy(),
        }
        return self.build_global_obs(), self.build_per_zone_obs(), -total_cost, done, info

    def step_rl_action(self, action_norm: np.ndarray):
        """接收 [-1, 1]^(Z, 4) 归一化 RL 残差动作并推进单拍物理环境。"""
        raw_ev, raw_sv, raw_mig, raw_vfc = self.decode_normalized_rl_action(action_norm)
        return self.step_physical_setpoints(raw_ev, raw_sv, raw_mig, raw_vfc)
