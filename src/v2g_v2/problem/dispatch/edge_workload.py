"""区域能源聚合商（ZEA）边缘计算三类队列与凸能耗转换定义。

build_scaled_zea_configs() 在按规模 Z 扩展时按 cap_scale 同步缩放 server_idle_kw 与各物理上限。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class ZEAConfig:
    """单个区域能源聚合商（ZEA）的静态设施与电–算耦合参数。"""

    zea_id: int                      # 区域编号（1..Z）
    feeder_bus_idx: int              # 接入 IEEE 33 节点的 0-based 母线编号
    max_ev_charge_kw: float          # 区域 EV 聚合最大充电功率（kW）
    max_ev_v2g_kw: float             # 区域 EV 聚合最大 V2G 放电功率（kW，非负）
    max_local_service_unit: float    # 本地边缘服务器最大算力速率（unit/h）
    max_idl_migration_unit: float    # 跨区 IDL 最大迁移预算（unit/h）
    max_vfc_support_unit: float      # 临时辅助雾计算最大上限（unit/h）
    shared_access_limit_kw: float    # 区域共享配变/馈线接入功率上限 U_tot（kW）
    equiv_ev_fleet_size: int         # 等效服务的 EV 数量（辆）
    pack_nominal_kwh: float = 60.0   # 单车电池包额定容量（kWh）[文献典型值]
    charge_efficiency: float = 0.94  # 充电桩 AC→DC 变换效率 [文献典型值]
    discharge_efficiency: float = 0.94  # V2G DC→AC 变换效率 [文献典型值]
    server_idle_kw: float = 4.0      # 服务器静态待机功耗（kW）[文献典型值]
    service_power_lin_coef: float = 0.028  # 算力线性功耗系数（kW/unit）[文献典型值]
    service_power_quad_coef: float = 0.012 # 算力二次功耗系数 [文献典型值]
    vfc_power_coef_kw_per_unit: float = 0.018  # VFC 辅助算力单位功耗（kW/unit）[文献典型值]


def build_default_10zea_configs(v2g_power_ratio: float = 0.35) -> List[ZEAConfig]:
    """构建默认 10 区域异质 ZEA 配置，接入 IEEE 33 节点母线 [1,2,5,8,14,16,22,24,30,32]。"""
    zone_specs = [
        (1,  1,  210.0,   1500.0,   300.0,  150.0),
        (2,  2,  315.0,   2200.0,   440.0,  220.0),
        (3,  5,  420.0,   3000.0,   600.0,  300.0),
        (4,  8,  525.0,   3800.0,   760.0,  380.0),
        (5,  14, 630.0,   4450.0,   890.0,  445.0),
        (6,  16, 2030.0,  14500.0,  2900.0, 1450.0),
        (7,  22, 700.0,   5000.0,   1000.0, 500.0),
        (8,  24, 910.0,   6500.0,   1300.0, 650.0),
        (9,  30, 1260.0,  9000.0,   1800.0, 900.0),
        (10, 32, 1610.0,  11500.0,  2300.0, 1150.0),
    ]
    zea_list: List[ZEAConfig] = []
    for zid, bus_idx, max_ch_kw, max_svc, max_mig, max_vfc in zone_specs:
        peak_server_kw = 4.0 + (0.028 + 0.012) * max_svc
        shared_limit_kw = 0.82 * max_ch_kw + 0.85 * peak_server_kw + 90.0
        equiv_ev_count = max(20, int(round(max_ch_kw / 7.0)))
        zea_list.append(
            ZEAConfig(
                zea_id=zid,
                feeder_bus_idx=bus_idx,
                max_ev_charge_kw=max_ch_kw,
                max_ev_v2g_kw=round(max_ch_kw * v2g_power_ratio, 2),
                max_local_service_unit=max_svc,
                max_idl_migration_unit=max_mig,
                max_vfc_support_unit=max_vfc,
                shared_access_limit_kw=round(shared_limit_kw, 2),
                equiv_ev_fleet_size=equiv_ev_count,
                server_idle_kw=round(max(2.0, 0.002 * max_svc), 2),
            )
        )
    return zea_list


def build_scaled_zea_configs(n_zones: int, v2g_power_ratio: float = 0.35) -> List[ZEAConfig]:
    """按指定区域规模 Z ∈ {4, 6, 8, 10, 15, 20} 生成可扩展 ZEA 配置列表。"""
    base_10 = build_default_10zea_configs(v2g_power_ratio=v2g_power_ratio)
    if n_zones == 10:
        return base_10
    if n_zones < 10:
        preset_indices = {
            4: [0, 2, 5, 8],
            6: [0, 2, 4, 5, 7, 9],
            8: [0, 1, 2, 4, 5, 6, 8, 9],
        }
        chosen = preset_indices.get(n_zones, np.linspace(0, 9, n_zones, dtype=int).tolist())
        return [replace(base_10[oi], zea_id=new_id) for new_id, oi in enumerate(chosen, start=1)]

    used_buses = {z.feeder_bus_idx for z in base_10}
    spare_buses = [b for b in range(1, 33) if b not in used_buses]
    cap_scale = 10.0 / float(n_zones)
    scaled_list = [
        replace(
            z,
            max_ev_charge_kw=round(z.max_ev_charge_kw * cap_scale, 2),
            max_ev_v2g_kw=round(z.max_ev_v2g_kw * cap_scale, 2),
            max_local_service_unit=round(z.max_local_service_unit * cap_scale, 2),
            max_idl_migration_unit=round(z.max_idl_migration_unit * cap_scale, 2),
            max_vfc_support_unit=round(z.max_vfc_support_unit * cap_scale, 2),
            shared_access_limit_kw=round(z.shared_access_limit_kw * cap_scale, 2),
            equiv_ev_fleet_size=max(15, int(round(z.equiv_ev_fleet_size * cap_scale))),
            server_idle_kw=round(z.server_idle_kw * cap_scale, 2),  # 同步缩放，保证总待机功耗不变
        )
        for z in base_10
    ]
    for extra_idx in range(n_zones - 10):
        template = base_10[extra_idx % 10]
        target_bus = spare_buses[extra_idx % len(spare_buses)]
        scaled_list.append(
            replace(
                template,
                zea_id=11 + extra_idx,
                feeder_bus_idx=target_bus,
                max_ev_charge_kw=round(template.max_ev_charge_kw * cap_scale, 2),
                max_ev_v2g_kw=round(template.max_ev_v2g_kw * cap_scale, 2),
                max_local_service_unit=round(template.max_local_service_unit * cap_scale, 2),
                max_idl_migration_unit=round(template.max_idl_migration_unit * cap_scale, 2),
                max_vfc_support_unit=round(template.max_vfc_support_unit * cap_scale, 2),
                shared_access_limit_kw=round(template.shared_access_limit_kw * cap_scale, 2),
                equiv_ev_fleet_size=max(15, int(round(template.equiv_ev_fleet_size * cap_scale))),
                server_idle_kw=round(template.server_idle_kw * cap_scale, 2),
            )
        )
    return scaled_list


def compute_service_power_kw(service_rate_unit: np.ndarray | float, zeas: List[ZEAConfig]) -> np.ndarray:
    """计算各区本地边缘服务器电功率 g_z(S)（kW，关于利用率呈凸二次增长）。"""
    s_rate = np.maximum(np.asarray(service_rate_unit, dtype=np.float64), 0.0)
    s_cap = np.array([z.max_local_service_unit for z in zeas], dtype=np.float64)
    p_idle = np.array([z.server_idle_kw for z in zeas], dtype=np.float64)
    c_lin = np.array([z.service_power_lin_coef for z in zeas], dtype=np.float64)
    c_quad = np.array([z.service_power_quad_coef for z in zeas], dtype=np.float64)
    utilization = np.clip(s_rate / np.maximum(s_cap, 1e-6), 0.0, 1.5)
    return p_idle + c_lin * s_rate + c_quad * (utilization ** 2) * s_cap


def compute_marginal_service_power_kw_per_unit(
    service_rate_unit: np.ndarray | float, zeas: List[ZEAConfig]
) -> np.ndarray:
    """计算边际算力-功率转换系数 rho_sv = dg_z/dS（kW/unit）。"""
    s_rate = np.maximum(np.asarray(service_rate_unit, dtype=np.float64), 0.0)
    s_cap = np.array([z.max_local_service_unit for z in zeas], dtype=np.float64)
    c_lin = np.array([z.service_power_lin_coef for z in zeas], dtype=np.float64)
    c_quad = np.array([z.service_power_quad_coef for z in zeas], dtype=np.float64)
    utilization = np.clip(s_rate / np.maximum(s_cap, 1e-6), 0.0, 1.5)
    return c_lin + 2.0 * c_quad * utilization


def step_edge_service_queues(
    fdl_arrival_unit: np.ndarray,
    bdl_arrival_unit: np.ndarray,
    idl_arrival_unit: np.ndarray,
    bdl_backlog_unit: np.ndarray,
    local_service_setpoint: np.ndarray,
    idl_migration_setpoint: np.ndarray,
    vfc_support_setpoint: np.ndarray,
) -> Dict[str, np.ndarray]:
    """执行单时段 ZEA 边缘算力三类队列分配与状态转移（严格优先级：FDL -> IDL -> BDL）。"""
    total_local_cap = np.maximum(local_service_setpoint, 0.0) + np.maximum(vfc_support_setpoint, 0.0)
    arr_fdl = np.maximum(fdl_arrival_unit, 0.0)
    arr_bdl = np.maximum(bdl_arrival_unit, 0.0)
    arr_idl = np.maximum(idl_arrival_unit, 0.0)
    cur_bdl_queue = np.maximum(bdl_backlog_unit, 0.0)

    served_fdl = np.minimum(total_local_cap, arr_fdl)
    missed_fdl = np.maximum(arr_fdl - served_fdl, 0.0)
    rem_cap = np.maximum(total_local_cap - served_fdl, 0.0)

    effective_idl_mig = np.minimum(np.maximum(idl_migration_setpoint, 0.0), arr_idl)
    idl_local_demand = np.maximum(arr_idl - effective_idl_mig, 0.0)
    served_idl_local = np.minimum(rem_cap, idl_local_demand)
    missed_idl = np.maximum(idl_local_demand - served_idl_local, 0.0)
    rem_cap = np.maximum(rem_cap - served_idl_local, 0.0)

    total_bdl_pool = cur_bdl_queue + arr_bdl
    served_bdl = np.minimum(rem_cap, total_bdl_pool)
    next_bdl_backlog = np.maximum(total_bdl_pool - served_bdl, 0.0)

    return {
        "served_fdl": served_fdl,
        "served_bdl": served_bdl,
        "served_idl_local": served_idl_local,
        "effective_idl_mig": effective_idl_mig,
        "missed_fdl": missed_fdl,
        "missed_idl": missed_idl,
        "next_bdl_backlog": next_bdl_backlog,
        "next_idl_pressure": idl_local_demand,
    }
