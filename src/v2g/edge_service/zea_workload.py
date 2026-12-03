"""区域能源聚合商（ZEA）边缘计算三类队列动态与凸能耗转换模型。

本模块定义各 ZEA 的基础设施容量配置，以及三类异质边缘计算任务的严格优先级调度：
  1. FDL（Fixed Data Load，固定即时任务）：不可延后，必须本地立即执行，缺额记为丢弃；
  2. IDL（Interactive Data Load，交互式任务）：可本地执行，或在迁移预算内跨区迁出；
  3. BDL（Batch Data Load，批处理任务）：可延后累积至积压队列 Q_bdl，择机消化；
  4. VFC（Vehicular Fog Computing，临时辅助算力）：受上限约束的应急弹性算力。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class ZEAConfig:
    """单个区域能源聚合商（ZEA）的静态设施与电–算耦合参数。"""

    zea_id: int                      # 区域编号（1..Z）
    feeder_bus_idx: int              # 接入 IEEE 33 节点的 0-based 母线编号（0 为平衡节点）
    max_ev_charge_kw: float          # 区域 EV 聚合最大充电功率（kW）
    max_ev_v2g_kw: float             # 区域 EV 聚合最大 V2G 放电功率（kW，非负值）
    max_local_service_unit: float    # 本地边缘服务器最大算力处理速率（unit/h）
    max_idl_migration_unit: float    # 跨区 IDL 任务最大迁移预算（unit/h）
    max_vfc_support_unit: float      # 临时辅助雾计算最大算力上限（unit/h）
    shared_access_limit_kw: float    # 区域共享配变/馈线接入功率上限 U_tot（kW）
    equiv_ev_fleet_size: int         # 等效服务的电动汽车数量（辆）
    pack_nominal_kwh: float = 60.0   # 单车电池包额定容量（kWh）
    charge_efficiency: float = 0.94  # 充电桩交流→直流变换效率
    discharge_efficiency: float = 0.94  # V2G 直流→交流变换效率
    # 凸二次算力-功率转换：g_z(S) = p_idle + c1 * S + c2 * (S / S_max)^2 * S_max
    server_idle_kw: float = 4.0
    service_power_lin_coef: float = 0.028
    service_power_quad_coef: float = 0.012
    vfc_power_coef_kw_per_unit: float = 0.018


def build_default_10zea_configs(v2g_power_ratio: float = 0.35) -> List[ZEAConfig]:
    """构建默认 10 区域异质 ZEA 配置，接入 IEEE 33 节点母线 [1,2,5,8,14,16,22,24,30,32]。

    其中 ZEA 6（16 号母线）与 ZEA 10（32 号母线）为高密度城市核心负荷区。
    """
    zone_specs = [
        # (区域编号, 0-based 母线, 充电上限 kW, 算力上限 unit/h, 迁移上限, VFC 上限)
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
        # 共享配变接入上限按 82% 充电 + 85% 算力峰值 + 90 kW 裕度设定，高峰期形成真实容量博弈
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
        # 小规模切分保留核心大负荷区 ZEA 6（索引 5），确保空间异质性一致
        preset_indices = {
            4: [0, 2, 5, 8],
            6: [0, 2, 4, 5, 7, 9],
            8: [0, 1, 2, 4, 5, 6, 8, 9],
        }
        chosen = preset_indices.get(n_zones, np.linspace(0, 9, n_zones, dtype=int).tolist())
        return [ZEAConfig(**{**base_10[oi].__dict__, "zea_id": new_id}) for new_id, oi in enumerate(chosen, start=1)]

    # Z > 10 时按 10/Z 等比例缩放单区装机，防止馈线总容量失真，并将新增区分配到其余非平衡节点
    used_buses = {z.feeder_bus_idx for z in base_10}
    spare_buses = [b for b in range(1, 33) if b not in used_buses]
    cap_scale = 10.0 / float(n_zones)
    scaled_list = [
        ZEAConfig(
            **{
                **z.__dict__,
                "max_ev_charge_kw": round(z.max_ev_charge_kw * cap_scale, 2),
                "max_ev_v2g_kw": round(z.max_ev_v2g_kw * cap_scale, 2),
                "max_local_service_unit": round(z.max_local_service_unit * cap_scale, 2),
                "max_idl_migration_unit": round(z.max_idl_migration_unit * cap_scale, 2),
                "max_vfc_support_unit": round(z.max_vfc_support_unit * cap_scale, 2),
                "shared_access_limit_kw": round(z.shared_access_limit_kw * cap_scale, 2),
                "equiv_ev_fleet_size": max(15, int(round(z.equiv_ev_fleet_size * cap_scale))),
            }
        )
        for z in base_10
    ]
    for extra_idx in range(n_zones - 10):
        template = base_10[extra_idx % 10]
        target_bus = spare_buses[extra_idx % len(spare_buses)]
        scaled_list.append(
            ZEAConfig(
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
    """计算各区本地边缘服务器电功率 g_z(S)（单位：kW，关于利用率呈凸二次增长）。"""
    s_rate = np.maximum(np.asarray(service_rate_unit, dtype=float), 0.0)
    s_cap = np.array([z.max_local_service_unit for z in zeas], dtype=float)
    p_idle = np.array([z.server_idle_kw for z in zeas], dtype=float)
    c_lin = np.array([z.service_power_lin_coef for z in zeas], dtype=float)
    c_quad = np.array([z.service_power_quad_coef for z in zeas], dtype=float)
    utilization = np.clip(s_rate / np.maximum(s_cap, 1e-6), 0.0, 1.5)
    return p_idle + c_lin * s_rate + c_quad * (utilization ** 2) * s_cap


def compute_marginal_service_power_kw_per_unit(
    service_rate_unit: np.ndarray | float, zeas: List[ZEAConfig]
) -> np.ndarray:
    """计算边际算力-功率转换系数 rho_sv = dg_z/dS（单位：kW/unit）。"""
    s_rate = np.maximum(np.asarray(service_rate_unit, dtype=float), 0.0)
    s_cap = np.array([z.max_local_service_unit for z in zeas], dtype=float)
    c_lin = np.array([z.service_power_lin_coef for z in zeas], dtype=float)
    c_quad = np.array([z.service_power_quad_coef for z in zeas], dtype=float)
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
    """执行单时段 ZEA 边缘算力三类队列分配与状态转移（严格优先级：FDL → IDL → BDL）。"""
    total_local_cap = np.maximum(local_service_setpoint, 0.0) + np.maximum(vfc_support_setpoint, 0.0)
    arr_fdl = np.maximum(fdl_arrival_unit, 0.0)
    arr_bdl = np.maximum(bdl_arrival_unit, 0.0)
    arr_idl = np.maximum(idl_arrival_unit, 0.0)
    cur_bdl_queue = np.maximum(bdl_backlog_unit, 0.0)

    # 1. 第一优先级：即时关键任务 FDL，处理不足直接产生丢弃量 missed_fdl
    served_fdl = np.minimum(total_local_cap, arr_fdl)
    missed_fdl = np.maximum(arr_fdl - served_fdl, 0.0)
    rem_cap = np.maximum(total_local_cap - served_fdl, 0.0)

    # 2. 第二优先级：交互式任务 IDL，优先扣减跨区迁出量，剩余部分用本地算力承接
    effective_idl_mig = np.minimum(np.maximum(idl_migration_setpoint, 0.0), arr_idl)
    idl_local_demand = np.maximum(arr_idl - effective_idl_mig, 0.0)
    served_idl_local = np.minimum(rem_cap, idl_local_demand)
    missed_idl = np.maximum(idl_local_demand - served_idl_local, 0.0)
    rem_cap = np.maximum(rem_cap - served_idl_local, 0.0)

    # 3. 第三优先级：批处理任务 BDL，消化历史积压与新到达量，未完成部分结转至下一拍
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
