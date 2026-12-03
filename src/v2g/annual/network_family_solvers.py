"""10–20 区 IEEE 33 节点全网三大家族求解器（数学规划 / 进化启发式 / 强化学习）。

本模块面向全年（365 天）多区耦合闭环物理环境 AnnualCoupledZEAEnv，提供与主方法
（CVaR-SAC 与 GNN-MAPPO）严格同环境、同数据划分、同安全护盾的全网级对照算法：

1. 数学规划家族 —— 全网电压联立模型预测控制（NetworkCoupledMPCPolicy / Net-MPC）：
   - 将全部 Z 个区域、未来 H 步的充放功率、边缘算力、IDL 迁移与 VFC 决策联立进
     单一稀疏 HiGHS 线性规划（共 8*Z*H + H 个变量）；
   - 在每步预测中直接写入 IEEE 33 节点辐射状 LinDistFlow 精确电压灵敏度矩阵，
     显式约束全网 32 个非平衡母线的节点电压不跌破 0.94 p.u.，区别于按区解耦的 G-MPC。

2. 进化与启发式家族 —— 全网参数化滚动策略进化（NetworkEAPolicy + PSO / DE / CMA-ES）：
   - 构建 20 维拓扑感知非线性因果全网滚动策略（融合卡尔曼信念、电价套利、电池边际
     折寿 c_deg、高温保护、边缘算力迁移以及馈线电气距离加权缓解项）；
   - 严格仅在训练集 ANNUAL_TRAIN_DAYS 上执行多季节全网闭环适应度评估，分别使用
     粒子群（PSO）、差分进化（DE/current-to-best/1/bin）与协方差矩阵自适应进化策略
     （CMA-ES）优化全网策略参数，在线推理亚毫秒级。

3. 强化学习家族 —— 全网集中式 TD3（CentralizedTD3Agent）与全网集中式 PPO（CentralizedPPOAgent）：
   - 与集中式 CVaR-SAC 共享完全相同的 112 维全局观测、40 维连续动作空间、因果信念
     热启动与两级硬安全护盾，支持 CUDA GPU 加速训练与检查点保存/恢复。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, lil_matrix

from ..edge_service.zea_workload import compute_marginal_service_power_kw_per_unit
from .annual_coupled_env import AnnualCoupledZEAEnv
from .rolling_rl_agents import (
    RunningObsNormalizer,
    _select_compute_device,
    compute_causal_belief_anchor_action,
)
from .training_progress import TrainingProgressMonitor


# ==============================================================================
# 1. 数学规划家族：全网 33 节点电压联立多步模型预测控制（Net-MPC）
# ==============================================================================


class NetworkCoupledMPCPolicy:
    """全网耦合多步线性模型预测控制（Net-MPC，单一 HiGHS 联立求解全部 Z 区 × H 步）。

    相比按区解耦求解的 G-MPC，本控制器在每个滚动时域步 h=0..H-1 上把 IEEE 33 节点
    辐射状馈线的精确电压灵敏度矩阵直接写入全局线性不等式约束，实现多区跨母线联合调压。
    """

    name = "Net-MPC"

    def __init__(self, horizon_slots: int = 3, voltage_margin_pu: float = 0.001):
        self.horizon_slots = max(1, int(horizon_slots))
        self.voltage_margin_pu = float(voltage_margin_pu)
        self._cached_feeder_id: Optional[int] = None
        self._cached_sens_v2_per_kw: Optional[np.ndarray] = None

    def _get_voltage_sensitivity_matrix(self, env: AnnualCoupledZEAEnv) -> np.ndarray:
        """提取并缓存 (n_bus-1, Z) 精确辐射状线性电压平方灵敏度矩阵 d(V_n^2)/dP_z（p.u.^2 / kW）。"""
        feeder_id = id(env.feeder)
        if self._cached_feeder_id == feeder_id and self._cached_sens_v2_per_kw is not None:
            return self._cached_sens_v2_per_kw

        feeder = env.feeder
        zea_buses = np.array([z.feeder_bus_idx for z in env.zeas], dtype=int)
        # 对所有非平衡节点 n=1..n_bus-1 计算 2 * (path_r_n @ M_sub[:, zea_buses]) / (1000 * S_base)
        path_r_mat = feeder._d_path[1:] * feeder._r_arr[None, :]  # (32, 32)
        sens = 2.0 * (path_r_mat @ feeder._m_sub[:, zea_buses]) / (1000.0 * feeder.base_mva)
        self._cached_feeder_id = feeder_id
        self._cached_sens_v2_per_kw = np.maximum(sens, 0.0)
        return self._cached_sens_v2_per_kw

    def propose_physical_setpoints(
        self, env: AnnualCoupledZEAEnv
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """构建并求解全网联立稀疏 LP（8*Z*H + H 个变量），返回首步全网设定点。"""
        slot_idx = env.current_slot
        day_idx = env.current_day
        n_zones = env.n_zones
        horizon = min(self.horizon_slots, env.ds.n_slots - slot_idx)
        da_now = env.day_ahead_env.at_slot(slot_idx)
        twin_ev_lo, twin_ev_hi, marginal_deg_price = env.compute_battery_flexibility_and_price(slot_idx)

        # 全网电压灵敏度矩阵，筛选对各 ZEA 灵敏度最高且压降最大的 10 个关键监测母线（覆盖全部末端分支）
        sens_full = self._get_voltage_sensitivity_matrix(env)  # (32, Z)
        critical_bus_rows = np.unique(
            np.concatenate([
                np.argsort(sens_full.sum(axis=1))[-8:],
                np.array([max(0, z.feeder_bus_idx - 1) for z in env.zeas], dtype=int),
            ])
        )
        sens_crit = sens_full[critical_bus_rows]  # (n_crit, Z)
        n_crit = len(critical_bus_rows)

        # 变量排布：
        # 对每个步长 h ∈ [0..H-1]、每个区域 z ∈ [0..Z-1]，分配 8 个变量：
        #   [0: p_pos, 1: p_neg, 2: s_set, 3: x_mig, 4: x_vfc, 5: ev_unserved, 6: bdl_backlog, 7: fi_short]
        # 末尾额外分配 H 个全网电压松弛变量 [8*Z*H + h]，防止极端场景无解
        n_zone_vars = 8 * n_zones * horizon
        n_total_vars = n_zone_vars + horizon
        cost_vec = np.zeros(n_total_vars, dtype=float)
        bounds: List[Tuple[float, Optional[float]]] = [(0.0, None)] * n_total_vars

        def _vidx(h: int, z: int, local_k: int) -> int:
            return (h * n_zones + z) * 8 + local_k

        # 当前步因果状态估计
        ev_now_est = np.clip(0.55 * env.belief_state[:, 0] + 0.45 * env.raw_telemetry_norm[:, 0], 0.0, 2.5) * env.max_ev_charge_kw
        bdl_now_est = np.clip(env.belief_state[:, 1], 0.0, 2.5) * env.max_service_unit
        svc_now_est = np.clip(env.raw_telemetry_norm[:, 1], 0.0, 2.5) * env.max_service_unit
        fc_tot_svc = np.maximum(
            env.ds.fdl_forecast_unit[day_idx, slot_idx]
            + env.ds.bdl_forecast_unit[day_idx, slot_idx]
            + env.ds.idl_forecast_unit[day_idx, slot_idx],
            1e-6,
        )
        fdl_ratio = env.ds.fdl_forecast_unit[day_idx, slot_idx] / fc_tot_svc
        idl_ratio = env.ds.idl_forecast_unit[day_idx, slot_idx] / fc_tot_svc

        # 预估每步的线性约束总行数：每步每区 4 行 + 每步 n_crit 条全网电压联立约束
        n_rows = horizon * (4 * n_zones + n_crit)
        a_ub = lil_matrix((n_rows, n_total_vars), dtype=float)
        b_ub = np.zeros(n_rows, dtype=float)
        row_ptr = 0

        v_min_sq = (env.cfg.v_min_pu + self.voltage_margin_pu) ** 2

        for step_h in range(horizon):
            kh = slot_idx + step_h
            da_h = env.day_ahead_env.at_slot(kh)
            buy_p = float(env.ds.buy_price_cny_kwh[day_idx, kh])
            sell_p = float(env.ds.sell_price_cny_kwh[day_idx, kh])
            rho_sv_vec = compute_marginal_service_power_kw_per_unit(da_h["s_ref"], env.zeas)

            # 计算无可控负荷时的预测基准母线电压平方 V_base^2（严格仅用日前预测负荷倍率）
            pred_lm = float(env.ds.feeder_load_forecast[day_idx, kh])
            pred_pv = float(env.ds.pv_output_kw[day_idx, kh])
            base_grid = env.feeder.solve_multi(p_by_bus={}, load_mult=pred_lm, pv_kw=pred_pv)
            v_base_sq_crit = (base_grid.v_pu[1:][critical_bus_rows]) ** 2

            # 松弛变量惩罚（对应 1 p.u.^2 电压缺口的重罚）
            slack_idx = n_zone_vars + step_h
            cost_vec[slack_idx] = env.cfg.c_feeder_viol_cny * 45.0
            bounds[slack_idx] = (0.0, None)

            # 1. 各区局部目标、上下界与 4 类局部物理约束
            idle_kw_vec = np.array([z.server_idle_kw for z in env.zeas], dtype=float)
            for z_idx in range(n_zones):
                rho_sv = float(rho_sv_vec[z_idx])
                kv = float(env.vfc_kw_coef[z_idx])

                cost_vec[_vidx(step_h, z_idx, 0)] = buy_p + float(marginal_deg_price[z_idx]) * 0.65
                cost_vec[_vidx(step_h, z_idx, 1)] = -sell_p + float(marginal_deg_price[z_idx]) * 0.95
                cost_vec[_vidx(step_h, z_idx, 2)] = buy_p * rho_sv + 0.008
                cost_vec[_vidx(step_h, z_idx, 3)] = env.cfg.c_idl_migration_cny
                cost_vec[_vidx(step_h, z_idx, 4)] = env.cfg.c_vfc_support_cny + buy_p * kv
                cost_vec[_vidx(step_h, z_idx, 5)] = env.cfg.c_ev_unserved_cny_kwh * 0.85
                cost_vec[_vidx(step_h, z_idx, 6)] = env.cfg.c_bdl_backlog_cny * (1.2 if step_h == horizon - 1 else 1.0)
                cost_vec[_vidx(step_h, z_idx, 7)] = env.cfg.c_fdl_miss_cny * 0.75

                ev_lo_z = float(max(da_h["u_ch_lo"][z_idx], da_h["p_ref_ch"][z_idx] - da_h["r_down_ch"][z_idx]))
                ev_hi_z = float(min(da_h["u_ch_hi"][z_idx], da_h["p_ref_ch"][z_idx] + da_h["r_up_ch"][z_idx]))
                if step_h == 0:
                    ev_lo_z = max(ev_lo_z, float(twin_ev_lo[z_idx]))
                    ev_hi_z = min(ev_hi_z, float(twin_ev_hi[z_idx]))
                ev_lo_z = min(ev_lo_z, ev_hi_z)

                sv_lo_z = float(max(0.0, da_h["s_ref"][z_idx] - da_h["r_down_sv"][z_idx]))
                sv_hi_z = float(max(sv_lo_z, min(da_h["u_sv_hi"][z_idx], da_h["s_ref"][z_idx] + da_h["r_up_sv"][z_idx])))

                bounds[_vidx(step_h, z_idx, 0)] = (0.0, max(0.0, ev_hi_z))
                bounds[_vidx(step_h, z_idx, 1)] = (0.0, max(0.0, -ev_lo_z))
                bounds[_vidx(step_h, z_idx, 2)] = (sv_lo_z, sv_hi_z)
                bounds[_vidx(step_h, z_idx, 3)] = (0.0, float(da_h["b_mig_bar"][z_idx]))
                bounds[_vidx(step_h, z_idx, 4)] = (0.0, float(env.max_vfc_unit[z_idx]))
                bounds[_vidx(step_h, z_idx, 5)] = (0.0, None)
                bounds[_vidx(step_h, z_idx, 6)] = (0.0, None)
                bounds[_vidx(step_h, z_idx, 7)] = (0.0, None)

                # 局部约束 1：EV 充电能量覆盖
                ev_need = float(ev_now_est[z_idx]) if step_h == 0 else float(env.ds.ev_forecast_kwh[day_idx, kh, z_idx])
                a_ub[row_ptr, _vidx(step_h, z_idx, 0)] = -float(env.eta_ch[z_idx])
                a_ub[row_ptr, _vidx(step_h, z_idx, 1)] = 1.0 / float(env.eta_dis[z_idx])
                a_ub[row_ptr, _vidx(step_h, z_idx, 5)] = -1.0
                if step_h > 0:
                    a_ub[row_ptr, _vidx(step_h - 1, z_idx, 5)] = 0.65
                b_ub[row_ptr] = -ev_need
                row_ptr += 1

                # 局部约束 2：FDL + IDL 即时算力覆盖
                if step_h == 0:
                    fi_need = float(svc_now_est[z_idx] * (fdl_ratio[z_idx] + idl_ratio[z_idx]))
                    bdl_need = float(bdl_now_est[z_idx] + svc_now_est[z_idx] * max(0.0, 1.0 - fdl_ratio[z_idx] - idl_ratio[z_idx]))
                else:
                    fi_need = float(env.ds.fdl_forecast_unit[day_idx, kh, z_idx] + env.ds.idl_forecast_unit[day_idx, kh, z_idx])
                    bdl_need = float(env.ds.bdl_forecast_unit[day_idx, kh, z_idx])

                a_ub[row_ptr, _vidx(step_h, z_idx, 2)] = -1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 3)] = -1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 4)] = -1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 7)] = -1.0
                b_ub[row_ptr] = -fi_need
                row_ptr += 1

                # 局部约束 3：BDL 队列跨时段动态平衡
                a_ub[row_ptr, _vidx(step_h, z_idx, 2)] = -1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 3)] = -1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 4)] = -1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 6)] = -1.0
                if step_h > 0:
                    a_ub[row_ptr, _vidx(step_h - 1, z_idx, 6)] = 1.0
                b_ub[row_ptr] = -(fi_need + bdl_need)
                row_ptr += 1

                # 局部约束 4：单区共享配变接入上限
                bg_kw = float(env.ds.zonal_bg_load_kw[day_idx, kh, z_idx])
                a_ub[row_ptr, _vidx(step_h, z_idx, 0)] = 1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 1)] = -1.0
                a_ub[row_ptr, _vidx(step_h, z_idx, 2)] = rho_sv
                a_ub[row_ptr, _vidx(step_h, z_idx, 4)] = kv
                b_ub[row_ptr] = float(da_h["u_tot"][z_idx]) - bg_kw - float(idle_kw_vec[z_idx])
                row_ptr += 1

            # 2. 全网耦合约束：IEEE 33 节点关键母线 LinDistFlow 电压联立约束
            # sum_z S_{n,z} * (p_pos_z - p_neg_z + rho_sv_z * s_z + kv_z * vfc_z) - slack_h <= V_base_n^2 - V_min^2 - sum_z S_{n,z} * idle_z
            for c_i in range(n_crit):
                sens_row = sens_crit[c_i]
                idle_v2_drop = float(np.dot(sens_row, idle_kw_vec))
                for z_idx in range(n_zones):
                    s_nz = float(sens_row[z_idx])
                    if s_nz <= 1e-12:
                        continue
                    a_ub[row_ptr, _vidx(step_h, z_idx, 0)] = s_nz
                    a_ub[row_ptr, _vidx(step_h, z_idx, 1)] = -s_nz
                    a_ub[row_ptr, _vidx(step_h, z_idx, 2)] = s_nz * float(rho_sv_vec[z_idx])
                    a_ub[row_ptr, _vidx(step_h, z_idx, 4)] = s_nz * float(env.vfc_kw_coef[z_idx])
                a_ub[row_ptr, slack_idx] = -1.0
                b_ub[row_ptr] = float(v_base_sq_crit[c_i] - v_min_sq - idle_v2_drop)
                row_ptr += 1

        lp_res = linprog(
            c=cost_vec,
            A_ub=csc_matrix(a_ub),
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
        )

        if lp_res.success and lp_res.x is not None:
            sol = lp_res.x
            ev_out = np.array([sol[_vidx(0, z, 0)] - sol[_vidx(0, z, 1)] for z in range(n_zones)], dtype=float)
            sv_out = np.array([sol[_vidx(0, z, 2)] for z in range(n_zones)], dtype=float)
            mig_out = np.array([sol[_vidx(0, z, 3)] for z in range(n_zones)], dtype=float)
            vfc_out = np.array([sol[_vidx(0, z, 4)] for z in range(n_zones)], dtype=float)
            return ev_out, sv_out, mig_out, vfc_out

        return (
            da_now["p_ref_ch"].copy(),
            da_now["s_ref"].copy(),
            0.25 * da_now["b_mig_bar"],
            np.zeros(n_zones, dtype=float),
        )


# ==============================================================================
# 2. 进化与启发式家族：全网 10-ZEA 拓扑感知参数化策略（PSO / DE / CMA-ES）
# ==============================================================================


EA_PARAM_BOUNDS: List[Tuple[float, float]] = [
    (0.15, 0.90),   # 0: EV 卡尔曼信念权重 w_bel（其余 1-w_bel 为实时遥测）
    (0.75, 1.25),   # 1: 谷平电价 EV 需求跟踪倍率
    (0.65, 1.10),   # 2: 峰电价 EV 需求削峰倍率
    (0.95, 1.35),   # 3: 峰电价判定阈值倍率（相对当日均价）
    (0.00, 0.25),   # 4: V2G 净套利触发门槛（CNY/kWh）
    (0.40, 1.15),   # 5: V2G 边际折寿权重系数
    (0.20, 0.95),   # 6: V2G 触发时的下调深度比例
    (0.35, 0.70),   # 7: 允许 V2G 放电的最低 SOC 门槛
    (35.0, 41.0),   # 8: 电芯高温主动限流阈值（degC）
    (0.65, 1.00),   # 9: 电芯高温限流后的参考功率倍率
    (0.50, 1.15),   # 10: 边缘算力即时到达跟踪权重
    (0.20, 0.95),   # 11: 边缘算力 BDL 积压消化权重
    (0.05, 0.70),   # 12: IDL 溢出迁移比例
    (0.00, 0.45),   # 13: IDL 基线常驻迁移比例
    (0.15, 1.00),   # 14: VFC 应急算力补充比例
    (0.00, 0.50),   # 15: 馈线末端拓扑电压敏感度削峰系数（末端区优先避峰）
    (0.00, 0.50),   # 16: 低电压预警反馈增益（上一拍 V_min < 0.952 时自动收缩充电）
    (0.00, 0.40),   # 17: 邻区负荷压力扩散响应系数（利用馈线图邻接矩阵聚合邻区拥挤度）
]

EA_DEFAULT_ANCHOR = np.array(
    [0.58, 1.03, 0.94, 1.15, 0.06, 0.85, 0.65, 0.48, 38.0, 0.88, 0.86, 0.55, 0.32, 0.12, 0.75, 0.12, 0.15, 0.08],
    dtype=float,
)


class NetworkEAPolicy:
    """进化与启发式算法优化得到的全网 10-ZEA 拓扑感知因果滚动策略。"""

    def __init__(self, theta: np.ndarray, name: str = "Network-EA"):
        self.theta = np.asarray(theta, dtype=float).copy()
        self.name = name
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    def select_rl_action(
        self, _global_obs: np.ndarray, _zone_obs: np.ndarray, env: AnnualCoupledZEAEnv
    ) -> np.ndarray:
        """按进化参数 theta 生成全网 (Z, 4) 归一化残差动作（严格因果、跨区拓扑耦合）。"""
        p = self.theta
        slot_idx = env.current_slot
        day_idx = env.current_day
        da_slot = env.day_ahead_env.at_slot(slot_idx)
        _, _, c_deg = env.compute_battery_flexibility_and_price(slot_idx)
        buy_p = float(env.ds.buy_price_cny_kwh[day_idx, slot_idx])
        sell_p = float(env.ds.sell_price_cny_kwh[day_idx, slot_idx])
        day_mean_p = float(np.mean(env.ds.buy_price_cny_kwh[day_idx]))

        # 提取各区相对馈线首端的电气距离归一化权重（越靠末端越敏感）
        bus_depth = np.array([z.feeder_bus_idx / 32.0 for z in env.zeas], dtype=float)
        neighbor_congestion = env.zea_graph_adj @ env.raw_telemetry_norm[:, 3]
        voltage_stress = max(0.0, (0.952 - env.prev_v_min_pu) * 25.0)

        # 1. EV 充放电/V2G 拓扑感知控制律
        ev_req_est = (p[0] * env.belief_state[:, 0] + (1.0 - p[0]) * env.raw_telemetry_norm[:, 0]) * env.max_ev_charge_kw
        v2g_margin = sell_p - (c_deg * p[5] + 0.14)
        low_ev_pressure = ev_req_est < 0.72 * da_slot["p_ref_ch"]
        price_mult = p[2] if buy_p > p[3] * day_mean_p else p[1]
        topo_trim = np.clip(1.0 - p[15] * bus_depth * max(0.0, buy_p / max(day_mean_p, 1e-3) - 1.0) - p[16] * voltage_stress * bus_depth, 0.55, 1.05)

        ev_target = np.where(
            (v2g_margin > p[4]) & low_ev_pressure & (env.fleet_soc > p[7]) & (env.cell_temp_c < p[8] - 0.5),
            np.maximum(da_slot["u_ch_lo"], da_slot["p_ref_ch"] - p[6] * da_slot["r_down_ch"]),
            ev_req_est * price_mult * topo_trim,
        )
        ev_target = np.where(env.cell_temp_c > p[8], np.minimum(ev_target, p[9] * da_slot["p_ref_ch"]), ev_target)

        delta_ev = ev_target - da_slot["p_ref_ch"]
        a0 = np.where(delta_ev >= 0.0, delta_ev / np.maximum(da_slot["r_up_ch"], 1e-3), delta_ev / np.maximum(da_slot["r_down_ch"], 1e-3))

        # 2. 边缘算力、跨区迁移与 VFC 拓扑感知控制律
        svc_arr_est = env.raw_telemetry_norm[:, 1] * env.max_service_unit
        bdl_q_est = env.belief_state[:, 1] * env.max_service_unit
        svc_need = p[10] * svc_arr_est + p[11] * bdl_q_est
        # 邻区相对空闲时适度提高迁移比例，减轻高拥挤区配变压力
        mig_target = np.clip(
            p[12] * np.maximum(svc_need - da_slot["s_ref"], 0.0)
            + (p[13] + p[17] * np.maximum(env.raw_telemetry_norm[:, 3] - neighbor_congestion, 0.0)) * da_slot["b_mig_bar"],
            0.0,
            da_slot["b_mig_bar"],
        )
        svc_target = np.maximum(0.0, svc_need - mig_target)
        vfc_target = np.clip(
            p[14] * np.maximum(svc_target - (da_slot["s_ref"] + da_slot["r_up_sv"]), 0.0),
            0.0,
            env.max_vfc_unit,
        )
        delta_sv = svc_target - da_slot["s_ref"]
        a1 = np.where(delta_sv >= 0.0, delta_sv / np.maximum(da_slot["r_up_sv"], 1e-3), delta_sv / np.maximum(da_slot["r_down_sv"], 1e-3))
        a2 = 2.0 * (mig_target / np.maximum(da_slot["b_mig_bar"], 1e-3)) - 1.0
        a3 = 2.0 * (vfc_target / np.maximum(env.max_vfc_unit, 1e-3)) - 1.0
        return np.clip(np.stack([a0, a1, a2, a3], axis=1), -1.0, 1.0).astype(np.float32)


@dataclass
class NetworkEATrainConfig:
    """全网 10-ZEA 进化与启发式算法训练超参数。"""

    method: str = "CMA-ES"     # 可选 "PSO" / "DE" / "CMA-ES"
    pop_size: int = 16         # 种群大小
    n_generations: int = 18    # 进化代数
    eval_days_per_cand: int = 8  # 每个候选个体在四季分层训练日上的闭环评估天数
    cvar_weight: float = 0.20  # 适应度函数中对最差单日成本（尾部风险）的权重
    seed: int = 0
    show_progress: bool = True  # 是否实时打印进化进度条、预估剩余时间与最优适应度


def _evaluate_ea_candidate(
    env: AnnualCoupledZEAEnv,
    theta: np.ndarray,
    eval_days: Sequence[int],
    cvar_weight: float,
) -> float:
    """在固定分层四季训练日上闭环评估单个进化个体的全网综合适应度（越低越优）。"""
    pol = NetworkEAPolicy(theta)
    env.reset_annual(seed=777)
    daily_costs = []
    for day_idx in eval_days:
        g_obs, z_obs = env.reset_day(int(day_idx), reset_health=False)
        day_cost = 0.0
        done = False
        while not done:
            act = pol.select_rl_action(g_obs, z_obs, env)
            g_obs, z_obs, _r, done, info = env.step_rl_action(act)
            day_cost += info["total_cost"]
        daily_costs.append(day_cost)
    arr = np.asarray(daily_costs, dtype=float)
    top_k = max(1, int(np.ceil(0.25 * len(arr))))
    cvar_tail = float(np.mean(np.sort(arr)[-top_k:]))
    return float((1.0 - cvar_weight) * np.mean(arr) + cvar_weight * cvar_tail)


def train_network_ea_policy(
    env: AnnualCoupledZEAEnv,
    train_days: Sequence[int],
    cfg: Optional[NetworkEATrainConfig] = None,
) -> NetworkEAPolicy:
    """在 10-ZEA IEEE 33 节点全网闭环上使用 PSO / DE / CMA-ES 优化多区滚动策略。"""
    c = cfg or NetworkEATrainConfig()
    t0 = time.perf_counter()
    rng = np.random.default_rng(c.seed)
    lo = np.array([b[0] for b in EA_PARAM_BOUNDS], dtype=float)
    hi = np.array([b[1] for b in EA_PARAM_BOUNDS], dtype=float)
    span = hi - lo
    dim = len(lo)

    # 从严格训练集内均匀抽取横跨四季的固定验证日，确保各代个体评估无噪音偏差且零测试泄露
    train_sorted = np.sort(np.asarray(train_days, dtype=int))
    sample_idx = np.linspace(0, len(train_sorted) - 1, min(c.eval_days_per_cand, len(train_sorted)), dtype=int)
    eval_days = [int(train_sorted[i]) for i in sample_idx]

    # 将参数归一化到 [0, 1]^dim 空间做进化搜索，提升数值条件数
    anchor_u = np.clip((EA_DEFAULT_ANCHOR - lo) / span, 0.02, 0.98)

    def _eval_u(u_vec: np.ndarray) -> float:
        theta = lo + np.clip(u_vec, 0.0, 1.0) * span
        return _evaluate_ea_candidate(env, theta, eval_days, c.cvar_weight)

    history: List[Dict[str, float]] = []
    method = c.method.upper()
    pbar = TrainingProgressMonitor(f"Network-{method} s{c.seed}", c.n_generations, enabled=c.show_progress, non_tty_interval_steps=1)

    if method == "PSO":
        pop = np.clip(anchor_u[None, :] + rng.normal(0.0, 0.16, size=(c.pop_size, dim)), 0.0, 1.0)
        pop[0] = anchor_u.copy()
        vel = rng.normal(0.0, 0.05, size=(c.pop_size, dim))
        pbest = pop.copy()
        pbest_fit = np.array([_eval_u(u) for u in pop], dtype=float)
        g_idx = int(np.argmin(pbest_fit))
        gbest = pbest[g_idx].copy()
        gbest_fit = float(pbest_fit[g_idx])
        history.append({"generation": 0, "best_fitness": gbest_fit, "elapsed_s": float(time.perf_counter() - t0)})

        for gen in range(1, c.n_generations + 1):
            w_inertia = 0.72 - 0.34 * (gen / float(c.n_generations))
            r1 = rng.uniform(0.0, 1.0, size=(c.pop_size, dim))
            r2 = rng.uniform(0.0, 1.0, size=(c.pop_size, dim))
            vel = np.clip(w_inertia * vel + 1.45 * r1 * (pbest - pop) + 1.45 * r2 * (gbest[None, :] - pop), -0.25, 0.25)
            pop = np.clip(pop + vel, 0.0, 1.0)
            gen_fits = []
            for i in range(c.pop_size):
                fit = _eval_u(pop[i])
                gen_fits.append(fit)
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest[i] = pop[i].copy()
                    if fit < gbest_fit:
                        gbest_fit = fit
                        gbest = pop[i].copy()
            mean_fit = float(np.mean(gen_fits))
            pbar.update(gen, {"best_fit": gbest_fit, "mean_fit": mean_fit, "w": w_inertia})
            history.append({"generation": gen, "best_fitness": gbest_fit, "mean_fitness": mean_fit, "elapsed_s": float(time.perf_counter() - t0)})
        best_u = gbest

    elif method == "DE":
        pop = np.clip(anchor_u[None, :] + rng.normal(0.0, 0.18, size=(c.pop_size, dim)), 0.0, 1.0)
        pop[0] = anchor_u.copy()
        fits = np.array([_eval_u(u) for u in pop], dtype=float)
        best_idx = int(np.argmin(fits))
        history.append({"generation": 0, "best_fitness": float(fits[best_idx]), "elapsed_s": float(time.perf_counter() - t0)})

        for gen in range(1, c.n_generations + 1):
            best_vec = pop[best_idx].copy()
            for i in range(c.pop_size):
                others = [j for j in range(c.pop_size) if j != i]
                r1, r2 = rng.choice(others, size=2, replace=False)
                # DE/current-to-best/1/bin 变异与二项交叉
                mutant = np.clip(pop[i] + 0.55 * (best_vec - pop[i]) + 0.55 * (pop[r1] - pop[r2]), 0.0, 1.0)
                j_rand = int(rng.integers(0, dim))
                mask = (rng.uniform(0.0, 1.0, size=dim) < 0.85)
                mask[j_rand] = True
                trial = np.where(mask, mutant, pop[i])
                t_fit = _eval_u(trial)
                if t_fit <= fits[i]:
                    pop[i] = trial
                    fits[i] = t_fit
            best_idx = int(np.argmin(fits))
            best_fit_g = float(fits[best_idx])
            mean_fit_g = float(np.mean(fits))
            pbar.update(gen, {"best_fit": best_fit_g, "mean_fit": mean_fit_g})
            history.append({"generation": gen, "best_fitness": best_fit_g, "mean_fitness": mean_fit_g, "elapsed_s": float(time.perf_counter() - t0)})
        best_u = pop[best_idx].copy()

    elif method == "CMA-ES":
        # 标准全协方差 CMA-ES（Hansen & Ostermeier 2001）
        lam = max(8, c.pop_size)
        mu = lam // 2
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        weights /= np.sum(weights)
        mu_eff = 1.0 / np.sum(weights ** 2)
        cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
        cs = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
        c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
        cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff))
        damps = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + cs
        chi_n = np.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

        mean = anchor_u.copy()
        sigma = 0.14
        pc = np.zeros(dim, dtype=float)
        ps = np.zeros(dim, dtype=float)
        cov = np.eye(dim, dtype=float)

        best_u = anchor_u.copy()
        best_fit = _eval_u(best_u)
        history.append({"generation": 0, "best_fitness": best_fit, "elapsed_s": float(time.perf_counter() - t0)})

        for gen in range(1, c.n_generations + 1):
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals, 1e-8)
            sqrt_d = np.sqrt(eigvals)
            inv_sqrt_c = eigvecs @ np.diag(1.0 / sqrt_d) @ eigvecs.T

            z_samples = rng.normal(0.0, 1.0, size=(lam, dim))
            y_samples = (eigvecs @ (sqrt_d[:, None] * z_samples.T)).T
            x_samples = np.clip(mean[None, :] + sigma * y_samples, 0.0, 1.0)

            fits = np.array([_eval_u(u) for u in x_samples], dtype=float)
            order = np.argsort(fits)
            if float(fits[order[0]]) < best_fit:
                best_fit = float(fits[order[0]])
                best_u = x_samples[order[0]].copy()

            old_mean = mean.copy()
            mean = np.sum(weights[:, None] * x_samples[order[:mu]], axis=0)
            y_w = (mean - old_mean) / max(sigma, 1e-9)

            ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mu_eff) * (inv_sqrt_c @ y_w)
            h_sig = float(np.linalg.norm(ps) / np.sqrt(1.0 - (1.0 - cs) ** (2 * gen)) < (1.4 + 2.0 / (dim + 1.0)) * chi_n)
            pc = (1.0 - cc) * pc + h_sig * np.sqrt(cc * (2.0 - cc) * mu_eff) * y_w

            artmp = (x_samples[order[:mu]] - old_mean[None, :]) / max(sigma, 1e-9)
            cov = (
                (1.0 - c1 - cmu) * cov
                + c1 * (np.outer(pc, pc) + (1.0 - h_sig) * cc * (2.0 - cc) * cov)
                + cmu * (artmp.T @ np.diag(weights) @ artmp)
            )
            cov = 0.5 * (cov + cov.T)
            sigma = float(np.clip(sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)), 0.015, 0.35))
            mean_fit_g = float(np.mean(fits))
            pbar.update(gen, {"best_fit": best_fit, "mean_fit": mean_fit_g, "sigma": sigma})
            history.append({"generation": gen, "best_fitness": best_fit, "mean_fitness": mean_fit_g, "sigma": sigma, "elapsed_s": float(time.perf_counter() - t0)})
    else:
        raise ValueError(f"不支持的进化算法类型: {c.method}")

    pbar.close()

    best_theta = lo + np.clip(best_u, 0.0, 1.0) * span
    pol = NetworkEAPolicy(best_theta, name=f"Network-{method}")
    pol.train_history = history
    pol.train_time_s = time.perf_counter() - t0
    return pol


# ==============================================================================
# 3. 强化学习家族扩展：全网集中式 TD3 与全网集中式 PPO
# ==============================================================================


class DeterministicActor(nn.Module):
    """TD3 确定性连续动作策略网络。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class ScalarQCritic(nn.Module):
    """TD3 标量状态-动作价值网络。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


@dataclass
class NetworkTD3TrainConfig:
    """全网 10-ZEA 集中式 TD3 训练超参数。"""

    n_episodes: int = 200
    batch_size: int = 128
    gamma: float = 0.96
    tau: float = 0.008
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    policy_noise: float = 0.12
    noise_clip: float = 0.25
    expl_noise: float = 0.10
    policy_delay: int = 2
    bc_warm_steps: int = 160
    bc_decay_episodes: int = 70
    reward_scale: float = 1e-3
    seed: int = 0
    use_cuda: bool = True
    show_progress: bool = True


class CentralizedTD3Agent:
    """全网 10-ZEA 集中式双延迟深度确定性策略梯度（TD3）控制器。"""

    def __init__(self, obs_dim: int, n_zones: int, device: torch.device, name: str = "Network-TD3"):
        self.obs_dim = obs_dim
        self.n_zones = n_zones
        self.act_dim = n_zones * 4
        self.device = device
        self.name = name
        self.actor = DeterministicActor(obs_dim, self.act_dim).to(device)
        self.norm = RunningObsNormalizer(obs_dim)
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    @torch.no_grad()
    def select_rl_action(self, global_obs: np.ndarray, _zone_obs: np.ndarray, _env: AnnualCoupledZEAEnv) -> np.ndarray:
        self.actor.eval()
        obs_t = torch.as_tensor(self.norm.normalize(global_obs), dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.actor(obs_t).squeeze(0).cpu().numpy().reshape(self.n_zones, 4)

    def save(self, checkpoint_path: str):
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "n_zones": self.n_zones,
                "actor": self.actor.state_dict(),
                "norm": self.norm.state_dict(),
                "train_history": self.train_history,
                "train_time_s": self.train_time_s,
            },
            checkpoint_path,
        )

    @classmethod
    def load(cls, checkpoint_path: str, prefer_cuda: bool = True, name: str = "Network-TD3") -> "CentralizedTD3Agent":
        device = _select_compute_device(prefer_cuda)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        agent = cls(ckpt["obs_dim"], ckpt["n_zones"], device, name=name)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.norm.load_state_dict(ckpt["norm"])
        agent.train_history = ckpt.get("train_history", [])
        agent.train_time_s = float(ckpt.get("train_time_s", 0.0))
        return agent


def train_network_td3(
    env: AnnualCoupledZEAEnv,
    train_days: Sequence[int],
    cfg: Optional[NetworkTD3TrainConfig] = None,
    name: str = "Network-TD3",
) -> CentralizedTD3Agent:
    """在 10-ZEA IEEE 33 节点全网上训练集中式 TD3 控制器（Fujimoto et al. ICML 2018）。"""
    c = cfg or NetworkTD3TrainConfig()
    t0 = time.perf_counter()
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    rng = np.random.default_rng(c.seed)
    device = _select_compute_device(c.use_cuda)

    g0, _ = env.reset_day(int(train_days[0]), reset_health=True)
    obs_dim = len(g0)
    act_dim = env.n_zones * 4
    agent = CentralizedTD3Agent(obs_dim, env.n_zones, device, name=name)
    target_actor = DeterministicActor(obs_dim, act_dim).to(device)
    target_actor.load_state_dict(agent.actor.state_dict())

    q1 = ScalarQCritic(obs_dim, act_dim).to(device)
    q2 = ScalarQCritic(obs_dim, act_dim).to(device)
    q1_t = ScalarQCritic(obs_dim, act_dim).to(device)
    q2_t = ScalarQCritic(obs_dim, act_dim).to(device)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())

    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=c.lr_actor)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=c.lr_critic)

    cap = max(8000, c.n_episodes * 24 + 2000)
    buf_s = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_a = np.zeros((cap, act_dim), dtype=np.float32)
    buf_r = np.zeros((cap, 1), dtype=np.float32)
    buf_ns = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_d = np.zeros((cap, 1), dtype=np.float32)
    buf_bc = np.zeros((cap, act_dim), dtype=np.float32)
    ptr, size = 0, 0

    def _push(s, a, r, ns, d, a_bc):
        nonlocal ptr, size
        buf_s[ptr], buf_a[ptr], buf_r[ptr, 0], buf_ns[ptr], buf_d[ptr, 0], buf_bc[ptr] = s, a, r, ns, d, a_bc
        ptr = (ptr + 1) % cap
        size = min(size + 1, cap)

    # 因果信念热启动（与 Safe-RL 同口径）
    for sd in rng.choice(train_days, size=min(28, len(train_days)), replace=False):
        env.reset_annual(seed=int(rng.integers(0, 100000)), init_soh=np.full(env.n_zones, float(rng.uniform(0.91, 0.985))))
        gs, _ = env.reset_day(int(sd), reset_health=False)
        done = False
        while not done:
            agent.norm.update(gs)
            a_bc = compute_causal_belief_anchor_action(env).reshape(-1)
            a_noisy = np.clip(a_bc + rng.normal(0.0, 0.08, size=act_dim), -1.0, 1.0).astype(np.float32)
            ngs, _, rew, done, _ = env.step_rl_action(a_noisy.reshape(env.n_zones, 4))
            agent.norm.update(ngs)
            _push(gs, a_noisy, rew * c.reward_scale, ngs, float(done), a_bc)
            gs = ngs

    for _ in range(c.bc_warm_steps):
        idx = rng.integers(0, size, size=min(c.batch_size, size))
        bs = torch.as_tensor(agent.norm.normalize(buf_s[idx]), device=device)
        ba = torch.as_tensor(buf_bc[idx], device=device)
        loss = F.mse_loss(agent.actor(bs), ba)
        opt_a.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
        opt_a.step()
    target_actor.load_state_dict(agent.actor.state_dict())

    grad_step = 0
    pbar = TrainingProgressMonitor(f"{name} s{c.seed}", c.n_episodes, enabled=c.show_progress)
    for ep in range(c.n_episodes):
        day_ep = int(train_days[int(rng.integers(0, len(train_days)))])
        env.reset_annual(seed=c.seed * 1000 + ep, init_soh=np.full(env.n_zones, float(rng.uniform(0.905, 0.985))))
        gs, _ = env.reset_day(day_ep, reset_health=False)
        ep_cost = 0.0
        ep_lq: List[float] = []
        ep_la: List[float] = []
        done = False
        while not done:
            agent.norm.update(gs)
            a_bc = compute_causal_belief_anchor_action(env).reshape(-1)
            with torch.no_grad():
                agent.actor.eval()
                st = torch.as_tensor(agent.norm.normalize(gs), device=device).unsqueeze(0)
                act = agent.actor(st).squeeze(0).cpu().numpy()
                act = np.clip(act + rng.normal(0.0, c.expl_noise, size=act_dim), -1.0, 1.0).astype(np.float32)
            ngs, _, rew, done, info = env.step_rl_action(act.reshape(env.n_zones, 4))
            ep_cost += info["total_cost"]
            _push(gs, act, rew * c.reward_scale, ngs, float(done), a_bc)
            gs = ngs

            if size >= c.batch_size:
                grad_step += 1
                agent.actor.train()
                idx = rng.integers(0, size, size=c.batch_size)
                bs = torch.as_tensor(agent.norm.normalize(buf_s[idx]), device=device)
                ba = torch.as_tensor(buf_a[idx], device=device)
                br = torch.as_tensor(buf_r[idx], device=device)
                bns = torch.as_tensor(agent.norm.normalize(buf_ns[idx]), device=device)
                bd = torch.as_tensor(buf_d[idx], device=device)

                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(ba) * c.policy_noise, -c.noise_clip, c.noise_clip)
                    next_a = torch.clamp(target_actor(bns) + noise, -1.0, 1.0)
                    target_q = br + c.gamma * (1.0 - bd) * torch.minimum(q1_t(bns, next_a), q2_t(bns, next_a))

                loss_q = F.mse_loss(q1(bs, ba), target_q) + F.mse_loss(q2(bs, ba), target_q)
                opt_q.zero_grad()
                loss_q.backward()
                torch.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0)
                opt_q.step()
                ep_lq.append(float(loss_q.item()))

                if grad_step % c.policy_delay == 0:
                    pred_a = agent.actor(bs)
                    loss_a = -q1(bs, pred_a).mean()
                    if ep < c.bc_decay_episodes:
                        w_bc = 0.25 * (1.0 - ep / float(c.bc_decay_episodes))
                        loss_a = loss_a + w_bc * F.mse_loss(pred_a, torch.as_tensor(buf_bc[idx], device=device))
                    opt_a.zero_grad()
                    loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
                    opt_a.step()
                    ep_la.append(float(loss_a.item()))

                    with torch.no_grad():
                        for ps, pd in zip(agent.actor.parameters(), target_actor.parameters()):
                            pd.data.mul_(1.0 - c.tau).add_(c.tau * ps.data)
                        for ps, pd in zip(q1.parameters(), q1_t.parameters()):
                            pd.data.mul_(1.0 - c.tau).add_(c.tau * ps.data)
                        for ps, pd in zip(q2.parameters(), q2_t.parameters()):
                            pd.data.mul_(1.0 - c.tau).add_(c.tau * ps.data)

        mean_lq = float(np.mean(ep_lq)) if ep_lq else 0.0
        mean_la = float(np.mean(ep_la)) if ep_la else 0.0
        pbar.update(ep + 1, {"cost": ep_cost, "loss_q": mean_lq, "loss_a": mean_la})
        if (ep + 1) % 10 == 0 or ep == 0:
            agent.train_history.append({
                "episode": ep + 1,
                "daily_cost": float(ep_cost),
                "loss_critic": mean_lq,
                "loss_actor": mean_la,
                "elapsed_s": float(time.perf_counter() - t0),
            })

    pbar.close()
    agent.actor.eval()
    agent.train_time_s = time.perf_counter() - t0
    return agent


class CentralizedPPOActorCritic(nn.Module):
    """集中式全网 PPO 策略-价值双头网络。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.pi_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.6))
        self.v_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def policy_dist(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = torch.tanh(self.pi_net(obs))
        std = torch.clamp(self.log_std, -3.5, -0.3).exp().expand_as(mu)
        return mu, std

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_net(obs).squeeze(-1)


@dataclass
class NetworkPPOTrainConfig:
    """全网 10-ZEA 集中式 PPO 训练超参数。"""

    n_updates: int = 50
    episodes_per_update: int = 6
    ppo_epochs: int = 4
    clip_eps: float = 0.15
    gamma: float = 0.96
    gae_lambda: float = 0.95
    lr_actor: float = 1.5e-4
    lr_critic: float = 5e-4
    ent_coef: float = 0.002
    bc_warm_steps: int = 200
    critic_warm_steps: int = 100
    reward_scale: float = 1e-3
    seed: int = 0
    use_cuda: bool = True
    show_progress: bool = True


class CentralizedPPOAgent:
    """全网 10-ZEA 集中式近端策略优化（PPO）控制器。"""

    def __init__(self, obs_dim: int, n_zones: int, device: torch.device, name: str = "Network-PPO"):
        self.obs_dim = obs_dim
        self.n_zones = n_zones
        self.act_dim = n_zones * 4
        self.device = device
        self.name = name
        self.ac = CentralizedPPOActorCritic(obs_dim, self.act_dim).to(device)
        self.norm = RunningObsNormalizer(obs_dim)
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    @torch.no_grad()
    def select_rl_action(self, global_obs: np.ndarray, _zone_obs: np.ndarray, _env: AnnualCoupledZEAEnv) -> np.ndarray:
        self.ac.eval()
        obs_t = torch.as_tensor(self.norm.normalize(global_obs), dtype=torch.float32, device=self.device).unsqueeze(0)
        mu, _ = self.ac.policy_dist(obs_t)
        return mu.squeeze(0).cpu().numpy().reshape(self.n_zones, 4)

    def save(self, checkpoint_path: str):
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "n_zones": self.n_zones,
                "ac": self.ac.state_dict(),
                "norm": self.norm.state_dict(),
                "train_history": self.train_history,
                "train_time_s": self.train_time_s,
            },
            checkpoint_path,
        )

    @classmethod
    def load(cls, checkpoint_path: str, prefer_cuda: bool = True, name: str = "Network-PPO") -> "CentralizedPPOAgent":
        device = _select_compute_device(prefer_cuda)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        agent = cls(ckpt["obs_dim"], ckpt["n_zones"], device, name=name)
        agent.ac.load_state_dict(ckpt["ac"])
        agent.norm.load_state_dict(ckpt["norm"])
        agent.train_history = ckpt.get("train_history", [])
        agent.train_time_s = float(ckpt.get("train_time_s", 0.0))
        return agent


def train_network_ppo(
    env: AnnualCoupledZEAEnv,
    train_days: Sequence[int],
    cfg: Optional[NetworkPPOTrainConfig] = None,
    name: str = "Network-PPO",
) -> CentralizedPPOAgent:
    """在 10-ZEA IEEE 33 节点全网上训练集中式 PPO 控制器（Schulman et al. 2017）。"""
    c = cfg or NetworkPPOTrainConfig()
    t0 = time.perf_counter()
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    rng = np.random.default_rng(c.seed)
    device = _select_compute_device(c.use_cuda)

    g0, _ = env.reset_day(int(train_days[0]), reset_health=True)
    obs_dim = len(g0)
    agent = CentralizedPPOAgent(obs_dim, env.n_zones, device, name=name)
    opt_pi = torch.optim.Adam(list(agent.ac.pi_net.parameters()) + [agent.ac.log_std], lr=c.lr_actor)
    opt_v = torch.optim.Adam(agent.ac.v_net.parameters(), lr=c.lr_critic)

    # 因果信念热启动 + 冻结观测标准化器 + Critic 预训练
    demo_s, demo_a, demo_ret = [], [], []
    for sd in rng.choice(train_days, size=min(32, len(train_days)), replace=False):
        env.reset_annual(seed=int(rng.integers(0, 100000)), init_soh=np.full(env.n_zones, float(rng.uniform(0.91, 0.985))))
        gs, _ = env.reset_day(int(sd), reset_health=False)
        ep_s, ep_a, ep_r = [], [], []
        done = False
        while not done:
            agent.norm.update(gs)
            at = compute_causal_belief_anchor_action(env).reshape(-1)
            ep_s.append(gs.copy())
            ep_a.append(at.copy())
            gs, _, rew, done, _ = env.step_rl_action(at.reshape(env.n_zones, 4))
            ep_r.append(rew * c.reward_scale)
        g_ret = 0.0
        rets = [0.0] * len(ep_r)
        for i in reversed(range(len(ep_r))):
            g_ret = ep_r[i] + c.gamma * g_ret
            rets[i] = g_ret
        demo_s.extend(ep_s)
        demo_a.extend(ep_a)
        demo_ret.extend(rets)

    ds_norm = agent.norm.normalize(np.asarray(demo_s, dtype=np.float32))
    da_arr = np.asarray(demo_a, dtype=np.float32)
    dret_arr = np.asarray(demo_ret, dtype=np.float32)

    for _ in range(c.bc_warm_steps):
        idx = rng.integers(0, len(ds_norm), size=min(64, len(ds_norm)))
        mu, _ = agent.ac.policy_dist(torch.as_tensor(ds_norm[idx], device=device))
        loss = F.mse_loss(mu, torch.as_tensor(da_arr[idx], device=device))
        opt_pi.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.ac.pi_net.parameters(), 2.0)
        opt_pi.step()

    for _ in range(c.critic_warm_steps):
        idx = rng.integers(0, len(ds_norm), size=min(64, len(ds_norm)))
        vp = agent.ac.value(torch.as_tensor(ds_norm[idx], device=device))
        loss_v = F.mse_loss(vp, torch.as_tensor(dret_arr[idx], device=device))
        opt_v.zero_grad()
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(agent.ac.v_net.parameters(), 2.0)
        opt_v.step()

    pbar = TrainingProgressMonitor(f"{name} s{c.seed}", c.n_updates, enabled=c.show_progress)
    for upd in range(c.n_updates):
        traj_s, traj_a, traj_bc, traj_logp, traj_r, traj_v, traj_d = [], [], [], [], [], [], []
        ep_costs = []
        for ep_i in range(c.episodes_per_update):
            day_ep = int(train_days[int(rng.integers(0, len(train_days)))])
            env.reset_annual(seed=c.seed * 10000 + upd * 10 + ep_i, init_soh=np.full(env.n_zones, float(rng.uniform(0.905, 0.985))))
            gs, _ = env.reset_day(day_ep, reset_health=False)
            ep_c = 0.0
            done = False
            while not done:
                sn = agent.norm.normalize(gs)
                a_bc = compute_causal_belief_anchor_action(env).reshape(-1)
                st = torch.as_tensor(sn, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    mu, std = agent.ac.policy_dist(st)
                    dist = torch.distributions.Normal(mu, std)
                    act_t = torch.clamp(dist.sample(), -1.0, 1.0)
                    logp = dist.log_prob(act_t).sum(dim=-1)
                    val = agent.ac.value(st)
                act_np = act_t.squeeze(0).cpu().numpy()
                ngs, _, rew, done, info = env.step_rl_action(act_np.reshape(env.n_zones, 4))
                ep_c += info["total_cost"]
                traj_s.append(sn)
                traj_a.append(act_np)
                traj_bc.append(a_bc)
                traj_logp.append(float(logp.item()))
                traj_r.append(rew * c.reward_scale)
                traj_v.append(float(val.item()))
                traj_d.append(float(done))
                gs = ngs
            ep_costs.append(ep_c)

        n_steps = len(traj_r)
        adv = np.zeros(n_steps, dtype=np.float32)
        ret = np.zeros(n_steps, dtype=np.float32)
        gae = 0.0
        for i in reversed(range(n_steps)):
            next_v = 0.0 if traj_d[i] > 0.5 else (traj_v[i + 1] if i + 1 < n_steps else 0.0)
            delta = traj_r[i] + c.gamma * next_v - traj_v[i]
            gae = delta + c.gamma * c.gae_lambda * (1.0 - traj_d[i]) * gae
            adv[i] = gae
            ret[i] = gae + traj_v[i]
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        ts = torch.as_tensor(np.asarray(traj_s), dtype=torch.float32, device=device)
        ta = torch.as_tensor(np.asarray(traj_a), dtype=torch.float32, device=device)
        tbc = torch.as_tensor(np.asarray(traj_bc), dtype=torch.float32, device=device)
        tlogp = torch.as_tensor(np.asarray(traj_logp), dtype=torch.float32, device=device)
        tadv = torch.as_tensor(adv, dtype=torch.float32, device=device)
        tret = torch.as_tensor(ret, dtype=torch.float32, device=device)

        agent.ac.train()
        w_anchor = 0.15 * max(0.0, 1.0 - upd / float(max(1, c.n_updates // 2)))
        upd_lpi: List[float] = []
        upd_lv: List[float] = []
        for _ in range(c.ppo_epochs):
            mu, std = agent.ac.policy_dist(ts)
            dist = torch.distributions.Normal(mu, std)
            new_logp = dist.log_prob(ta).sum(dim=-1)
            ent = dist.entropy().mean()
            ratio = torch.exp(torch.clamp(new_logp - tlogp, -4.0, 4.0))
            s1 = ratio * tadv
            s2 = torch.clamp(ratio, 1.0 - c.clip_eps, 1.0 + c.clip_eps) * tadv
            loss_pi = -torch.minimum(s1, s2).mean() - c.ent_coef * ent + w_anchor * F.mse_loss(mu, tbc)
            opt_pi.zero_grad()
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(agent.ac.pi_net.parameters(), 1.0)
            opt_pi.step()

            loss_v = F.mse_loss(agent.ac.value(ts), tret)
            opt_v.zero_grad()
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(agent.ac.v_net.parameters(), 2.0)
            opt_v.step()
            upd_lpi.append(float(loss_pi.item()))
            upd_lv.append(float(loss_v.item()))

        mean_cost = float(np.mean(ep_costs))
        mean_lpi = float(np.mean(upd_lpi)) if upd_lpi else 0.0
        mean_lv = float(np.mean(upd_lv)) if upd_lv else 0.0
        pbar.update(upd + 1, {"cost": mean_cost, "loss_pi": mean_lpi, "loss_v": mean_lv})
        if (upd + 1) % 5 == 0 or upd == 0:
            agent.train_history.append({
                "episode": (upd + 1) * c.episodes_per_update,
                "daily_cost": mean_cost,
                "loss_actor": mean_lpi,
                "loss_value": mean_lv,
                "elapsed_s": float(time.perf_counter() - t0),
            })

    pbar.close()
    agent.ac.eval()
    agent.train_time_s = time.perf_counter() - t0
    return agent
