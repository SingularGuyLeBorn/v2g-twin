"""全网参数化因果策略族（ParametricCausalPolicy）。

同时作为 RL 热启动信念锚点 / OPD 教师先验与 Network-EA 所使用的同源参数家族。
严格因果输入契约：消费 Observation（obs.belief_state、obs.battery_est、obs.forecast_window、obs.day_ahead_slot）。
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ...problem.dispatch.edge_workload import ZEAConfig
from ...problem.dispatch.information_contracts import Observation


DEFAULT_CAUSAL_THETA = np.array(
    [
        0.58,   # 0: EV 信念权重 (vs 遥测权重)
        0.85,   # 1: V2G 折寿边际系数
        0.14,   # 2: V2G 电池门槛偏置
        0.06,   # 3: V2G 套利净毛利触发阈值
        0.72,   # 4: EV 低需求压敏比例
        0.65,   # 5: V2G 向下调幅比例
        1.15,   # 6: 高电价判别阈值 (相对日均)
        0.94,   # 7: 高电价时段充电收缩系数
        1.03,   # 8: 非高电价时段充电补偿系数
        37.5,   # 9: 允许 V2G 的最高估计温度 (°C)
        38.0,   # 10: 高温保护降载阈值 (°C)
        0.88,   # 11: 高温保护充电系数
        0.86,   # 12: 算力瞬时到达权重
        0.55,   # 13: BDL 队列清零权重
        0.32,   # 14: 跨区 IDL 迁移溢出系数
        0.12,   # 15: 基础 IDL 迁移占比
        0.75,   # 16: VFC 辅助算力兜底比例
        0.48,   # 17: 允许 V2G 的最低估计 SOC
        0.10,   # 18: 馈线低电压预紧缩灵敏度增益
        0.0,    # 19: 预留偏置微调
    ],
    dtype=np.float64,
)


class ParametricCausalPolicy:
    """20 维拓扑与健康感知因果参数化策略（支持直接输出 [-1, 1] 归一化动作或物理设定点）。"""

    name = "ParametricCausal"
    style = "projected"

    def __init__(
        self,
        zeas: Sequence[ZEAConfig],
        theta: Optional[np.ndarray] = None,
        output_mode: str = "physical",  # "physical" | "rl_norm"
    ) -> None:
        self.zeas: List[ZEAConfig] = list(zeas)
        self.n_zones = len(self.zeas)
        self.theta = DEFAULT_CAUSAL_THETA.copy() if theta is None else np.asarray(theta, dtype=np.float64).reshape(20).copy()
        self.output_mode = str(output_mode)
        self._max_ev_kw = np.array([z.max_ev_charge_kw for z in self.zeas], dtype=np.float64)
        self._max_sv_unit = np.array([z.max_local_service_unit for z in self.zeas], dtype=np.float64)
        self._max_vfc_unit = np.array([z.max_vfc_support_unit for z in self.zeas], dtype=np.float64)

    def compute_norm_action(self, obs: Observation) -> np.ndarray:
        """基于因果 Observation 计算 [-1, 1]^(Z, 4) 归一化动作。"""
        th = self.theta
        da_slot = obs.day_ahead_slot
        est = obs.battery_est
        bel = obs.belief_state
        tel = obs.raw_telemetry_norm

        w_bel = float(np.clip(th[0], 0.0, 1.0))
        ev_req_est_kw = (w_bel * bel[:, 0] + (1.0 - w_bel) * tel[:, 0]) * self._max_ev_kw

        if obs.forecast_window is not None and obs.forecast_window.buy_price_cny_kwh.size > 0:
            buy_p = float(obs.forecast_window.buy_price_cny_kwh[0])
            sell_p = float(obs.forecast_window.sell_price_cny_kwh[0])
            day_mean_buy = float(np.mean(obs.forecast_window.buy_price_cny_kwh))
        else:
            buy_p = float(obs.per_zone_mat[0, 15]) * 1.5
            sell_p = float(obs.per_zone_mat[0, 16]) * 1.5
            day_mean_buy = max(buy_p, 0.5)

        v2g_net_margin = sell_p - (est.marginal_aging_cny_kwh * th[1] + th[2])
        low_ev_pressure = ev_req_est_kw < th[4] * da_slot["p_ref_ch"]
        # 基于 P1 观测器的 soc_est / temp_est_c 计算目标功率
        ev_target_kw = np.where(
            (v2g_net_margin > th[3]) & low_ev_pressure & (est.soc_est > th[17]) & (est.temp_est_c < th[9]),
            np.maximum(da_slot["u_ch_lo"], da_slot["p_ref_ch"] - th[5] * da_slot["r_down_ch"]),
            ev_req_est_kw * np.where(buy_p > th[6] * day_mean_buy, th[7], th[8]),
        )
        ev_target_kw = np.where(est.temp_est_c > th[10], np.minimum(ev_target_kw, th[11] * da_slot["p_ref_ch"]), ev_target_kw)
        if obs.grid_obs.prev_v_min_pu < 0.948:
            volt_relief = np.clip((0.948 - obs.grid_obs.prev_v_min_pu) * th[18] * 100.0, 0.0, 0.25)
            ev_target_kw = ev_target_kw * (1.0 - volt_relief)

        delta_ev = ev_target_kw - da_slot["p_ref_ch"]
        act_ev = np.where(
            delta_ev >= 0.0,
            delta_ev / np.maximum(da_slot["r_up_ch"], 1e-3),
            delta_ev / np.maximum(da_slot["r_down_ch"], 1e-3),
        )

        svc_arr_est = np.maximum(tel[:, 1], 0.0) * self._max_sv_unit
        bdl_q_est = np.maximum(bel[:, 1], 0.0) * self._max_sv_unit
        svc_need = th[12] * svc_arr_est + th[13] * bdl_q_est
        mig_target = np.clip(
            th[14] * np.maximum(svc_need - da_slot["s_ref"], 0.0) + th[15] * da_slot["b_mig_bar"],
            0.0,
            da_slot["b_mig_bar"],
        )
        svc_target = np.maximum(0.0, svc_need - mig_target)
        vfc_target = np.clip(
            th[16] * np.maximum(svc_target - (da_slot["s_ref"] + da_slot["r_up_sv"]), 0.0),
            0.0,
            self._max_vfc_unit,
        )

        delta_sv = svc_target - da_slot["s_ref"]
        act_sv = np.where(
            delta_sv >= 0.0,
            delta_sv / np.maximum(da_slot["r_up_sv"], 1e-3),
            delta_sv / np.maximum(da_slot["r_down_sv"], 1e-3),
        )
        act_mig = 2.0 * (mig_target / np.maximum(da_slot["b_mig_bar"], 1e-3)) - 1.0
        act_vfc = 2.0 * (vfc_target / np.maximum(self._max_vfc_unit, 1e-3)) - 1.0
        return np.clip(np.column_stack([act_ev, act_sv, act_mig, act_vfc]) + th[19] * 0.01, -1.0, 1.0).astype(np.float64)

    def act(self, obs: Observation) -> np.ndarray:
        """返回归一化 [-1, 1] 动作或物理设定点 (Z, 4)。"""
        a_norm = self.compute_norm_action(obs)
        if self.output_mode == "rl_norm":
            return a_norm
        da = obs.day_ahead_slot
        ev_kw = np.where(a_norm[:, 0] >= 0.0, da["p_ref_ch"] + a_norm[:, 0] * da["r_up_ch"], da["p_ref_ch"] + a_norm[:, 0] * da["r_down_ch"])
        sv_unit = np.where(a_norm[:, 1] >= 0.0, da["s_ref"] + a_norm[:, 1] * da["r_up_sv"], da["s_ref"] + a_norm[:, 1] * da["r_down_sv"])
        idl_avail = obs.forecast_window.idl_forecast_unit[0] if (obs.forecast_window is not None and obs.forecast_window.idl_forecast_unit.shape[0] > 0) else da["b_mig_bar"]
        mig_unit = 0.5 * (a_norm[:, 2] + 1.0) * np.minimum(da["b_mig_bar"], idl_avail)
        vfc_unit = 0.5 * (a_norm[:, 3] + 1.0) * self._max_vfc_unit
        return np.column_stack([ev_kw, sv_unit, mig_unit, vfc_unit]).astype(np.float64)
