"""Imp-25：日前–实时（DA + RT）两级电力市场清算与 Conformal 风险对冲结算器。

将 V2G 聚合商的每日运行从“单阶段事后电价结算”升级为工业级两级市场规则：
1. **日前市场申报（Stage 1 DA）**：依据预测负荷轨迹及在线/离线 Conformal 不确定度半径，
   申报次日 96 时段能量基线 ``P_da[k]`` 与双向 AGC 备用容量 ``(R_up[k], R_dn[k])``；
2. **实时偏差考核（Stage 2 RT）**：在真实天气/来车/电价扰动实现后，对实测注入 ``P_rt[k]``
   与日前申报的偏差执行非对称双重惩罚（超抽高罚、少发折价、备用缺口违约扣款）。
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .model import DT_H, STEPS_PER_DAY


@dataclass
class DARTSchedule:
    """日前申报调度计划。"""

    p_da_kw: np.ndarray
    r_up_kw: np.ndarray
    r_dn_kw: np.ndarray
    risk_buffer_kw: float


@dataclass
class DARTSettlement:
    """两级市场清算报告。"""

    da_energy_cost: float
    da_reserve_revenue: float
    rt_imbalance_cost: float
    reserve_clawback: float
    aging_cost: float
    departure_penalty: float
    net_profit_yuan: float
    mean_abs_imbalance_kw: float
    imbalance_kwh: float


class TwoStageElectricityMarket:
    """日前–实时两级电力市场引擎（含 Conformal 不确定性对冲申报）。"""

    def __init__(
        self,
        up_imbalance_mult: float = 1.65,
        dn_imbalance_mult: float = 0.55,
        reserve_clawback_mult: float = 1.50,
    ):
        self.up_imbalance_mult = float(up_imbalance_mult)
        self.dn_imbalance_mult = float(dn_imbalance_mult)
        self.reserve_clawback_mult = float(reserve_clawback_mult)

    def build_da_bid(
        self,
        p_forecast_kw: np.ndarray,
        r_up_forecast_kw: np.ndarray,
        r_dn_forecast_kw: np.ndarray,
        sigma_p_kw: np.ndarray,
        sigma_r_kw: Optional[np.ndarray] = None,
        risk_kappa: float = 0.0,
    ) -> DARTSchedule:
        """依据功率/备用不确定性半径与风险对冲系数 ``risk_kappa`` 构造日前申报。

        ``risk_kappa = 0`` 为天真确定性均值申报；``risk_kappa > 0`` 按 Conformal
        区间半径自动向保守备用留出缓冲（防止高倍违约惩罚）。
        """
        p_fc = np.asarray(p_forecast_kw, dtype=float).ravel()[:STEPS_PER_DAY]
        ru_fc = np.asarray(r_up_forecast_kw, dtype=float).ravel()[:STEPS_PER_DAY]
        rd_fc = np.asarray(r_dn_forecast_kw, dtype=float).ravel()[:STEPS_PER_DAY]
        sp = np.asarray(sigma_p_kw, dtype=float).ravel()[:STEPS_PER_DAY]
        sr = np.asarray(sigma_r_kw, dtype=float).ravel()[:STEPS_PER_DAY] if sigma_r_kw is not None else 0.35 * sp

        # 高价/高峰不确定度大时适当微调日前充电申报上界、收紧冗余备用声明
        p_da = p_fc + risk_kappa * 0.25 * sp * np.where(p_fc >= 0.0, 1.0, -1.0)
        r_up = np.maximum(0.0, ru_fc - risk_kappa * sr)
        r_dn = np.maximum(0.0, rd_fc - risk_kappa * sr)
        return DARTSchedule(
            p_da_kw=p_da,
            r_up_kw=r_up,
            r_dn_kw=r_dn,
            risk_buffer_kw=float(np.mean(risk_kappa * sr)),
        )

    def settle(self, env_real, da_bid: DARTSchedule) -> DARTSettlement:
        """基于实测闭环 ``env_real.history`` 执行日前+实时两级市场结算。"""
        hist = env_real.history
        if len(hist) != STEPS_PER_DAY:
            raise ValueError(f"需要完整 {STEPS_PER_DAY} 步历史记录，当前 {len(hist)}")

        day = env_real.day
        da_cost = 0.0
        da_res_rev = 0.0
        rt_imb = 0.0
        res_claw = 0.0
        imb_abs = []

        for k, row in enumerate(hist):
            p_da = float(da_bid.p_da_kw[k])
            p_rt = float(row["p_total_kw"])
            pb = float(day.price_buy[k])
            ps = float(day.price_sell[k])
            pr = float(day.reserve_price[k])

            # 1. 日前按报价全额锁定基线电费与备用收益
            da_cost += (p_da * pb if p_da >= 0.0 else p_da * ps) * DT_H
            ru_bid = float(da_bid.r_up_kw[k])
            rd_bid = float(da_bid.r_dn_kw[k])
            da_res_rev += (ru_bid + rd_bid) * pr * DT_H

            # 2. 实时净偏差按非对称惩罚清算
            dp = p_rt - p_da
            imb_abs.append(abs(dp))
            if dp >= 0.0:
                # 实时实际抽电高于日前计划（或少反送）：按高价违约惩罚购入差额
                rt_imb += dp * pb * self.up_imbalance_mult * DT_H
            else:
                # 实时抽电低于日前计划（多余反送/缩减）：仅按折价退回/结算
                rt_imb += dp * ps * self.dn_imbalance_mult * DT_H

            # 3. 备用实时可行容量缺口按倍罚扣款
            ru_real = float(row.get("up_kw", ru_bid))
            rd_real = float(row.get("dn_kw", rd_bid))
            res_short = max(0.0, ru_bid - ru_real) + max(0.0, rd_bid - rd_real)
            if res_short > 1e-6:
                res_claw += res_short * pr * self.reserve_clawback_mult * DT_H

        aging = float(env_real.ledger["aging_cost"])
        dep_pen = float(env_real.ledger["departure_penalty"])
        total_net_cost = da_cost - da_res_rev + rt_imb + res_claw + aging + dep_pen
        return DARTSettlement(
            da_energy_cost=round(da_cost, 3),
            da_reserve_revenue=round(da_res_rev, 3),
            rt_imbalance_cost=round(rt_imb, 3),
            reserve_clawback=round(res_claw, 3),
            aging_cost=round(aging, 3),
            departure_penalty=round(dep_pen, 3),
            net_profit_yuan=round(-total_net_cost, 3),
            mean_abs_imbalance_kw=round(float(np.mean(imb_abs)), 3),
            imbalance_kwh=round(float(np.sum(imb_abs) * DT_H), 3),
        )
