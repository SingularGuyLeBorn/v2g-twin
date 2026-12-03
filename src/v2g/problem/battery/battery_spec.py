"""P1 电池物理参数规格、保真度档位与车队静态定义。

溯源分级标注约定（所有参数字段均显式标注以下三类来源之一）：
- [实测拟合]: 直接来自公开实验数据集拟合（XJTU 24 芯 NMC / Stanford Joule 232 芯等）；
- [文献典型值]: 来自同行评审文献或工程标准（Plett 2004 / Lin 2014 / Yang 2018 / Baumhofer 2014 等）；
- [压力测试假设]: 场景折算、分箱缩放或极端敏感性假设（实验报告中单独声明并做敏感性分析）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Union

import numpy as np

DEFAULT_ZONE_BUS: int = 18  # 默认单站挂接的 IEEE 33 节点编号 [文献典型值: MATPOWER case33bw 末端弱节点]


@dataclass(frozen=True)
class BatteryElectricalSpec:
    """电池包等效电路（1RC / 2RC+OCV 迟滞）与动态内阻耦合参数。

    额定能量不在此定义：唯一来源是逐车 EVBatteryUnitSpec.e_nom_kwh 或聚合区额定容量。
    """

    # --- 1RC Thevenin 基础电路参数 ---
    v_nom_v: float = 350.0             # 整包标称电压（V），用于功率-电流换算 [文献典型值: 乘用车 400V 平台]
    r0_ohm: float = 0.05               # 25°C 全新欧姆内阻（Ω）[文献典型值: Plett 2004 整包折算]
    rp_ohm: float = 0.03               # 一阶快极化电阻（Ω）[文献典型值: Plett 2004]
    cp_f: float = 2000.0               # 一阶快极化电容（F，时间常数约 60 s）[文献典型值: Plett 2004]
    eta_c: float = 0.95                # 充电 AC-DC 库仑/变换综合效率 [文献典型值: 车载充电机 OBC]
    eta_d: float = 0.95                # 放电 DC-AC 库仑/变换综合效率 [文献典型值: 双向 V2G 变流器]
    soc_min: float = 0.20              # SOC 安全运行下限（过放保护）[文献典型值: 车用 BMS 策略]
    soc_max: float = 0.90              # SOC 安全运行上限（过充保护）[文献典型值: 车用 BMS 策略]
    ocv_min_v: float = 300.0           # SOC=0 线性近似开路电压（V）[文献典型值: 96 串 NMC 平台]
    ocv_max_v: float = 400.0           # SOC=1 线性近似开路电压（V）[文献典型值: 96 串 NMC 平台]

    # --- 2RC 慢扩散支路与单状态 OCV 迟滞（Plett 2004）---
    rp2_ohm: float = 0.04              # 二阶慢扩散极化电阻（Ω）[文献典型值: Plett 2004]
    cp2_f: float = 22500.0             # 二阶慢扩散极化电容（F，时间常数约 900 s）[文献典型值: Plett 2004]
    hys_max_v: float = 2.5             # OCV 迟滞环半幅上限（V）[文献典型值: Plett 2004 整包折算]
    hys_kappa: float = 0.0025          # 迟滞状态安秒收敛率（1/(A·s)）[文献典型值: Plett 2004]
    hys_current_deadband_a: float = 1e-3  # 迟滞状态更新电流死区（A）[压力测试假设: 数值静置阈值]

    # --- 老化与核心温度耦合的动态内阻演化（Lin 2014; Carelli & Bessler 2022）---
    r_ref_temp_c: float = 25.0         # 内阻参考温度（°C）[文献典型值: 标准实验室温度]
    r_age_alpha: float = 4.0           # R0 老化增长斜率 R0(h)=r0*(1+alpha*(1-h)) [文献典型值: Carelli 2022]
    rp1_age_alpha_ratio: float = 0.5   # Rp1 相对 R0 的老化敏感系数比例 [文献典型值: 双支路极化演化]
    rp2_age_alpha_ratio: float = 0.8   # Rp2 相对 R0 的老化敏感系数比例 [文献典型值: 固相扩散受阻演化]
    r_temp_beta: float = 0.015         # 内阻低温指数增长系数（1/°C）[文献典型值: Lin 2014]
    rp1_temp_beta_ratio: float = 0.6   # Rp1 相对 R0 的温敏系数比例 [文献典型值: Lin 2014]
    r_temp_delta_clip_c: float = 40.0  # 内阻温差裁剪半宽（°C）[压力测试假设: 数值防溢出]
    r_temp_factor_min: float = 0.40    # R0/Rp2 温度倍率下限 [压力测试假设: 数值防溢出]
    r_temp_factor_max: float = 3.00    # R0/Rp2 温度倍率上限 [压力测试假设: 数值防溢出]
    rp1_temp_factor_min: float = 0.50  # Rp1 温度倍率下限 [压力测试假设: 数值防溢出]
    rp1_temp_factor_max: float = 2.50  # Rp1 温度倍率上限 [压力测试假设: 数值防溢出]
    r_cell_mult_min: float = 0.50      # 个体离散内阻倍率下限 [压力测试假设: 物理正定保护]

    # --- 端电压安全运行窗 ---
    u_min_v: float = 275.0             # 端电压安全下限（V，触及限放电）[文献典型值: 96 串 NMC 截止]
    u_max_v: float = 420.0             # 端电压安全上限（V，触及限充电）[文献典型值: 96 串 NMC 截止]

    # --- 聚合车队（ZEA 级 400V 平台）辅助换算参数 ---
    agg_v_nom_v: float = 400.0         # 聚合车队等效母线电压（V）[文献典型值: 城网 400V 快充平台]
    agg_r0_nominal_ohm: float = 0.045  # 聚合车队基准内阻（Ω）[文献典型值: 60 kWh 整包等效]
    agg_r0_age_alpha: float = 2.2      # 聚合内阻随 SOH 增长系数 [压力测试假设: 车队平均平滑系数]
    agg_r0_cold_beta: float = 0.015    # 聚合内阻低温增长系数（1/°C）[文献典型值: Lin 2014]
    agg_r0_cold_ref_c: float = 20.0    # 聚合内阻低温起算参考温度（°C）[压力测试假设: 温和气候折点]

    def ocv(self, soc: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """计算线性近似开路电压 OCV(SOC)，支持标量与 NumPy 数组输入，单位 V。"""
        if isinstance(soc, np.ndarray):
            z_clip = np.clip(soc, 0.0, 1.0)
            return self.ocv_min_v + (self.ocv_max_v - self.ocv_min_v) * z_clip
        z_clip = float(np.clip(soc, 0.0, 1.0))
        return self.ocv_min_v + (self.ocv_max_v - self.ocv_min_v) * z_clip

    @property
    def docv_dz(self) -> float:
        """线性 OCV 对 SOC 的一阶导数 dOCV/dz，单位 V。"""
        return self.ocv_max_v - self.ocv_min_v


@dataclass(frozen=True)
class BatteryThermalSpec:
    """电池集总单节点、Core-Surface 双节点热模型与聚合热弛豫参数。"""

    # --- 逐车集总单节点热模型 ---
    thermal_c_j_per_k: float = 20000.0      # 整包集总热容（J/K）[文献典型值: 50 kWh 电池包]
    thermal_h_w_per_k: float = 15.0         # 电池表面对环境对流散热系数（W/K）[文献典型值: 自然/风冷]
    thermal_r_ohm: float = 0.15             # 焦耳产热等效内阻下界（Ω）[文献典型值: 含母排接触电阻]

    # --- 逐车双节点 Core-Surface 热模型（Lin et al. 2014）---
    c_core_j_per_k: float = 12000.0         # 电芯核心热容（J/K）[文献典型值: Lin 2014 整包折算]
    c_surf_j_per_k: float = 8000.0          # 电芯外壳/表面热容（J/K）[文献典型值: Lin 2014 整包折算]
    r_core_surf_k_per_w: float = 0.12       # 核心-表面径向导热热阻（K/W）[文献典型值: Lin 2014]
    two_node_substeps: int = 15             # 15 min 步长下的显式子步数（每步 60 s 防振荡）[压力测试假设: 数值稳定]

    # --- 温度物理边界与热降额阈值 ---
    t_core_min_c: float = 5.0               # 核心温度数值裁剪下限（°C）[压力测试假设: 温控防冻下界]
    t_core_max_c: float = 85.0              # 核心温度数值裁剪上限（°C）[压力测试假设: 热失控前数值界]
    t_surf_min_c: float = 5.0               # 表面温度数值裁剪下限（°C）[压力测试假设: 温控防冻下界]
    t_surf_max_c: float = 80.0              # 表面温度数值裁剪上限（°C）[压力测试假设: 数值上界]
    t_derate_start_c: float = 40.0          # 逐车高温线性降额起始温度（°C）[文献典型值: BMS 热保护]
    t_max_c: float = 45.0                   # 逐车高温切断功率硬上限（°C）[文献典型值: BMS 热保护]

    # --- 聚合车队（1h 步长）离散一阶热弛豫参数 ---
    agg_temp_inertia_weight: float = 0.45   # 聚合电芯温度上一拍惯性权重 [压力测试假设: 1h 指数衰减 exp(-dt/tau)]
    agg_temp_ambient_weight: float = 0.55   # 聚合电芯温度向环境回拉权重（1 - inertia）[压力测试假设]
    agg_ambient_offset_c: float = 1.8       # 充电场站微环境/BMS 待机温升偏置（°C）[压力测试假设]
    agg_joule_rise_coeff: float = 0.0028    # 聚合焦耳温升比例系数（K/(W·h) 折算）[压力测试假设]
    agg_joule_pack_scale: float = 12.0      # 聚合车队高密集群散热折减倍率 [压力测试假设]
    agg_hot_derate_start_c: float = 37.5    # 聚合高温降额起点（°C）[文献典型值]
    agg_hot_derate_slope: float = 0.045     # 聚合高温降额斜率（1/°C）[压力测试假设]
    agg_hot_derate_floor: float = 0.55      # 聚合高温最小可用功率比例 [压力测试假设]
    agg_cold_derate_start_c: float = 11.0   # 聚合低温降额起点（°C）[文献典型值]
    agg_cold_derate_slope: float = 0.020    # 聚合低温降额斜率（1/°C）[压力测试假设]
    agg_cold_derate_floor: float = 0.72     # 聚合低温最小可用功率比例 [压力测试假设]


@dataclass(frozen=True)
class BatteryAgingSpec:
    """循环老化分箱、非线性倍率/DOD 应力、潜伏析锂池与聚合退化折算参数。"""

    # --- 逐车 SOC 分箱常数日历项（未启用 Stanford Arrhenius 时的基线占位）---
    a_low: float = 1e-5                     # 低 SOC 区常数日历老化率（pct/h）[压力测试假设: 占位基线]
    a_mid: float = 1e-5                     # 中 SOC 区常数日历老化率（pct/h）[压力测试假设: 占位基线]
    a_high: float = 1e-5                    # 高 SOC 区常数日历老化率（pct/h）[压力测试假设: 占位基线]

    # --- XJTU 24 颗 NMC 实测电芯拟合循环退化斜率（50 kWh 整包折算）---
    # slope_median = 0.04170755 pct/full_cycle, k_mid = slope / (2 * 50 kWh) = 4.170755e-4 pct/kWh
    k_low: float = 3.336604e-4              # 低 SOC 区循环退化斜率 = 0.8 * k_mid（pct/kWh）[压力测试假设: 分箱比例]
    k_mid: float = 4.170755e-4              # 中 SOC 区循环退化斜率（pct/kWh）[实测拟合: XJTU 24 芯 NMC data/aging_fit.json]
    k_high: float = 6.673208e-4             # 高 SOC 区循环退化斜率 = 1.6 * k_mid（pct/kWh）[压力测试假设: 分箱比例]
    soc_bin_low_upper: float = 0.30         # 低 SOC 分箱上界 [压力测试假设]
    soc_bin_high_lower: float = 0.70        # 高 SOC 分箱下界 [压力测试假设]
    v_loss_cny_per_pct: float = 1000.0      # 每损失 1 个百分点 SOH 的电池残值单价（CNY/pct）[文献典型值: 50kWh 退役折算]
    temp_coeff_per_c: float = 0.03          # 老化温度线性化指数加速系数（1/°C）[文献典型值: Arrhenius 25°C 展开]
    temp_ref_c: float = 25.0                # 老化参考温度（°C）[实测拟合: XJTU 室温循环]

    # --- 非线性 C-rate / 半周期 DOD 应力因子 ---
    crate_exp: float = 0.18                 # C-rate 幂律应力指数 [文献典型值: Wang et al. 2011]
    crate_ref_c: float = 0.14               # 基准慢充倍率（7 kW / 50 kWh = 0.14 C）[文献典型值: 交流慢充桩]
    crate_min_c: float = 0.05               # 倍率下界裁剪（C）[压力测试假设: 防零幂奇异]
    dod_exp: float = 0.22                   # DOD 幂律应力指数 [文献典型值: Xu et al. 2018]
    dod_ref: float = 0.25                   # 基准半周期放电深度 [文献典型值: 日常通勤 V2G 浅循环]
    dod_min: float = 0.08                   # DOD 下界裁剪 [压力测试假设: 防零幂奇异]
    dod_max_for_step: float = 0.85          # 单日累计 DOD 应力封顶 [压力测试假设]
    nonlinear_stress_max: float = 3.0       # 综合非线性应力倍率上限 [压力测试假设: 防外推失真]

    # --- 潜伏析锂延迟池与 SEI 孔隙堵塞正反馈（Yang et al. 2018; Ko et al. 2019）---
    latent_frac: float = 0.35               # 基础析锂入池比例 [文献典型值: Yang 2018 析锂-剥离延迟]
    latent_tau_h: float = 1.5               # 潜伏池静置显化时间常数（h）[文献典型值: Yang 2018]
    sei_pore_feedback: float = 1.5          # SEI 孔隙堵塞对退化速率的正反馈强度 [文献典型值: Yang 2018]
    sei_init_loss_slope: float = 1.5        # 初始 SEI 相对堵塞度 = 1 + slope*(1 - h0) [压力测试假设]
    sei_growth_per_dmg_pct: float = 0.15    # 每 1 pct 永久损失引发的 SEI 相对增量 [压力测试假设]
    latent_gate_base: float = 0.40          # 应力门控基础偏置 [压力测试假设]
    latent_gate_max: float = 1.80           # 应力门控上限 [压力测试假设]
    latent_frac_cap: float = 0.78           # 单步最大入池比例上限 [压力测试假设]
    latent_chg_soc_thresh: float = 0.55     # 充电高 SOC 析锂起算阈值 [文献典型值]
    latent_chg_soc_span: float = 0.35       # 充电高 SOC 归一化跨度 [压力测试假设]
    latent_chg_soc_weight: float = 0.60     # 充电高 SOC 门控权重 [压力测试假设]
    latent_chg_crate_thresh: float = 0.12   # 充电高倍率析锂起算阈值（C）[压力测试假设]
    latent_chg_crate_span: float = 0.25     # 充电高倍率归一化跨度（C）[压力测试假设]
    latent_chg_crate_weight: float = 0.50   # 充电高倍率门控权重 [压力测试假设]
    latent_cold_thresh_c: float = 15.0      # 低温析锂起算温度（°C）[文献典型值: 低温负极析锂]
    latent_cold_span_c: float = 15.0        # 低温归一化跨度（°C）[压力测试假设]
    latent_cold_weight: float = 0.40        # 低温析锂门控权重 [压力测试假设]
    latent_hot_thresh_c: float = 35.0       # 高温副反应起算温度（°C）[文献典型值: 高温 SEI 生长]
    latent_hot_span_c: float = 15.0         # 高温归一化跨度（°C）[压力测试假设]
    latent_hot_weight: float = 0.30         # 高温门控权重 [压力测试假设]

    # --- 个体微步过程噪声裁剪边界（Baumhofer et al. 2014）---
    proc_noise_mult_min: float = 0.45       # 对数正态过程噪声倍率下限 [压力测试假设]
    proc_noise_mult_max: float = 1.90       # 对数正态过程噪声倍率上限 [压力测试假设]

    # --- 聚合车队（全年 365 天 10-ZEA）折算参数 ---
    urban_crate_scale: float = 0.35         # 城市 0.35C 工况相对 XJTU 2C/3C 加速试验的倍率折算 [压力测试假设]
    calendar_park_duty_factor: float = 0.45 # 停驻接入站内分摊的日历老化占空比 [压力测试假设]
    deg_cost_allocation_factor: float = 0.55  # 车队总退化归属调度账本的分摊系数 [压力测试假设]
    agg_v_loss_cny_per_pct: float = 1600.0  # 聚合 60 kWh 整包每 1 pct SOH 折寿估值（CNY/pct）[文献典型值]
    agg_pack_energy_kwh: float = 60.0       # 聚合单车等效额定电量（kWh）[文献典型值: 城网乘用车均值]
    agg_active_to_total_fleet_mult: float = 2.5  # 区域轮换总车队 / 瞬时在桩等效车数倍率 [压力测试假设]
    agg_soc_high_thresh: float = 0.78       # 聚合高 SOC 老化起算阈值 [压力测试假设]
    agg_soc_high_mult: float = 1.65         # 聚合高 SOC 老化倍率 [压力测试假设]
    agg_soc_low_thresh: float = 0.35        # 聚合低 SOC 老化阈值 [压力测试假设]
    agg_soc_low_mult: float = 0.82          # 聚合低 SOC 老化倍率 [压力测试假设]
    agg_hot_coeff_per_c: float = 0.032      # 聚合高温（>25°C）指数加速系数（1/°C）[文献典型值]
    agg_cold_coeff_per_c: float = 0.022     # 聚合低温（<12°C）析锂加速系数（1/°C）[文献典型值]
    agg_cold_ref_c: float = 12.0            # 聚合低温加速起算温度（°C）[文献典型值]
    agg_r0_stress_min: float = 0.95         # 聚合内阻应力倍率下限 [压力测试假设]
    agg_r0_stress_max: float = 2.20         # 聚合内阻应力倍率上限 [压力测试假设]
    agg_soh_floor: float = 0.65             # 聚合车队梯次退役前 SOH 下限 [文献典型值]


@dataclass(frozen=True)
class BatteryFidelityConfig:
    """电池物理保真度档位开关（不可变、可哈希）。"""

    fidelity: Literal["per_ev", "aggregate"] = "per_ev"
    ecm_order: Literal["1rc", "2rc_hys"] = "1rc"
    thermal_mode: Literal["isothermal", "lumped_1node", "core_surface_2node"] = "isothermal"
    nonlinear_aging: bool = False
    latent_plating_aging: bool = False
    use_calendar_arrhenius: bool = False
    chemistry: str = "NMC"

    @classmethod
    def legacy_1rc_lumped(cls) -> "BatteryFidelityConfig":
        """单站 1RC + 单节点热基线档位。"""
        return cls(
            fidelity="per_ev",
            ecm_order="1rc",
            thermal_mode="lumped_1node",
            nonlinear_aging=False,
            latent_plating_aging=False,
            use_calendar_arrhenius=False,
        )

    @classmethod
    def high_fidelity_2rc(cls, use_calendar_arrhenius: bool = False, chemistry: str = "NMC") -> "BatteryFidelityConfig":
        """高保真 2RC+OCV 迟滞 + 双节点 Core-Surface 热 + 非线性应力 + 潜伏析锂池档位。"""
        return cls(
            fidelity="per_ev",
            ecm_order="2rc_hys",
            thermal_mode="core_surface_2node",
            nonlinear_aging=True,
            latent_plating_aging=True,
            use_calendar_arrhenius=use_calendar_arrhenius,
            chemistry=chemistry,
        )

    @classmethod
    def annual_aggregate(cls, chemistry: str = "NMC") -> "BatteryFidelityConfig":
        """全年 365 天 10-ZEA 聚合车队档位（启用 Stanford Arrhenius 日历老化）。"""
        return cls(
            fidelity="aggregate",
            ecm_order="1rc",
            thermal_mode="lumped_1node",
            nonlinear_aging=False,
            latent_plating_aging=False,
            use_calendar_arrhenius=True,
            chemistry=chemistry,
        )


@dataclass(frozen=True)
class EVBatteryUnitSpec:
    """单辆电动汽车电池包的静态规格与行程约束（额定能量唯一来源）。"""

    index: int               # 车队内唯一编号
    bus: int                 # 挂接的配电网母线编号
    arr_step: int            # 到站步序号
    dep_step: int            # 离站步序号
    e_nom_kwh: float         # 额定容量（kWh）——整包容量的唯一来源 [文献典型值]
    h0: float                # 到站初始真实 SOH（0..1，对在线调度器不可见）
    z0: float                # 到站初始真实 SOC（0..1，对在线调度器不可见）
    target: float            # 离站目标 SOC 合约要求（0..1）
    p_max_kw: float          # 充放电桩交流功率上限（kW）
    ramp_kw_per_step: float  # 单步最大功率爬坡速率（kW/步）


def make_default_ev_fleet(
    n_ev: int = 20,
    seed: int = 0,
    bus: int = DEFAULT_ZONE_BUS,
) -> List[EVBatteryUnitSpec]:
    """生成标准测试车队：08:00-10:00 到站、停驻 8 小时、16:00-18:00 离站。

    采用固定顺序的 RandomState 采样，保证可复现性与数值一致性。
    """
    rng = np.random.RandomState(int(seed))
    fleet: List[EVBatteryUnitSpec] = []
    for i in range(int(n_ev)):
        arr = int(rng.randint(32, 41))      # 32-40 步（15 min 步长对应 08:00-10:00）
        dep = arr + 32                       # 停驻 32 步（8 h）
        z0 = float(rng.uniform(0.45, 0.55))
        target = float(rng.uniform(0.72, 0.78))
        fleet.append(
            EVBatteryUnitSpec(
                index=i,
                bus=int(bus),
                arr_step=arr,
                dep_step=dep,
                e_nom_kwh=50.0,
                h0=0.95,
                z0=z0,
                target=target,
                p_max_kw=7.0,
                ramp_kw_per_step=4.0,
            )
        )
    return fleet
