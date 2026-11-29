"""共享数据结构、场景常数和电池参数。

单位约定（全项目统一）：
- 能量 kWh，功率 kW，时间 h，电流 A，电压 V。
- ``p_ac > 0`` 表示从电网取电（充电），``p_ac < 0`` 表示向电网送电（放电）。
- SOC ``z`` 定义在当前可用容量 ``e_nom * h`` 上，而不是额定容量。
- SOH 损伤用百分点：95% 到 94% 记 1 个百分点。
"""

from dataclasses import dataclass, field

import numpy as np

DT_H = 0.25          # 调度步长 15 分钟（h）：一天 96 步，兼顾调度粒度与 AGC 结算
STEPS_PER_DAY = 96   # 每天的调度步数
ZONE_BUS = 18        # 默认充电站挂接的 IEEE 33 节点编号


@dataclass(frozen=True)
class BatteryParams:
    """一阶 Thevenin 等效电路参数。

    额定能量不在这里：它属于具体车辆，唯一来源是 ``EVSpec.e_nom_kwh``。
    OCV 用线性近似 ``ocv(z) = ocv_min + (ocv_max - ocv_min) * z``，
    对最小闭环足够；完整版本应换成实测 OCV 查表。
    """

    # --- 1-RC Thevenin 等效电路（B1 基线动态） ---
    v_nom_v: float = 350.0     # 标称电压（V），用于功率-电流换算
    r0_ohm: float = 0.05       # 欧姆内阻（Ω）：瞬时压降与发热的主要来源
    rp_ohm: float = 0.03       # 极化电阻（Ω）：电化学极化的慢动态
    cp_f: float = 2000.0       # 极化电容（F）：与 rp 构成一阶 RC，时间常数约 60 s
    eta_c: float = 0.95        # 充电库仑效率
    eta_d: float = 0.95        # 放电库仑效率
    soc_min: float = 0.20      # SOC 运行下限（过放保护）
    soc_max: float = 0.90      # SOC 运行上限（过充保护）
    ocv_min_v: float = 300.0   # SOC=0 时的开路电压（V）
    ocv_max_v: float = 400.0   # SOC=1 时的开路电压（V）
    # --- 集总与双节点热模型参数（核心/表面温差限功率与电热老化耦合） ---
    thermal_c_j_per_k: float = 20000.0    # 整包集总热容（J/K）
    thermal_h_w_per_k: float = 15.0       # 对环境的散热系数（W/K）
    thermal_r_ohm: float = 0.15           # 发热等效电阻（Ω），I²R 产热
    c_core_j_per_k: float = 12000.0       # 电芯核心热容（J/K，双节点模型）
    c_surf_j_per_k: float = 8000.0        # 电芯表面热容（J/K）
    r_core_surf_k_per_w: float = 0.12     # 核心-表面热阻（K/W）：大倍率下核心温度显著高于表面
    crate_exp: float = 0.18               # 老化对充放倍率的幂指数（C-rate 应力）
    dod_exp: float = 0.22                 # 老化对放电深度的幂指数（DOD 应力）
    t_max_c: float = 45.0                 # 温度硬上限（°C），触及即切断功率
    t_derate_start_c: float = 40.0        # 温度降额起始点（°C），超过后线性限功率
    # --- B5 动态电化学、迟滞、内阻演化与潜伏退化参数（Plett 2004; Lin 2014; Yang 2018; Carelli 2022） ---
    rp2_ohm: float = 0.04        # 第二级极化电阻（Ω，2-RC 扩散动态）
    cp2_f: float = 22500.0       # 第二级极化电容（F），时间常数约 15 min
    hys_max_v: float = 2.5       # OCV 迟滞环最大幅度（V，充放电路径不重合）
    hys_kappa: float = 0.0025    # 迟滞状态收敛速率（/步）
    r_age_alpha: float = 4.0     # 内阻随老化的增长系数：R0(h) = r0·(1+α(1-h))
    r_temp_beta: float = 0.015   # 内阻的温度系数（/°C，低温内阻显著增大）
    u_min_v: float = 275.0       # 端电压安全下限（V），触及则限制放电功率
    u_max_v: float = 420.0       # 端电压安全上限（V），触及则限制充电功率
    latent_frac: float = 0.35    # 析锂应力进入潜伏池的比例（其余立即计损）
    latent_tau_h: float = 1.5    # 潜伏析锂池的暴露时间常数（h，静置期持续显化为永久损失）
    sei_pore_feedback: float = 1.5  # SEI 孔隙堵塞对内阻的正反馈强度

    def ocv(self, z: float) -> float:
        """开路电压，输入 SOC，输出 V。"""
        z_clip = float(np.clip(z, 0.0, 1.0))
        return self.ocv_min_v + (self.ocv_max_v - self.ocv_min_v) * z_clip

    @property
    def docv_dz(self) -> float:
        """线性 OCV 对 SOC 的导数，单位 V。"""
        return self.ocv_max_v - self.ocv_min_v


@dataclass(frozen=True)
class AgingParams:
    """分档老化参数。

    这些是示例值，必须用同化学体系电芯的静置/浅循环/参考容量试验标定。
    整个项目只通过 ``twin.marginal_aging_price`` 计算老化价格，避免出现
    第二套公式。
    """

    # k_mid 来自 XJTU 24 颗电芯的 2C/3C/R2.5 加速循环拟合：
    # 每循环损失中位数 0.0417 个百分点，换算到 50 kWh 整包为 4.17e-4 百分点/kWh。
    # k_low/k_high 是 0.8/1.6 倍的场景假设；日历项 a_b 尚未从数据辨识。
    # 三档 SOC 区间（低/中/高荷电）各自的日历项 a 与循环项 k：
    # 高荷电区间 k_high 约为 k_mid 的 1.6 倍——这正是"过充入高老化区"被定价惩罚的依据。
    a_low: float = 1e-5                      # 低 SOC 区日历老化系数
    a_mid: float = 1e-5                      # 中 SOC 区日历老化系数
    a_high: float = 1e-5                     # 高 SOC 区日历老化系数
    k_low: float = 3.336604e-4               # 低 SOC 区每 kWh 吞吐的损伤（百分点）
    k_mid: float = 4.170755e-4               # 中 SOC 区（XJTU 实测拟合中位数）
    k_high: float = 6.673208e-4              # 高 SOC 区（双倍老化区）
    v_loss_yuan_per_pct: float = 1000.0      # 每损失 1 个百分点 SOH 的电池残值折算（元）
    temp_coeff_per_c: float = 0.03           # 老化的温度加速系数（/°C，Arrhenius 线性化）


@dataclass(frozen=True)
class EVSpec:
    """一辆车的静态参数。"""

    index: int               # 车队内编号
    bus: int                 # 挂接的馈线节点（决定潮流影响与分区分摊）
    arr_step: int            # 到站步（接入电网的时刻）
    dep_step: int            # 离站步（必须在此之前充到 target）
    e_nom_kwh: float         # 额定能量（kWh）——整包容量的唯一来源
    h0: float                # 到站时的真实 SOH（0-1，调度侧不可见）
    z0: float                # 到站时的初始 SOC
    target: float            # 离站目标 SOC（合约要求，缺口会罚款）
    p_max_kw: float          # 充电桩功率上限（kW）
    ramp_kw_per_step: float  # 每步最大功率变化（kW/步，慢斜坡是 EV 申报备用的瓶颈）


@dataclass
class EVState:
    """一辆车的真实状态。"""

    z: float                 # 真实 SOC（基于当前可用容量 e_nom·h）
    v_rc: float              # 第一级 RC 极化电压（V）
    h: float                 # 真实 SOH（0-1；调度侧只能通过观测器估计）
    damage_pct: float = 0.0  # 累计循环损伤（百分点）
    temp_c: float = 25.0     # 表面温度（°C）
    t_core_c: float = 25.0   # 核心温度（°C，大倍率时高于表面）
    dod_acc: float = 0.0     # 累计放电深度积分（DOD 应力项）
    v_rc2: float = 0.0       # 第二级 RC 扩散电压（V，B5）
    s_hys: float = 0.0       # OCV 迟滞状态（-1..1，B5）
    r0_eff: float = 0.05     # 当前有效欧姆内阻（随老化/温度演化，Ω）
    latent_dmg_pct: float = 0.0  # 潜伏析锂池存量（百分点，静置期逐渐显化）
    sei_rel: float = 1.0     # SEI 孔隙相对堵塞度（1.0 = 全新）
    # --- 电芯个体间随机动力学离散度与微步老化过程噪声（Baumhofer et al. 2014） ---
    # 同一车型不同电芯的退化速度天然不同；这些倍率对调度侧严格隐蔽，
    # 用于检验 Dual-EKF/ACI 能否"盲"识别弱电芯并自动减少其吞吐。
    k_aging_mult: float = 1.0    # 循环老化倍率（对数正态离散）
    latent_mult: float = 1.0     # 析锂倾向倍率
    r_cell_mult: float = 1.0     # 内阻基准倍率
    ea_temp_mult: float = 1.0    # 温度敏感性倍率
    aging_noise_cv: float = 0.0  # 微步老化过程噪声强度（变异系数）


@dataclass
class TwinState:
    """车端估计器的状态与协方差（支持 1RC EKF 与 2RC+Hys Dual-EKF）。"""

    z_hat: float          # SOC 估计值
    v_rc_hat: float       # 第一级极化电压估计（V）
    cov: np.ndarray = field(default_factory=lambda: np.eye(2) * 1e-3)   # 1RC EKF 的 2×2 状态协方差
    p_prev: float = 0.0   # 上一步实际功率（kW，用于延迟补偿）
    v_rc2_hat: float = 0.0    # 第二级扩散电压估计（V，B5）
    s_hys_hat: float = 0.0    # 迟滞状态估计（B5）
    r0_hat: float = 0.05      # 参数滤波器对欧姆内阻的在线估计（Ω）
    h_cap_hat: float = 0.95   # 参数滤波器对有效容量的在线估计（Dual-EKF 输出）
    cov3: np.ndarray = field(default_factory=lambda: np.diag([1e-4, 1e-2, 1e-2]))  # 2RC 状态滤波 3×3 协方差
    theta_cov: np.ndarray = field(default_factory=lambda: np.diag([2e-4, 2e-4]))   # 参数滤波器 2×2 协方差（R0 与容量）


@dataclass
class Action:
    """单个聚合区一步的动作，单位 kW。

    base 为基础功率，up / dn 为向上 / 向下备用容量。
    向上备用表示减少取电，向下备用表示增加取电。
    """

    base_kw: float
    up_kw: float
    dn_kw: float


def make_fleet(n_ev: int = 20, seed: int = 0, bus: int = ZONE_BUS):
    """生成最小闭环车队：08:00–10:00 到站，停 8 h，16:00–18:00 离站。"""
    rng = np.random.RandomState(seed)
    fleet = []
    for i in range(n_ev):
        arr = int(rng.randint(32, 41))          # 32–40 步：08:00–10:00
        dep = arr + 32                           # 停 8 h
        z0 = float(rng.uniform(0.45, 0.55))
        target = float(rng.uniform(0.72, 0.78))
        fleet.append(
            EVSpec(
                index=i,
                bus=bus,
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
