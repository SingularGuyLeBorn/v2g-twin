"""共享数据结构、场景常数和电池参数。

单位约定（全项目统一）：
- 能量 kWh，功率 kW，时间 h，电流 A，电压 V。
- ``p_ac > 0`` 表示从电网取电（充电），``p_ac < 0`` 表示向电网送电（放电）。
- SOC ``z`` 定义在当前可用容量 ``e_nom * h`` 上，而不是额定容量。
- SOH 损伤用百分点：95% 到 94% 记 1 个百分点。
"""

from dataclasses import dataclass, field

import numpy as np

DT_H = 0.25
STEPS_PER_DAY = 96
ZONE_BUS = 18


@dataclass(frozen=True)
class BatteryParams:
    """一阶 Thevenin 等效电路参数。

    额定能量不在这里：它属于具体车辆，唯一来源是 ``EVSpec.e_nom_kwh``。
    OCV 用线性近似 ``ocv(z) = ocv_min + (ocv_max - ocv_min) * z``，
    对最小闭环足够；完整版本应换成实测 OCV 查表。
    """

    v_nom_v: float = 350.0
    r0_ohm: float = 0.05
    rp_ohm: float = 0.03
    cp_f: float = 2000.0
    eta_c: float = 0.95
    eta_d: float = 0.95
    soc_min: float = 0.20
    soc_max: float = 0.90
    ocv_min_v: float = 300.0
    ocv_max_v: float = 400.0
    # 集总与双节点热模型参数（用于核心/表面温差限功率与电热老化耦合）
    thermal_c_j_per_k: float = 20000.0
    thermal_h_w_per_k: float = 15.0
    thermal_r_ohm: float = 0.15
    c_core_j_per_k: float = 12000.0
    c_surf_j_per_k: float = 8000.0
    r_core_surf_k_per_w: float = 0.12
    crate_exp: float = 0.18
    dod_exp: float = 0.22
    t_max_c: float = 45.0
    t_derate_start_c: float = 40.0
    # B5 动态电化学、迟滞、内阻演化与潜伏退化参数（Plett 2004; Lin 2014; Yang 2018; Carelli 2022）
    rp2_ohm: float = 0.04
    cp2_f: float = 22500.0
    hys_max_v: float = 2.5
    hys_kappa: float = 0.0025
    r_age_alpha: float = 4.0
    r_temp_beta: float = 0.015
    u_min_v: float = 275.0
    u_max_v: float = 420.0
    latent_frac: float = 0.35
    latent_tau_h: float = 1.5
    sei_pore_feedback: float = 1.5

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
    a_low: float = 1e-5
    a_mid: float = 1e-5
    a_high: float = 1e-5
    k_low: float = 3.336604e-4
    k_mid: float = 4.170755e-4
    k_high: float = 6.673208e-4
    v_loss_yuan_per_pct: float = 1000.0
    temp_coeff_per_c: float = 0.03


@dataclass(frozen=True)
class EVSpec:
    """一辆车的静态参数。"""

    index: int
    bus: int
    arr_step: int
    dep_step: int
    e_nom_kwh: float
    h0: float
    z0: float
    target: float
    p_max_kw: float
    ramp_kw_per_step: float


@dataclass
class EVState:
    """一辆车的真实状态。"""

    z: float
    v_rc: float
    h: float
    damage_pct: float = 0.0
    temp_c: float = 25.0
    t_core_c: float = 25.0
    dod_acc: float = 0.0
    v_rc2: float = 0.0
    s_hys: float = 0.0
    r0_eff: float = 0.05
    latent_dmg_pct: float = 0.0
    sei_rel: float = 1.0
    # Imp-30: 电芯个体间随机动力学离散度与微步老化过程噪声（Baumhofer et al. 2014）
    k_aging_mult: float = 1.0
    latent_mult: float = 1.0
    r_cell_mult: float = 1.0
    ea_temp_mult: float = 1.0
    aging_noise_cv: float = 0.0


@dataclass
class TwinState:
    """车端估计器的状态与协方差（支持 1RC EKF 与 2RC+Hys Dual-EKF）。"""

    z_hat: float
    v_rc_hat: float
    cov: np.ndarray = field(default_factory=lambda: np.eye(2) * 1e-3)
    p_prev: float = 0.0
    v_rc2_hat: float = 0.0
    s_hys_hat: float = 0.0
    r0_hat: float = 0.05
    h_cap_hat: float = 0.95
    cov3: np.ndarray = field(default_factory=lambda: np.diag([1e-4, 1e-2, 1e-2]))
    theta_cov: np.ndarray = field(default_factory=lambda: np.diag([2e-4, 2e-4]))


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
