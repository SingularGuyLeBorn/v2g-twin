"""P1 电池数字孪生三大核心数据契约（分离真值、外部量测与估计输出）。

命名约定（语义对称）：
1. BatteryStateTrue: 电池内部真实隐状态（仅供物理推进器与事后账本读取）；
2. BatteryMeasurement: 外部 BMS / 充电桩传感器可观测量（仅含端电压、电流、表面温度、环境温度、
   充电末段 16 维健康特征 HI、循环序号、通信延迟与丢包标志）；
3. BatteryStateSohEstimate: P1 全部观测器的标准输出，也是 P2 柔性计算层的唯一电池侧输入。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Union

import numpy as np

# 内部隐状态字段名清单（供单元测试审计 BatteryMeasurement 的字段边界）
FORBIDDEN_HIDDEN_MEASUREMENT_FIELDS: frozenset[str] = frozenset({
    "soc",
    "soh",
    "true_soh",
    "v_rc1",
    "v_rc2",
    "s_hys",
    "t_core_c",
    "r0_eff_ohm",
    "latent_dmg_pct",
    "sei_rel",
    "k_aging_mult",
    "latent_mult",
    "r_cell_mult",
    "ea_temp_mult",
    "aging_noise_cv",
    "damage_pct",
})

ScalarOrArray = Union[float, np.ndarray]


def _as_1d_float_array(val: Union[float, int, np.ndarray, list, tuple], name: str) -> np.ndarray:
    """将标量或一维序列统一规范为只读 float64 一维数组，并检验有限性。"""
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim != 1:
        raise ValueError(f"{name} 必须为标量或一维数组，当前形状为 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 包含 NaN 或 Inf 非法数值")
    arr = arr.copy()
    arr.setflags(write=False)
    return arr


@dataclass
class BatteryStateTrue:
    """电池内部真实隐状态（物理真相，对非 Oracle 观测器与调度策略严格不可见）。

    同时支持两种保真度：
    - fidelity="per_ev": 各物理量为标量 float，描述单辆车电池包；
    - fidelity="aggregate": 各物理量为形状 (Z,) 的 float64 数组，描述 Z 个聚合区等效车队。
    """

    soc: ScalarOrArray                       # 真实荷电状态（基于当前可用容量 e_nom * soh）
    v_rc1: ScalarOrArray                     # 一阶快极化支路电压（V）
    soh: ScalarOrArray                       # 真实健康度（0..1，1.0 表示全新）
    damage_pct: ScalarOrArray = 0.0          # 累计总 SOH 损伤（百分点，含循环与日历）
    cycle_damage_pct: ScalarOrArray = 0.0    # 累计循环老化损伤（百分点）
    calendar_damage_pct: ScalarOrArray = 0.0 # 累计日历老化损伤（百分点）
    t_surf_c: ScalarOrArray = 25.0           # 电池表面温度（°C）
    t_core_c: ScalarOrArray = 25.0           # 电池核心温度（°C，大倍率下高于表面，外部不可直测）
    dod_acc: ScalarOrArray = 0.0             # 累计半周期放电深度积分（无量纲）
    v_rc2: ScalarOrArray = 0.0               # 二阶慢扩散支路电压（V）
    s_hys: ScalarOrArray = 0.0               # OCV 单状态迟滞变量（-1..1）
    r0_eff_ohm: ScalarOrArray = 0.05         # 当前有效欧姆内阻（Ω，随老化/温度演化）
    latent_dmg_pct: ScalarOrArray = 0.0      # 潜伏析锂池存量（百分点，静置期逐渐显化）
    sei_rel: ScalarOrArray = 1.0             # SEI 孔隙相对堵塞度（1.0 = 全新）
    age_days: float = 365.0                  # 电池累计服役日历天数（day）
    # --- Baumhofer (2014) 电芯个体随机动力学离散倍率（严格隐蔽）---
    k_aging_mult: ScalarOrArray = 1.0        # 循环老化速率个体倍率
    latent_mult: ScalarOrArray = 1.0         # 析锂倾向个体倍率
    r_cell_mult: ScalarOrArray = 1.0         # 基准内阻个体倍率
    ea_temp_mult: ScalarOrArray = 1.0        # 温度敏感性个体倍率
    aging_noise_cv: float = 0.0              # 微步老化对数正态过程噪声变异系数
    fidelity: Literal["per_ev", "aggregate"] = "per_ev"


@dataclass(frozen=True)
class BatteryStepResult:
    """单步真实物理推进的纯输出结果（端电压为无噪真值，噪声由量测模型单独注入）。"""

    next_state: BatteryStateTrue             # 推进后的下一拍真实隐状态
    u_true_v: ScalarOrArray                  # 无噪真实端电压（V）
    i_true_a: ScalarOrArray                  # 无噪真实直流电流（A，>0 放电，<0 充电）
    p_dc_kw: ScalarOrArray                   # 电池直流侧净功率（kW，>0 充电，<0 放电）
    delta_e_kwh: ScalarOrArray               # 电池实际接纳的净能量变化（kWh，裁剪后）
    damage_pct: ScalarOrArray                # 本步显化的总 SOH 损伤（百分点）
    cycle_damage_pct: ScalarOrArray          # 本步循环老化贡献（百分点）
    calendar_damage_pct: ScalarOrArray       # 本步日历老化贡献（百分点）
    marginal_c_deg_cny_kwh: ScalarOrArray    # 本步真实边际折寿单价（CNY/kWh）


@dataclass(frozen=True)
class BatteryMeasurement:
    """外部 BMS / 充电桩传感器实际可观测到的量测契约。

    仅封装外部可采量测字段（电流、端电压、表面温度、环境温度与末段充电曲线 HI），
    所有向量字段均按一维形状 (M,) 存储（单车时 M=1，多车时 M=N，聚合区时 M=Z）。
    """

    unit_ids: np.ndarray                             # (M,) int，车辆或聚合区编号
    p_ac_kw: np.ndarray                              # (M,) float，已执行的交流侧功率指令（kW）
    i_pack_a: np.ndarray                             # (M,) float，含噪母线电流测量值（A，>0 放电）
    v_term_v: np.ndarray                             # (M,) float，含噪端电压测量值（V）
    t_surf_c: np.ndarray                             # (M,) float，含噪表面温度测量值（°C）
    t_amb_c: np.ndarray                              # (M,) float，环境温度测量值（°C）
    dt_hours: float = 0.25                           # 本步时长（h）
    step_idx: int = 0                                # 显式离散步序号
    packet_dropped: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=bool))  # (M,) bool，是否丢包保持旧值
    comm_delay_steps: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=int)) # (M,) int，量测延迟步数
    # --- 会话级可观测充电末段健康特征 HI（提取自 CC-CV 末端电压-容量曲线）---
    hi_features: Optional[np.ndarray] = None         # 可选 (M, 16) 单循环 16 维 HI 特征
    cycle_index: Optional[np.ndarray] = None         # 可选 (M,) 已知累计循环序号
    seq_hi_features: Optional[np.ndarray] = None     # 可选 (M, L, 16) 多循环历史 HI 序列
    seq_cycle_indices: Optional[np.ndarray] = None   # 可选 (M, L) 多循环历史循环序号
    age_days: Optional[np.ndarray] = None            # 可选 (M,) 已知车辆/电池服役日历天数（可观测元数据）
    fidelity: Literal["per_ev", "aggregate"] = "per_ev"

    def __post_init__(self) -> None:
        uid = np.asarray(self.unit_ids, dtype=np.int64).reshape(-1).copy()
        uid.setflags(write=False)
        object.__setattr__(self, "unit_ids", uid)
        n_units = uid.shape[0]

        for fname in ("p_ac_kw", "i_pack_a", "v_term_v", "t_surf_c", "t_amb_c"):
            arr = _as_1d_float_array(getattr(self, fname), fname)
            if arr.shape[0] != n_units:
                raise ValueError(f"{fname} 长度 {arr.shape[0]} 与 unit_ids 长度 {n_units} 不一致")
            object.__setattr__(self, fname, arr)

        drop = np.asarray(self.packet_dropped, dtype=bool).reshape(-1)
        if drop.shape[0] == 1 and n_units > 1:
            drop = np.repeat(drop, n_units)
        if drop.shape[0] != n_units:
            raise ValueError(f"packet_dropped 长度 {drop.shape[0]} 与 unit_ids 长度 {n_units} 不一致")
        drop = drop.copy()
        drop.setflags(write=False)
        object.__setattr__(self, "packet_dropped", drop)

        delay = np.asarray(self.comm_delay_steps, dtype=np.int64).reshape(-1)
        if delay.shape[0] == 1 and n_units > 1:
            delay = np.repeat(delay, n_units)
        if delay.shape[0] != n_units:
            raise ValueError(f"comm_delay_steps 长度 {delay.shape[0]} 与 unit_ids 长度 {n_units} 不一致")
        delay = delay.copy()
        delay.setflags(write=False)
        object.__setattr__(self, "comm_delay_steps", delay)

        if self.hi_features is not None:
            hi = np.asarray(self.hi_features, dtype=np.float64)
            if hi.ndim == 1:
                hi = hi.reshape(1, -1)
            if hi.ndim != 2 or hi.shape != (n_units, 16):
                raise ValueError(f"hi_features 形状必须为 ({n_units}, 16)，当前为 {hi.shape}")
            hi = hi.copy()
            hi.setflags(write=False)
            object.__setattr__(self, "hi_features", hi)

        if self.cycle_index is not None:
            cyc = _as_1d_float_array(self.cycle_index, "cycle_index")
            if cyc.shape[0] != n_units:
                raise ValueError(f"cycle_index 长度 {cyc.shape[0]} 与 unit_ids 长度 {n_units} 不一致")
            object.__setattr__(self, "cycle_index", cyc)

        if self.seq_hi_features is not None:
            shi = np.asarray(self.seq_hi_features, dtype=np.float64)
            if shi.ndim == 2:
                shi = shi[None, :, :]
            if shi.ndim != 3 or shi.shape[0] != n_units or shi.shape[2] != 16:
                raise ValueError(f"seq_hi_features 形状必须为 ({n_units}, L, 16)，当前为 {shi.shape}")
            shi = shi.copy()
            shi.setflags(write=False)
            object.__setattr__(self, "seq_hi_features", shi)

        if self.seq_cycle_indices is not None:
            scyc = np.asarray(self.seq_cycle_indices, dtype=np.float64)
            if scyc.ndim == 1:
                scyc = scyc[None, :]
            if scyc.ndim != 2 or scyc.shape[0] != n_units:
                raise ValueError(f"seq_cycle_indices 形状必须为 ({n_units}, L)，当前为 {scyc.shape}")
            scyc = scyc.copy()
            scyc.setflags(write=False)
            object.__setattr__(self, "seq_cycle_indices", scyc)

        if self.age_days is not None:
            age = _as_1d_float_array(self.age_days, "age_days")
            if age.shape[0] != n_units:
                raise ValueError(f"age_days 长度 {age.shape[0]} 与 unit_ids 长度 {n_units} 不一致")
            object.__setattr__(self, "age_days", age)

    @property
    def n_units(self) -> int:
        """本次量测包含的车辆或聚合区数量 M。"""
        return int(self.unit_ids.shape[0])


@dataclass(frozen=True)
class BatteryStateSohEstimate:
    """P1 电池状态与健康度估计的标准输出契约（P2 柔性计算层的唯一电池侧输入）。

    所有数值字段统一规范为只读一维 float64 数组 (M,)：
    - 单车模式 M=1，多车模式 M=N，聚合模式 M=Z；
    - 仅 OracleTruthObserver 允许设置 is_oracle=True，便于评测管线拦截真值泄漏。
    """

    soh_est: np.ndarray                   # (M,) SOH 点估计（无量纲，1.0 = 全新）
    soh_uncertainty: np.ndarray           # (M,) 共形不确定度半宽 q_hat（无量纲 SOH 单位）
    r0_est_ohm: np.ndarray                # (M,) 等效欧姆内阻在线估计（Ω）
    temp_est_c: np.ndarray                # (M,) 电芯温度估计（°C，用于热降额与老化定价）
    soc_est: np.ndarray                   # (M,) SOC 点估计（0..1）
    marginal_aging_cny_kwh: np.ndarray    # (M,) 估计边际折寿单价 c_deg（CNY/kWh）
    calendar_rate_pct_h: np.ndarray       # (M,) 估计日历老化速率（百分点/h）
    v_rc1_est_v: Optional[np.ndarray] = None  # (M,) 一阶快极化电压估计（V）
    v_rc2_est_v: Optional[np.ndarray] = None  # (M,) 二阶慢扩散电压估计（V）
    s_hys_est: Optional[np.ndarray] = None    # (M,) OCV 迟滞状态估计（-1..1）
    soh_lower: Optional[np.ndarray] = None    # (M,) 共形置信下界（供 P2 保守收缩）
    soh_upper: Optional[np.ndarray] = None    # (M,) 共形置信上界
    method: str = "ekf"                       # 估计方法标识
    chemistry: str = "NMC"                    # 化学体系标识
    fidelity: Literal["per_ev", "aggregate"] = "per_ev"
    is_oracle: bool = False                   # 是否使用真值（在线评测必须为 False）

    def __post_init__(self) -> None:
        soh = _as_1d_float_array(self.soh_est, "soh_est")
        n_units = soh.shape[0]
        object.__setattr__(self, "soh_est", soh)

        req_names = (
            "soh_uncertainty",
            "r0_est_ohm",
            "temp_est_c",
            "soc_est",
            "marginal_aging_cny_kwh",
            "calendar_rate_pct_h",
        )
        for fname in req_names:
            arr = _as_1d_float_array(getattr(self, fname), fname)
            if arr.shape[0] != n_units:
                raise ValueError(f"{fname} 长度 {arr.shape[0]} 与 soh_est 长度 {n_units} 不一致")
            object.__setattr__(self, fname, arr)

        if np.any(self.soh_uncertainty < 0.0):
            raise ValueError("soh_uncertainty 不能为负值")

        for opt_name in ("v_rc1_est_v", "v_rc2_est_v", "s_hys_est"):
            raw = getattr(self, opt_name)
            arr = _as_1d_float_array(np.zeros(n_units) if raw is None else raw, opt_name)
            if arr.shape[0] != n_units:
                raise ValueError(f"{opt_name} 长度 {arr.shape[0]} 与 soh_est 长度 {n_units} 不一致")
            object.__setattr__(self, opt_name, arr)

        lo = (
            np.clip(soh - self.soh_uncertainty, 0.0, 1.2)
            if self.soh_lower is None
            else _as_1d_float_array(self.soh_lower, "soh_lower")
        )
        hi = (
            np.clip(soh + self.soh_uncertainty, 0.0, 1.2)
            if self.soh_upper is None
            else _as_1d_float_array(self.soh_upper, "soh_upper")
        )
        object.__setattr__(self, "soh_lower", _as_1d_float_array(lo, "soh_lower"))
        object.__setattr__(self, "soh_upper", _as_1d_float_array(hi, "soh_upper"))

    @property
    def n_units(self) -> int:
        """估计向量长度 M。"""
        return int(self.soh_est.shape[0])
