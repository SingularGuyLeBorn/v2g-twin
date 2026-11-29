"""最小闭环环境：20 辆车、单区、IEEE 33 节点馈线、24 h。

环境是唯一的编排层：它持有真实状态、估计状态、随机源、时钟和账本；
物理计算全部调用 ``twin``、``flex``、``agg``、``grid`` 的纯函数，不在
这里重复实现任何公式。

SOH 假设：控制器只读取 ``soh_observer`` 的输出 ``h_est``；默认零偏差、
零噪声，等价于完全可观。真实 SOH 只用于真值推进、离站考核和汇总统计。
接入 ``PinnSohObserver`` 时由 ``soh_sessions`` 提供到站会话特征，日内
损伤按控制侧功率与 SOC 估计推进。
"""

import csv
from typing import Optional
from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np

from ..flexibility.agg import aggregate, allocate, marginal_price
from .agc import step_4s_agc_replay
from ..battery.calendar_aging import CalendarAgingModel
from ..core.contracts import TrafficRequest
from ..core.data_check import validate_data
from ..flexibility.flex import flex_box, is_present
from ..grid import Case33, load_case33
from ..core.paths import DATA_DIR
from ..core.model import (
    Action, AgingParams, BatteryParams, DT_H, EVSpec, STEPS_PER_DAY, make_fleet,
)
from .safety import project_action
from ..battery.soh import AdaptiveConformalCalibrator, SohObserver
from ..traffic import endogenous_price_rebound, generate_traffic_fleet
from ..battery.twin import (
    damage_step,
    dc_power,
    dual_ekf_step,
    effective_resistances,
    ekf_step,
    energy_kwh,
    initial_states,
    step_true,
    target_energy_kwh,
    temperature_power_limit,
    voltage_power_limit,
)

OBS_DIM = 22  # 观测向量维度；策略只允许读这 22 维，保证所有算法信息口径一致


class DispatchConflict(RuntimeError):
    """车群与电网没有共同可行功率区间。"""


class ObsIndex:
    """观测向量的下标约定，策略和环境共用这一份定义。

    分四组：时间/外生曲线（0-5）、车队状态（6-9）、可行域（10-13, 16-17）、
    市场与能量（14-15, 18-21）。所有连续量都做了归一化，量纲见各项注释。
    """

    TIME_SIN = 0        # 日内时刻 sin 编码
    TIME_COS = 1        # 日内时刻 cos 编码
    PRICE = 2           # 购电价，(p-0.35)/0.70 裁剪到 [0,1]
    LOAD = 3            # 基础负荷倍率，(m-0.40)/0.20 裁剪
    PV = 4              # 光伏出力 / 80 kW
    TEMP = 5            # 气温，(T-20)/15
    N_PRESENT = 6       # 在站车辆比例
    MEAN_SOC = 7        # 在站车辆平均 SOC（估计值）
    MEAN_GAP = 8        # 平均离站能量缺口 / 10 kWh
    MAX_GAP = 9         # 最大单车缺口 / 10 kWh
    AGG_LO = 10         # 车群聚合功率下界 / 100 kW
    AGG_HI = 11         # 车群聚合功率上界 / 100 kW
    GRID_LO = 12        # 电网可行区间下界 / 100 kW
    GRID_HI = 13        # 电网可行区间上界 / 100 kW
    AGC = 14            # 上一时刻 AGC 信号（-1..1；刻意滞后一步防信息泄漏）
    MARGINAL_PRICE = 15 # 当前边际老化价 / 0.20
    LO = 16             # 控制区间下界 / 100 kW（车群 ∩ 电网）
    HI = 17             # 控制区间上界 / 100 kW
    E_NOW = 18          # 在站总储能 / 500 kWh
    E_TARGET = 19       # 在站总目标储能 / 500 kWh
    CAP = 20            # 在站总可用容量 / 1000 kWh
    GAP_TOTAL = 21      # 总离站缺口 / 500 kWh


def activate_reserve(base_kw, up_kw, dn_kw, agc):
    """按 AGC 激活备用，返回 ``(实际请求功率, 上调量, 下调量)``。"""
    if agc >= 0.0:
        return base_kw - agc * up_kw, agc * up_kw, 0.0
    return base_kw + (-agc) * dn_kw, 0.0, (-agc) * dn_kw


@dataclass
class DayProfile:
    load_mult: np.ndarray
    pv_kw: np.ndarray
    temp_c: np.ndarray
    price_buy: np.ndarray
    price_sell: np.ndarray
    reserve_price: np.ndarray
    agc: np.ndarray


def load_day(data_dir=None, filename: str = "day.csv") -> DayProfile:
    """读取 96 步日曲线；列名见 data/README.md。"""
    if data_dir is None:
        data_dir = DATA_DIR
    path = Path(data_dir) / filename
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if len(rows) != STEPS_PER_DAY:
        raise ValueError("day.csv 必须是 96 行")
    return DayProfile(
        load_mult=np.array([float(r["load_mult"]) for r in rows]),
        pv_kw=np.array([float(r["pv_kw"]) for r in rows]),
        temp_c=np.array([float(r["temp_c"]) for r in rows]),
        price_buy=np.array([float(r["price_buy"]) for r in rows]),
        price_sell=np.array([float(r["price_sell"]) for r in rows]),
        reserve_price=np.array([float(r["reserve_price"]) for r in rows]),
        agc=np.array([float(r["agc"]) for r in rows]),
    )


def load_fleet(data_dir=None):
    """读取 ``data/fleet_public.csv``，返回 EVSpec 列表。"""
    if data_dir is None:
        data_dir = DATA_DIR
    path = Path(data_dir) / "fleet_public.csv"
    fleet = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fleet.append(EVSpec(
                index=int(row["index"]),
                bus=int(row["bus"]),
                arr_step=int(row["arr_step"]),
                dep_step=int(row["dep_step"]),
                e_nom_kwh=float(row["e_nom_kwh"]),
                h0=float(row["h0"]),
                z0=float(row["z0"]),
                target=float(row["target"]),
                p_max_kw=float(row["p_max_kw"]),
                ramp_kw_per_step=float(row["ramp_kw_per_step"]),
            ))
    return fleet


def load_days(data_dir=None, filename: str = "days_public_30d.csv"):
    """读取 ``day,step,...`` 多日公开曲线，返回 DayProfile 列表。"""
    if data_dir is None:
        data_dir = DATA_DIR
    path = Path(data_dir) / filename
    grouped = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(int(row["day"]), []).append(row)
    days = []
    for day in sorted(grouped):
        rows = grouped[day]
        if len(rows) != STEPS_PER_DAY:
            raise ValueError("多日文件的每天必须是 96 行")
        days.append(DayProfile(
            load_mult=np.array([float(r["load_mult"]) for r in rows]),
            pv_kw=np.array([float(r["pv_kw"]) for r in rows]),
            temp_c=np.array([float(r["temp_c"]) for r in rows]),
            price_buy=np.array([float(r["price_buy"]) for r in rows]),
            price_sell=np.array([float(r["price_sell"]) for r in rows]),
            reserve_price=np.array([float(r["reserve_price"]) for r in rows]),
            agc=np.array([float(r["agc"]) for r in rows]),
        ))
    return days


class V2GEnv:
    """Gym 风格的 24 h 闭环环境（96 步 × 15 min）。

    构造参数按子系统分组（全部有安全默认值，默认即最小闭环）：

    - 车队/数据：``seed, n_ev, data_dir, public, zone_buses, traffic_layer``
    - SOH 观测：``soh_observer, soh_sessions, conformal_margin, adaptive_conformal``
    - 电池物理档位：``thermal, two_node_thermal, nonlinear_aging, dynamic_ecm,
      latent_aging, dual_ekf, calendar_aging, dynamic_battery_twin``（B5 总开关
      会一次打开全部动态物理）；``cell_heterogeneity, aging_cv, aging_proc_cv``
      注入电芯个体离散度
    - 柔性包络：``health_envelope, aging_price("binned"/"linear"), robust_tube,
      tube_margin_kwh, dynamic_tube, tube_window_steps``
    - 电网/市场：``volt_var, endogenous_price, aligned_public``
    - 延迟与 BMS：``obs_delay_steps, act_delay_steps``
    - AGC 结算：``ramp_constrained_reserve, reg_window_s, agc_perf_settlement,
      agc_4s_signal, bess_power_kw, bess_kwh, perf_threshold, clawback_mult``
    - 训练辅助：``reward_shaping``（PBRS 势能塑形，只影响训练奖励，
      绝不污染账本与评测口径）
    """

    def __init__(self, seed: int = 0, n_ev: int = 20, data_dir=None,
                 soh_observer: Optional[SohObserver] = None, soh_sessions=None,
                 health_envelope: bool = True,
                 aging_price: str = "binned", public: bool = False,
                 thermal: bool = False, zone_buses=(18,),
                 calendar_aging: bool = False, chemistry: str = "NMC",
                 age_days: float = 365.0, traffic_layer: str = "T0",
                 reward_shaping: bool = False,
                 two_node_thermal: bool = False,
                 nonlinear_aging: bool = False,
                 conformal_margin: float = 0.0,
                 robust_tube: bool = False,
                 tube_margin_kwh: float = 0.35,
                 dynamic_tube: bool = False,
                 tube_window_steps: int = 5,
                 volt_var: bool = False,
                 endogenous_price: bool = False,
                 aligned_public: bool = False,
                 dynamic_ecm: bool = False,
                 latent_aging: bool = False,
                 dual_ekf: bool = False,
                 obs_delay_steps: int = 0,
                 act_delay_steps: int = 0,
                 dynamic_battery_twin: bool = False,
                 cell_heterogeneity: bool = False,
                 aging_cv: float = 0.25,
                 aging_proc_cv: float = 0.12,
                 adaptive_conformal: bool = False,
                 ramp_constrained_reserve: bool = False,
                 reg_window_s: float = 60.0,
                 agc_perf_settlement: bool = False,
                 agc_4s_signal=None,
                 bess_power_kw: float = 0.0,
                 bess_kwh: float = 0.0,
                 perf_threshold: float = 0.75,
                 clawback_mult: float = 0.5):
        validate_data(data_dir)
        self.seed = int(seed)
        self.soh_observer = soh_observer or SohObserver()
        self.soh_sessions = soh_sessions
        self.health_envelope = bool(health_envelope)
        self.dynamic_battery_twin = bool(dynamic_battery_twin)
        # B5 总开关：一次启用全部动态物理（热/非线性老化/动态 ECM/析锂/Dual-EKF）
        if self.dynamic_battery_twin:
            thermal = True
            two_node_thermal = True
            nonlinear_aging = True
            calendar_aging = True
            dynamic_ecm = True
            latent_aging = True
            dual_ekf = True
        self.thermal = bool(thermal)
        self.two_node_thermal = bool(two_node_thermal)
        self.nonlinear_aging = bool(nonlinear_aging)
        self.dynamic_ecm = bool(dynamic_ecm)
        self.latent_aging = bool(latent_aging)
        self.dual_ekf = bool(dual_ekf)
        self.obs_delay_steps = max(0, int(obs_delay_steps))
        self.act_delay_steps = max(0, int(act_delay_steps))
        self.cell_heterogeneity = bool(cell_heterogeneity)
        self.aging_cv = max(0.0, float(aging_cv))
        self.aging_proc_cv = max(0.0, float(aging_proc_cv))
        self.adaptive_conformal = bool(adaptive_conformal)
        self.ramp_constrained_reserve = bool(ramp_constrained_reserve)
        self.reg_window_s = float(reg_window_s)
        self.agc_perf_settlement = bool(agc_perf_settlement)
        self.agc_4s_signal = agc_4s_signal
        self.bess_power_kw = float(bess_power_kw)
        self.bess_kwh = float(bess_kwh)
        self.perf_threshold = float(perf_threshold)
        self.clawback_mult = float(clawback_mult)
        cal = getattr(self.soh_observer, "calibrator", None)
        self.conformal_margin = float(conformal_margin) if conformal_margin > 0.0 else (
            float(getattr(cal, "q_hat", 0.0)) if (conformal_margin < 0.0 and cal is not None) else 0.0
        )
        self._base_conformal_margin = float(self.conformal_margin)
        self._aci_calibrator = None
        self.robust_tube = bool(robust_tube)
        self.tube_margin_kwh = float(tube_margin_kwh)
        self.dynamic_tube = bool(dynamic_tube)
        self.tube_window_steps = max(1, int(tube_window_steps))
        self.volt_var = bool(volt_var)
        self.endogenous_price = bool(endogenous_price)
        self.aligned_public = bool(aligned_public)
        if aging_price not in ("binned", "linear"):
            raise ValueError("aging_price 只能是 binned 或 linear")
        self.aging_price = aging_price
        self.params = BatteryParams()
        self.aging = AgingParams()
        self.calendar_aging = bool(calendar_aging)
        self.chemistry = str(chemistry)
        self.calendar_model = (
            CalendarAgingModel(chemistry=self.chemistry, age_days=age_days)
            if self.calendar_aging else None
        )
        # 线性老化价：所有 SOC 用同一个 k_mid，用于归因对照。
        self.aging_linear = replace(
            self.aging,
            a_low=self.aging.a_mid,
            a_high=self.aging.a_mid,
            k_low=self.aging.k_mid,
            k_high=self.aging.k_mid,
        )
        self.zone_buses = tuple(int(b) for b in zone_buses)
        if not self.zone_buses:
            raise ValueError("至少需要一个分区节点")
        self.grid: Case33 = load_case33(data_dir, zone_buses=self.zone_buses)
        self.public = bool(public)
        self.traffic_layer = str(traffic_layer).upper()
        self.reward_shaping = bool(reward_shaping)
        self._prev_p_total = 0.0
        self._prev_phi = 0.0
        self.traffic_response = None
        if self.aligned_public:
            # ：深圳同源同区校准基准（深圳 Open-Meteo 光伏/气温 + 深圳工商业分时电价 + 深圳 ST-EVCDP 到站车队）
            self.day = load_day(data_dir, "day.csv")
            hrs = np.arange(STEPS_PER_DAY) * 0.25
            sz_buy = np.where((hrs < 8.0), 0.34, np.where(((hrs >= 10.0) & (hrs < 12.0)) | ((hrs >= 14.0) & (hrs < 19.0)), 1.12, 0.68))
            self.day.price_buy = sz_buy
            self.day.price_sell = 0.80 * sz_buy
            self.fleet = load_fleet(data_dir)
            if len(self.zone_buses) > 1:
                self.fleet = [
                    replace(ev, bus=self.zone_buses[i % len(self.zone_buses)])
                    for i, ev in enumerate(self.fleet)
                ]
        else:
            self.day = load_day(
                data_dir, "day_public.csv" if self.public else "day.csv"
            )
            if self.public:
                self.fleet = load_fleet(data_dir)
                if len(self.zone_buses) > 1:
                    self.fleet = [
                        replace(ev, bus=self.zone_buses[i % len(self.zone_buses)])
                        for i, ev in enumerate(self.fleet)
                    ]
            elif self.traffic_layer != "T0":
                t_req = TrafficRequest(
                    n_ev=n_ev,
                    seed=self.seed,
                    zone_buses=self.zone_buses,
                    price_buy=tuple(self.day.price_buy),
                    base_price_buy=tuple(self.day.price_buy),
                )
                self.traffic_response = generate_traffic_fleet(self.traffic_layer, t_req)
                self.fleet = self.traffic_response.fleet
            else:
                self.fleet = make_fleet(n_ev=n_ev, seed=self.seed)
                if len(self.zone_buses) > 1:
                    self.fleet = [
                        replace(ev, bus=self.zone_buses[i % len(self.zone_buses)])
                        for i, ev in enumerate(self.fleet)
                    ]
        self.n_ev = len(self.fleet)
        self.k = 0
        self.rng = np.random.RandomState(self.seed)
        self.states = []
        self.twins = []
        self.p_last = np.zeros(0)
        self.ledger = {}
        self.history = []
        self._cache_k = -1
        self._cache_boxes = None
        self._cache_agg = None
        self._cache_grid = (0.0, 0.0)
        self._cache_ctrl = (0.0, 0.0)
        # 并网可行区间只取决于当天的负荷/光伏，不取决于策略，按步缓存。
        self._grid_interval_cache = {}

    def reset(self, seed=None, soh=None, damage_pct=None):
        """重置一天；``soh``/``damage_pct`` 用于跨日保留老化状态（30 天闭环用）。

        返回初始 22 维观测。每辆车：初始化真实状态与 EKF 估计状态、
        注入电芯个体离散倍率（若开启）、由观测器给出到站 SOH 初估。
        """
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.states = []
        self.twins = []
        self.sessions = []
        self.soh_init_true = []
        self.soh_init_est = []
        het_rng = np.random.RandomState(self.seed + 7919)
        for i, ev in enumerate(self.fleet):
            session = None
            if self.soh_sessions:
                session = self.soh_sessions[i % len(self.soh_sessions)]
            ambient = float(self.day.temp_c[0]) if self.thermal else 25.0
            state, twin = initial_states(ev, self.rng, temp_c=ambient)
            if session is not None:
                # 会话给出到站真实 SOH；已有损伤计入诊断字段。
                state.h = float(session["true_soh"])
                state.damage_pct = max(0.0, (1.0 - state.h) * 100.0)
            elif soh is not None:
                state.h = float(soh[i])
                if damage_pct is not None:
                    state.damage_pct = float(damage_pct[i])
            # 电芯个体离散度注入：对数正态倍率（均值 1 无偏），对调度侧隐蔽
            if self.cell_heterogeneity:
                sig_k = self.aging_cv
                sig_r = 0.60 * sig_k
                sig_e = 0.50 * sig_k
                state.k_aging_mult = float(np.clip(
                    math.exp(-0.5 * sig_k ** 2 + het_rng.normal(0.0, sig_k)), 0.50, 2.20
                )) if sig_k > 0.0 else 1.0
                state.latent_mult = float(np.clip(
                    math.exp(-0.5 * sig_k ** 2 + het_rng.normal(0.0, sig_k)), 0.50, 2.20
                )) if sig_k > 0.0 else 1.0
                state.r_cell_mult = float(np.clip(
                    math.exp(-0.5 * sig_r ** 2 + het_rng.normal(0.0, sig_r)), 0.72, 1.50
                )) if sig_r > 0.0 else 1.0
                state.ea_temp_mult = float(np.clip(
                    math.exp(-0.5 * sig_e ** 2 + het_rng.normal(0.0, sig_e)), 0.75, 1.35
                )) if sig_e > 0.0 else 1.0
                state.aging_noise_cv = self.aging_proc_cv
                state.r0_eff = effective_resistances(
                    state.h, ambient, self.params, r_cell_mult=state.r_cell_mult
                )[0]
            h_init_est = self.soh_observer.initial(state.h, self.rng, session)
            twin.h_cap_hat = float(h_init_est)
            self.states.append(state)
            self.twins.append(twin)
            self.sessions.append(session)
            self.soh_init_true.append(state.h)
            self.soh_init_est.append(h_init_est)
        self.conformal_margin = float(self._base_conformal_margin)
        self._aci_calibrator = (
            AdaptiveConformalCalibrator(
                alpha_target=0.10, gamma_aci=0.06, window_len=48,
                init_q_hat=max(0.012, self._base_conformal_margin),
            )
            if self.adaptive_conformal else None
        )
        self.p_last = np.zeros(self.n_ev)
        self.p_phys_last = np.zeros(self.n_ev)
        self.h_est = list(self.soh_init_est)
        self._act_queue = [[0.0] * self.act_delay_steps for _ in range(self.n_ev)]
        self._obs_hist = [
            [(
                self.twins[i].z_hat,
                self.h_est[i],
                self.states[i].temp_c,
                self.states[i].t_core_c,
                self.twins[i].r0_hat,
                self.twins[i].v_rc_hat + self.twins[i].v_rc2_hat,
                self.twins[i].s_hys_hat * self.params.hys_max_v,
            )]
            for i in range(self.n_ev)
        ]
        self.k = 0
        self._prev_p_total = 0.0
        self._prev_phi = 0.0
        self._cache_k = -1
        self.history = []
        self._bess_e = 0.5 * self.bess_kwh
        self._ev_prev_4s_kw = 0.0
        self.ledger = {
            "energy_cost": 0.0,
            "aging_cost": 0.0,
            "reserve_revenue": 0.0,
            "reserve_clawback": 0.0,
            "violation_penalty": 0.0,
            "departure_penalty": 0.0,
            "shortfall_kwh": 0.0,
            "reward": 0.0,
        }
        return self._observation()

    def _present_mask(self, k: int):
        return np.array([is_present(ev, k) for ev in self.fleet])

    def _obs_snapshot(self, i: int):
        """返回考虑 BMS 量测延迟 ``obs_delay_steps`` 后控制器可见的车辆估计状态快照。"""
        if self.obs_delay_steps <= 0 or not self._obs_hist[i]:
            return (
                float(np.clip(self.twins[i].z_hat, 0.0, 1.0)),
                self.h_est[i],
                self.states[i].temp_c,
                self.states[i].t_core_c,
                self.twins[i].r0_hat,
                self.twins[i].v_rc_hat + self.twins[i].v_rc2_hat,
                self.twins[i].s_hys_hat * self.params.hys_max_v,
            )
        idx = max(0, len(self._obs_hist[i]) - 1 - self.obs_delay_steps)
        return self._obs_hist[i][idx]

    def _ctrl_h(self, i: int) -> float:
        """控制器使用的容量系数；恒效率盒固定为 1。"""
        if not self.health_envelope:
            return 1.0
        return float(self._obs_snapshot(i)[1]) if self.obs_delay_steps > 0 else self.h_est[i]

    def _flex_aging(self) -> AgingParams:
        return self.aging if self.aging_price == "binned" else self.aging_linear

    def _build_boxes_and_bounds(self, k: int, privileged: bool = False):
        """构建第 k 步的车队柔性盒、聚合结果与电网/控制可行区间。"""
        boxes = []
        total_delay = 0 if privileged else (self.obs_delay_steps + self.act_delay_steps)
        act_delay = 0 if privileged else self.act_delay_steps
        for i, ev in enumerate(self.fleet):
            if not is_present(ev, k):
                continue
            if privileged:
                st = self.states[i]
                z_ctrl = float(np.clip(st.z, 0.0, 1.0))
                h_obs = float(st.h)
                temp_obs = float(st.temp_c)
                t_core_obs = float(st.t_core_c)
                r0_obs = float(st.r0_eff)
                v_rc_obs = float(st.v_rc + st.v_rc2)
                v_hys_obs = float(st.s_hys * self.params.hys_max_v)
                p_prev_use = float(self.p_phys_last[i])
            else:
                z_ctrl, h_obs, temp_obs, t_core_obs, r0_obs, v_rc_obs, v_hys_obs = self._obs_snapshot(i)
                p_prev_use = float(self.p_last[i])
            h_ctrl = h_obs if self.health_envelope else 1.0
            p_max_eff = ev.p_max_kw
            if self.thermal:
                t_eff = t_core_obs if self.two_node_thermal else temp_obs
                p_max_eff *= temperature_power_limit(self.params, t_eff)
            p_chg_cap = None
            p_dis_cap = None
            c_deg_mult = 1.0
            if self.dynamic_ecm:
                p_chg_cap, p_dis_cap = voltage_power_limit(
                    z_ctrl, r0_obs, v_rc_obs, v_hys_obs, p_max_eff, self.params
                )
                c_deg_mult = max(0.80, r0_obs / max(1e-6, self.params.r0_ohm))
            boxes.append(
                flex_box(
                    ev,
                    z_hat=z_ctrl,
                    h_est=h_ctrl,
                    p_prev=p_prev_use,
                    k=k,
                    params=self.params,
                    aging=self._flex_aging(),
                    temp_c=float(self.day.temp_c[k]) if self.health_envelope else 25.0,
                    p_max_kw=p_max_eff,
                    soh_margin=0.0 if privileged else self.conformal_margin,
                    robust_tube=self.robust_tube,
                    tube_margin_kwh=self.tube_margin_kwh,
                    dynamic_tube=self.dynamic_tube,
                    tube_window_steps=self.tube_window_steps,
                    p_chg_max_kw=p_chg_cap,
                    p_dis_max_kw=p_dis_cap,
                    delay_steps=total_delay,
                    act_delay_steps=act_delay,
                    c_deg_mult=c_deg_mult,
                )
            )
        agg = aggregate(boxes)
        if k in self._grid_interval_cache:
            grid_lo, grid_hi = self._grid_interval_cache[k]
        else:
            if len(self.zone_buses) == 1:
                grid_lo, grid_hi = self.grid.feasible_interval(
                    load_mult=float(self.day.load_mult[k]),
                    pv_kw=float(self.day.pv_kw[k]),
                    lo=-250.0,
                    hi=300.0,
                    n=221,
                )
            else:
                intervals = [
                    self.grid.feasible_interval_at_bus(
                        bus - 1,
                        load_mult=float(self.day.load_mult[k]),
                        pv_kw=float(self.day.pv_kw[k]),
                        lo=-250.0,
                        hi=300.0,
                        n=221,
                    )
                    for bus in self.zone_buses
                ]
                grid_lo = max(x[0] for x in intervals)
                grid_hi = min(x[1] for x in intervals)
            self._grid_interval_cache[k] = (grid_lo, grid_hi)
        if not (np.isfinite(grid_lo) and np.isfinite(grid_hi)):
            raise DispatchConflict("电网在当前步没有可行功率区间")

        if agg.boxes:
            ctrl_lo = max(agg.lo_kw, grid_lo)
            ctrl_hi = min(agg.hi_kw, grid_hi)
            if ctrl_lo > ctrl_hi:
                raise DispatchConflict("车群与电网可行区间没有交集")
        else:
            ctrl_lo = ctrl_hi = 0.0
        return boxes, agg, grid_lo, grid_hi, ctrl_lo, ctrl_hi

    def _prepare(self, k: int):
        """计算当前步的柔性盒、聚合结果、并网区间和控制区间，并按步缓存。"""
        if self._cache_k == k:
            assert self._cache_boxes is not None and self._cache_agg is not None
            return (
                self._cache_boxes,
                self._cache_agg,
                self._cache_grid[0],
                self._cache_grid[1],
                self._cache_ctrl[0],
                self._cache_ctrl[1],
            )

        boxes, agg, grid_lo, grid_hi, ctrl_lo, ctrl_hi = self._build_boxes_and_bounds(k, privileged=False)
        self._cache_k = k
        self._cache_boxes = boxes
        self._cache_agg = agg
        self._cache_grid = (grid_lo, grid_hi)
        self._cache_ctrl = (ctrl_lo, ctrl_hi)
        return boxes, agg, grid_lo, grid_hi, ctrl_lo, ctrl_hi

    def _build_observation(self, k: int, agg, grid_lo: float, grid_hi: float,
                           ctrl_lo: float, ctrl_hi: float, privileged: bool = False):
        present = self._present_mask(k)
        n_present = int(present.sum())
        if n_present > 0:
            if privileged:
                z_vals = [float(np.clip(self.states[i].z, 0.0, 1.0)) for i in range(self.n_ev) if present[i]]
            else:
                z_vals = [self._obs_snapshot(i)[0] for i in range(self.n_ev) if present[i]]
            mean_soc = float(np.mean(z_vals))
            gaps = []
            e_now_sum = 0.0
            e_target_sum = 0.0
            cap_sum = 0.0
            for i in range(self.n_ev):
                if not present[i]:
                    continue
                if privileged:
                    z_obs = float(np.clip(self.states[i].z, 0.0, 1.0))
                    h_ctrl = float(self.states[i].h) if self.health_envelope else 1.0
                else:
                    z_obs = self._obs_snapshot(i)[0]
                    h_ctrl = self._ctrl_h(i)
                e_now = energy_kwh(self.fleet[i], z_obs, h_ctrl)
                e_target = target_energy_kwh(self.fleet[i], h_ctrl)
                gaps.append(e_target - e_now)
                e_now_sum += e_now
                e_target_sum += e_target
                cap_sum += self.fleet[i].e_nom_kwh * h_ctrl
            mean_gap = float(np.mean(gaps))
            max_gap = float(np.max(gaps))
            gap_total = float(np.sum([max(0.0, g) for g in gaps]))
        else:
            mean_soc = 0.0
            mean_gap = 0.0
            max_gap = 0.0
            e_now_sum = 0.0
            e_target_sum = 0.0
            cap_sum = 0.0
            gap_total = 0.0

        p_lo = [b.lo_kw for b in agg.boxes]
        obs = np.zeros(OBS_DIM)
        obs[ObsIndex.TIME_SIN] = np.sin(2.0 * np.pi * k / STEPS_PER_DAY)
        obs[ObsIndex.TIME_COS] = np.cos(2.0 * np.pi * k / STEPS_PER_DAY)
        obs[ObsIndex.PRICE] = float(np.clip(
            (self.day.price_buy[k] - 0.35) / 0.70, 0.0, 1.0))
        obs[ObsIndex.LOAD] = float(np.clip(
            (self.day.load_mult[k] - 0.40) / 0.20, 0.0, 1.0))
        obs[ObsIndex.PV] = float(self.day.pv_kw[k] / 80.0)
        obs[ObsIndex.TEMP] = float((self.day.temp_c[k] - 20.0) / 15.0)
        obs[ObsIndex.N_PRESENT] = n_present / self.n_ev
        obs[ObsIndex.MEAN_SOC] = mean_soc
        obs[ObsIndex.MEAN_GAP] = float(np.clip(mean_gap / 10.0, -1.0, 2.0))
        obs[ObsIndex.MAX_GAP] = float(np.clip(max_gap / 10.0, -1.0, 2.0))
        obs[ObsIndex.AGG_LO] = agg.lo_kw / 100.0
        obs[ObsIndex.AGG_HI] = agg.hi_kw / 100.0
        obs[ObsIndex.GRID_LO] = grid_lo / 100.0
        obs[ObsIndex.GRID_HI] = grid_hi / 100.0
        obs[ObsIndex.LO] = ctrl_lo / 100.0
        obs[ObsIndex.HI] = ctrl_hi / 100.0
        # 策略只看上一时刻 AGC，避免同期激活信号泄漏到申报里。
        obs[ObsIndex.AGC] = float(self.day.agc[k - 1]) if k > 0 else 0.0
        obs[ObsIndex.MARGINAL_PRICE] = marginal_price(agg, p_lo) / 0.20
        obs[ObsIndex.E_NOW] = e_now_sum / 500.0
        obs[ObsIndex.E_TARGET] = e_target_sum / 500.0
        obs[ObsIndex.CAP] = cap_sum / 1000.0
        obs[ObsIndex.GAP_TOTAL] = gap_total / 500.0
        return obs

    def _observation(self):
        if self.k >= STEPS_PER_DAY:
            return np.zeros(OBS_DIM)
        _, agg, grid_lo, grid_hi, ctrl_lo, ctrl_hi = self._prepare(self.k)
        return self._build_observation(
            self.k, agg, grid_lo, grid_hi, ctrl_lo, ctrl_hi, privileged=False
        )

    def privileged_observation(self):
        """特权慢老师专用：返回零延迟真实电化学状态观测（仅用于离线/OPD 蒸馏，严禁测试期调用）。"""
        if self.k >= STEPS_PER_DAY:
            return np.zeros(OBS_DIM)
        _, agg, grid_lo, grid_hi, ctrl_lo, ctrl_hi = self._build_boxes_and_bounds(
            self.k, privileged=True
        )
        return self._build_observation(
            self.k, agg, grid_lo, grid_hi, ctrl_lo, ctrl_hi, privileged=True
        )

    def _max_reserve_bw_kw(self, present=None):
        """返回 4 s 斜坡带宽约束的最大可申报备用 (kW)，None 表示不限。"""
        if not self.ramp_constrained_reserve:
            return None
        if present is None:
            present = self._present_mask(self.k)
        fleet_ramp_kw_per_s = float(sum(
            ev.ramp_kw_per_step for i, ev in enumerate(self.fleet) if present[i]
        )) / (DT_H * 3600.0)
        return fleet_ramp_kw_per_s * self.reg_window_s + self.bess_power_kw

    def fleet_max_reserve_bw_kw(self) -> float:
        """整队满员在调节窗口 ``reg_window_s`` 内可跟踪的斜坡+混储峰值备用带宽 (kW)。"""
        fleet_ramp_kw_per_s = float(sum(
            ev.ramp_kw_per_step for ev in self.fleet
        )) / (DT_H * 3600.0)
        return fleet_ramp_kw_per_s * self.reg_window_s + self.bess_power_kw

    def _departure_risk(self, boxes, k: int) -> bool:
        """离站目标进入爬坡临界区时返回 True，由安全层强制满充。"""
        for box in boxes:
            if not box.feasible or box.gap_kwh <= 0.1:
                continue
            ev = self.fleet[box.index]
            steps_needed = box.gap_kwh / (
                self.params.eta_c * max(ev.p_max_kw, 1e-9) * DT_H
            )
            if (ev.dep_step - k) <= steps_needed + 3.0:
                return True
        return False

    def _step_aging_params(self, z: float, temp_c: float) -> AgingParams:
        """启用 B3 时将常数日历项替换为状态依赖 Arrhenius 速率，否则返回原 AgingParams。"""
        if self.calendar_model is None:
            return self.aging
        a_cal = self.calendar_model.rate_pct_per_hour(z, temp_c)
        return replace(self.aging, a_low=a_cal, a_mid=a_cal, a_high=a_cal)

    def _estimated_damage(self, ev, p_ac, z_hat, z_next, h_est, k):
        """控制侧一步损伤估计，百分点。

        只使用估计 SOC、估计 SOH、下发功率和气温；吞吐按 SOC 窗口裁剪，
        与真值推进共用 ``damage_step``，不另写老化公式。
        """
        q_kwh = max(ev.e_nom_kwh * h_est, 1e-9)
        delta_e = dc_power(p_ac, self.params) * DT_H
        if delta_e > 0.0:
            delta_e = min(delta_e, max(0.0, (1.0 - z_hat) * q_kwh))
        else:
            delta_e = max(delta_e, -z_hat * q_kwh)
        temp_k = float(self.day.temp_c[k])
        z_mid = 0.5 * (z_hat + z_next)
        dmg, _ = damage_step(
            z_mid,
            delta_e,
            self._step_aging_params(z_mid, temp_k),
            DT_H,
            temp_k,
        )
        return dmg

    def step(self, action: Action):
        if self.k >= STEPS_PER_DAY:
            raise RuntimeError("episode 已结束")

        k = self.k
        boxes, agg, grid_lo, grid_hi, lo, hi = self._prepare(k)

        # --- 安全层第一刀：离站缺口未清时禁止净放电 ---
        gap_total = sum(max(0.0, b.gap_kwh) for b in boxes if b.feasible)
        if gap_total > 0.1 and hi >= 0.0:
            # 还有离站缺口时不主动放电；否则后期爬坡来不及补回。
            lo = max(lo, 0.0)

        present = self._present_mask(k)
        if self._departure_risk(boxes, k) and hi > lo:
            # 硬约束优先：临界车辆必须满充，本步不申报备用。
            base, up, dn = hi, 0.0, 0.0
        else:
            bw_cap = self._max_reserve_bw_kw(present)
            base, up, dn = project_action(
                action.base_kw, action.up_kw, action.dn_kw, lo, hi,
                max_up_kw=bw_cap,
                max_dn_kw=bw_cap,
            )

        # --- 备用激活：AGC 信号在 [0,1] 比例上调用已申报的备用容量 ---
        agc = float(self.day.agc[k])
        p_requested, up_used, dn_used = activate_reserve(base, up, dn, agc)

        p_list = allocate(p_requested, agg) if agg.boxes else []
        p_full = np.zeros(self.n_ev)
        for box, p in zip(agg.boxes, p_list):
            p_full[box.index] = p
        p_actual = float(np.sum(p_full))
        if agg.boxes and abs(p_actual - p_requested) > 1e-6:
            raise RuntimeError("逐车分配之和与请求功率不一致")

        aging_cost = 0.0
        p_ev = np.zeros(self.n_ev)
        delta_ev = np.zeros(self.n_ev)
        cdeg_ev = np.zeros(self.n_ev)
        for i, ev in enumerate(self.fleet):
            if not present[i]:
                self.p_last[i] = 0.0
                self.p_phys_last[i] = 0.0
                continue
            ambient = float(self.day.temp_c[k])
            if self.thermal and k == ev.arr_step:
                self.states[i].temp_c = ambient
                self.states[i].t_core_c = ambient
            p_cmd = float(p_full[i])
            if self.act_delay_steps > 0:
                self._act_queue[i].append(p_cmd)
                p_delayed = float(self._act_queue[i].pop(0))
                p_ac = float(np.clip(
                    p_delayed,
                    max(-ev.p_max_kw, self.p_phys_last[i] - ev.ramp_kw_per_step),
                    min(ev.p_max_kw, self.p_phys_last[i] + ev.ramp_kw_per_step),
                ))
            else:
                p_ac = p_cmd
            h_est_step = self.h_est[i]
            z_ctrl = float(np.clip(self.twins[i].z_hat, 0.0, 1.0))
            new_state, u_meas, p_dc_step, delta_e, _, c_deg = step_true(
                ev,
                self.states[i],
                p_ac,
                self.params,
                self._step_aging_params(self.states[i].z, self.states[i].temp_c if self.thermal else ambient),
                self.rng,
                temp_c=ambient,
                thermal=self.thermal,
                ambient_c=ambient,
                two_node_thermal=self.two_node_thermal,
                nonlinear_aging=self.nonlinear_aging,
                dynamic_ecm=self.dynamic_ecm,
                latent_aging=self.latent_aging,
            )
            self.states[i] = new_state
            # --- 车端估计链：EKF/Dual-EKF → SOH 推进 → 在线观测器钩子 ---
            # EKF 只用步首 SOH 快照；步末真值不进入估计器。
            if self.dual_ekf:
                t_est = new_state.t_core_c if self.two_node_thermal else new_state.temp_c
                self.twins[i] = dual_ekf_step(
                    ev, self.twins[i], p_ac, h_est_step, u_meas, self.params,
                    t_core_est=t_est if self.thermal else 25.0,
                )
            else:
                self.twins[i] = ekf_step(
                    ev, self.twins[i], p_ac, h_est_step, u_meas, self.params
                )
            z_next = float(np.clip(self.twins[i].z_hat, 0.0, 1.0))
            h_prop = self.soh_observer.propagate(
                h_est_step,
                self._estimated_damage(ev, p_ac, z_ctrl, z_next, h_est_step, k),
                self.rng,
            )
            if self.dual_ekf:
                h_prop = float(np.clip(0.85 * h_prop + 0.15 * self.twins[i].h_cap_hat, 0.50, 1.0))
                if self._aci_calibrator is not None:
                    self._aci_calibrator.update(self.twins[i].h_cap_hat, h_prop)
            h_prop = self.soh_observer.update_online(
                i, h_prop, p_dc_step, u_meas, z_next, self.twins[i].v_rc_hat, self.params
            )
            self.h_est[i] = h_prop
            self._obs_hist[i].append((
                z_next,
                self.h_est[i],
                new_state.temp_c,
                new_state.t_core_c,
                self.twins[i].r0_hat,
                self.twins[i].v_rc_hat + self.twins[i].v_rc2_hat,
                self.twins[i].s_hys_hat * self.params.hys_max_v,
            ))
            self.p_last[i] = p_cmd
            self.p_phys_last[i] = p_ac
            p_ev[i] = p_ac
            delta_ev[i] = delta_e
            cdeg_ev[i] = c_deg
            aging_cost += c_deg * abs(delta_e)
        if self._aci_calibrator is not None:
            self.conformal_margin = max(self._base_conformal_margin, float(self._aci_calibrator.q_hat))
        p_grid_actual = float(np.sum(p_ev))
        if self.act_delay_steps == 0 and abs(p_actual - p_grid_actual) > 1e-9:
            raise RuntimeError("实发功率与逐车功率之和不一致")

        price_buy = float(self.day.price_buy[k])
        if self.endogenous_price:
            price_buy = float(endogenous_price_rebound(np.array([price_buy]), np.array([p_grid_actual]))[0])
        price_sell = float(self.day.price_sell[k])
        energy_cost = (
            price_buy * max(p_grid_actual, 0.0) * DT_H
            - price_sell * max(-p_grid_actual, 0.0) * DT_H
        )
        reserve_revenue = float(
            self.day.reserve_price[k] * (up + dn) * DT_H
        )

        # --- 可选：4 s PJM RegD 实测波形重放 + 绩效得分经济清算 ---
        # 绩效分 < 阈值时备用收入被倒扣（clawback），防止盲目虚报备用。
        perf_score = 1.0
        reserve_clawback = 0.0
        if self.agc_perf_settlement and (up + dn) > 1e-6:
            n_sub = int(round(900.0 / 4.0))
            if self.agc_4s_signal is not None:
                sl = slice(k * n_sub, (k + 1) * n_sub)
                agc_4s = np.asarray(self.agc_4s_signal[sl], dtype=float)
                if len(agc_4s) < n_sub:
                    agc_4s = np.pad(agc_4s, (0, n_sub - len(agc_4s)), mode="edge")
            else:
                from .agc import make_agc_signal
                agc_4s = make_agc_signal(n_sub, dt_s=4.0, seed=self.seed + k)
            fleet_ramp_kw_per_s = float(sum(
                ev.ramp_kw_per_step for i, ev in enumerate(self.fleet) if present[i]
            )) / (DT_H * 3600.0)
            # ：15 min 调度步内车队有足够时间（900 s × 爬坡率）到达新的
            # 基础功率，因此每个调度步的 4 s 跟踪都以当步 base 为起点。
            # 跨步累积 ev_prev 会把上一步的跟踪滞后带进来，产生虚假误差。
            ev_prev = float(base)
            sc, self._ev_prev_4s_kw, self._bess_e = step_4s_agc_replay(
                base, up, dn, agc_4s,
                ev_prev_kw=ev_prev,
                ramp_kw_per_s=fleet_ramp_kw_per_s,
                bess_power_kw=self.bess_power_kw,
                bess_kwh=self.bess_kwh,
                bess_e=self._bess_e,
                dt_s=4.0,
            )
            perf_score = sc["perf_score"]
            reserve_raw = reserve_revenue
            if perf_score >= self.perf_threshold:
                reserve_revenue = reserve_raw * perf_score
            else:
                reserve_clawback = self.clawback_mult * (self.perf_threshold - perf_score) * reserve_raw
                reserve_revenue = -reserve_clawback
        else:
            self._ev_prev_4s_kw = float(p_grid_actual)

        p_by_bus = {bus - 1: 0.0 for bus in self.zone_buses}
        for i, ev in enumerate(self.fleet):
            if present[i]:
                p_by_bus[ev.bus - 1] += float(p_ev[i])
        grid_res = self.grid.solve_multi(
            p_by_bus=p_by_bus,
            load_mult=float(self.day.load_mult[k]),
            pv_kw=float(self.day.pv_kw[k]),
            volt_var=self.volt_var,
        )
        violation = (
            max(0.0, self.grid.v_min - grid_res.v_min)
            + max(0.0, grid_res.v_max - self.grid.v_max)
            + max(0.0, grid_res.max_loading - 1.0)
        )
        violation_penalty = 1e5 * violation

        # --- 离站考核：在 dep_step 前一步结算能量缺口，100 元/kWh 重罚 ---
        departure_penalty = 0.0
        shortfall_kwh = 0.0
        for i, ev in enumerate(self.fleet):
            if ev.dep_step != k + 1:
                continue
            short = target_energy_kwh(ev, self.states[i].h) - energy_kwh(
                ev, self.states[i].z, self.states[i].h
            )
            if short > 0.0:
                shortfall_kwh += short
                departure_penalty += 100.0 * short

        # 单步真实收益 = -(购电 + 老化 + 越限罚款 + 离站罚款 - 备用收入)
        # 这是唯一进入账本的经济口径，所有算法横向对比都基于它。
        reward = -(
            energy_cost
            + aging_cost
            + violation_penalty
            + departure_penalty
            - reserve_revenue
        )

        self.ledger["energy_cost"] += energy_cost
        self.ledger["aging_cost"] += aging_cost
        self.ledger["reserve_revenue"] += reserve_revenue
        self.ledger["reserve_clawback"] += reserve_clawback
        self.ledger["violation_penalty"] += violation_penalty
        self.ledger["departure_penalty"] += departure_penalty
        self.ledger["shortfall_kwh"] += shortfall_kwh
        self.ledger["reward"] += reward

        present_idx = [i for i in range(self.n_ev) if present[i]]
        # 可选训练势能奖励塑形（PBRS + 功率平滑 + 热预降额缓冲）：
        # 绝不污染 self.ledger["reward"] 与 info["true_reward"]，保证评测完全同口径。
        step_reward = reward
        if self.reward_shaping:
            # 1) PBRS 势能：Phi(s) = -0.35 * 剩余在站能量缺口 (kWh)
            rem_gap = 0.0
            for i, ev in enumerate(self.fleet):
                if is_present(ev, k + 1):
                    rem_gap += max(
                        0.0,
                        target_energy_kwh(ev, self.h_est[i])
                        - energy_kwh(ev, float(np.clip(self.twins[i].z_hat, 0.0, 1.0)), self.h_est[i]),
                    )
            phi_next = -0.35 * rem_gap
            pbrs = 0.99 * phi_next - self._prev_phi
            self._prev_phi = phi_next
            # 2) 轻微配电网净负荷爬坡平滑项
            ramp_pen = 0.0005 * abs(p_grid_actual - self._prev_p_total)
            self._prev_p_total = p_grid_actual
            # 3) 热安全软缓冲（逼近 38 °C 时温和扣分）
            therm_pen = 0.0
            if self.thermal and present_idx:
                max_t_now = max(self.states[i].temp_c for i in present_idx)
                if max_t_now > 38.0:
                    therm_pen = 0.5 * (max_t_now - 38.0)
            step_reward = reward + pbrs - ramp_pen - therm_pen

        if present_idx:
            mean_soc = float(np.mean([self.twins[i].z_hat for i in present_idx]))
            mean_soh = float(np.mean([self.states[i].h for i in present_idx]))
            mean_soh_est = float(np.mean([self.h_est[i] for i in present_idx]))
            mean_temp = float(np.mean([self.states[i].temp_c for i in present_idx]))
            max_temp = float(np.max([self.states[i].temp_c for i in present_idx]))
            mean_t_core = float(np.mean([self.states[i].t_core_c for i in present_idx]))
            mean_r0_true = float(np.mean([self.states[i].r0_eff for i in present_idx]))
            mean_r0_hat = float(np.mean([self.twins[i].r0_hat for i in present_idx]))
            mean_latent_dmg = float(np.mean([self.states[i].latent_dmg_pct for i in present_idx]))
            mean_sei_rel = float(np.mean([self.states[i].sei_rel for i in present_idx]))
            derate_min = float(min(
                temperature_power_limit(self.params, self.states[i].temp_c)
                for i in present_idx
            ))
        else:
            # 无车时段用 NaN，绘图时断线，避免被误读成 SOC 掉到 0。
            mean_soc = float("nan")
            mean_soh = float("nan")
            mean_soh_est = float("nan")
            mean_temp = float("nan")
            max_temp = float("nan")
            mean_t_core = float("nan")
            mean_r0_true = float("nan")
            mean_r0_hat = float("nan")
            mean_latent_dmg = float("nan")
            mean_sei_rel = float("nan")
            derate_min = float("nan")

        info = {
            "step": k,
            "p_requested_kw": p_requested,
            "p_total_kw": p_grid_actual,
            "delay_imbalance_kw": p_grid_actual - p_requested,
            "p_ev_kw": p_ev.tolist(),
            "delta_e_kwh": delta_ev.tolist(),
            "c_deg": cdeg_ev.tolist(),
            "base_kw": base,
            "up_kw": up,
            "dn_kw": dn,
            "up_used_kw": up_used,
            "dn_used_kw": dn_used,
            "price_buy": price_buy,
            "energy_cost": energy_cost,
            "aging_cost": aging_cost,
            "reserve_revenue": reserve_revenue,
            "reserve_clawback": reserve_clawback,
            "perf_score": perf_score,
            "violation_penalty": violation_penalty,
            "departure_penalty": departure_penalty,
            "v_min": grid_res.v_min,
            "v_max": grid_res.v_max,
            "max_loading": grid_res.max_loading,
            "n_present": int(present.sum()),
            "mean_soc": mean_soc,
            "mean_soh": mean_soh,
            "mean_soh_est": mean_soh_est,
            "mean_temp": mean_temp,
            "max_temp": max_temp,
            "mean_t_core": mean_t_core,
            "mean_r0_true": mean_r0_true,
            "mean_r0_hat": mean_r0_hat,
            "mean_latent_dmg_pct": mean_latent_dmg,
            "mean_sei_rel": mean_sei_rel,
            "mean_k_aging_mult": float(np.mean([self.states[i].k_aging_mult for i in present_idx])) if present_idx else float("nan"),
            "dyn_conformal_margin": float(self.conformal_margin),
            "derate_min": derate_min,
            "shortfall_kwh": shortfall_kwh,
            "true_reward": reward,
            "reward": step_reward,
        }
        self.history.append(info)

        self.k += 1
        done = self.k >= STEPS_PER_DAY
        obs = self._observation()
        return obs, step_reward, done, info
