"""P1 电池数字孪生问题定义子包（纯定义，零求解器依赖）。

模块划分：
- battery_spec: 电化学、热、老化参数规格（全部字段附三类溯源标注）与保真度档位；
- battery_contracts: 三大核心数据契约 BatteryStateTrue / BatteryMeasurement / BatteryStateSohEstimate；
- electro_thermal_dynamics: 单一物理来源的 1RC / 2RC+迟滞、单/双节点热推进（逐车与聚合双档位）；
- cycle_and_calendar_aging: XJTU 分箱循环老化、非线性应力、析锂潜伏池与 Stanford Arrhenius 日历老化；
- sensor_measurement_model: 外部可观测量测模型（噪声、偏置、通信延迟与丢包）；
- battery_calibration_loader: 实测拟合 JSON、会话表与 387 芯多实验室目录的校验加载门禁。
"""

from .battery_calibration_loader import (
    HI_FEATURE_NAMES,
    NATURE2024_NOMINAL_AH,
    inspect_nature2024_387_inventory,
    load_nature2024_cells,
    load_pinn_soh_sessions,
    load_sequence_soh_sessions,
    load_stanford_calendar_aging_fit,
    load_xjtu_cycle_aging_fit,
    split_cells_stratified,
)
from .battery_contracts import (
    FORBIDDEN_HIDDEN_MEASUREMENT_FIELDS,
    BatteryMeasurement,
    BatteryStateSohEstimate,
    BatteryStateTrue,
    BatteryStepResult,
)
from .battery_spec import (
    DEFAULT_ZONE_BUS,
    BatteryAgingSpec,
    BatteryElectricalSpec,
    BatteryFidelityConfig,
    BatteryThermalSpec,
    EVBatteryUnitSpec,
    make_default_ev_fleet,
)
from .cycle_and_calendar_aging import (
    CalendarAgingLaw,
    apply_latent_plating_delay_pool,
    classify_soc_aging_bin,
    compute_aggregate_cycle_and_calendar_aging,
    compute_aggregate_marginal_degradation_price,
    compute_binned_aging_rate,
    compute_cycle_damage_step,
    marginal_degradation_price_cny_kwh,
)
from .electro_thermal_dynamics import (
    ac_to_dc_power_kw,
    ac_to_dc_power_kw_array,
    compute_effective_resistances,
    compute_rc1_decay,
    compute_rc2_decay,
    compute_stored_energy_kwh,
    compute_target_energy_kwh,
    compute_temperature_derate_factor,
    compute_voltage_power_limits,
    create_initial_aggregate_battery_state_true,
    create_initial_battery_state_true,
    dc_power_to_pack_current_a,
    predict_ecm_1rc,
    predict_ecm_2rc_hysteresis,
    step_battery_true_aggregate,
    step_battery_true_per_ev,
    step_thermal_core_surface_2node,
    step_thermal_lumped_1node,
)
from .sensor_measurement_model import (
    BatterySensorChannel,
    MeasurementNoiseSpec,
    observe_single_battery_measurement,
)

__all__ = [
    "DEFAULT_ZONE_BUS",
    "BatteryElectricalSpec",
    "BatteryThermalSpec",
    "BatteryAgingSpec",
    "BatteryFidelityConfig",
    "EVBatteryUnitSpec",
    "make_default_ev_fleet",
    "FORBIDDEN_HIDDEN_MEASUREMENT_FIELDS",
    "BatteryStateTrue",
    "BatteryMeasurement",
    "BatteryStateSohEstimate",
    "BatteryStepResult",
    "CalendarAgingLaw",
    "classify_soc_aging_bin",
    "compute_binned_aging_rate",
    "marginal_degradation_price_cny_kwh",
    "compute_cycle_damage_step",
    "apply_latent_plating_delay_pool",
    "compute_aggregate_marginal_degradation_price",
    "compute_aggregate_cycle_and_calendar_aging",
    "compute_rc1_decay",
    "compute_rc2_decay",
    "compute_effective_resistances",
    "compute_voltage_power_limits",
    "compute_temperature_derate_factor",
    "ac_to_dc_power_kw",
    "ac_to_dc_power_kw_array",
    "dc_power_to_pack_current_a",
    "predict_ecm_1rc",
    "predict_ecm_2rc_hysteresis",
    "step_thermal_lumped_1node",
    "step_thermal_core_surface_2node",
    "create_initial_battery_state_true",
    "create_initial_aggregate_battery_state_true",
    "step_battery_true_per_ev",
    "step_battery_true_aggregate",
    "compute_stored_energy_kwh",
    "compute_target_energy_kwh",
    "MeasurementNoiseSpec",
    "BatterySensorChannel",
    "observe_single_battery_measurement",
    "load_xjtu_cycle_aging_fit",
    "load_stanford_calendar_aging_fit",
    "load_pinn_soh_sessions",
    "load_sequence_soh_sessions",
    "inspect_nature2024_387_inventory",
]
