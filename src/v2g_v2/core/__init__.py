"""v2g_v2 基础核心层（零内部业务依赖）。

仅依赖 Python 标准库与 NumPy，提供路径定位、统一时间基、随机源、
物理单位常数、跨层通用 Protocol 以及训练实时进度与 CSV 历史记录工具。
"""

from .paths import DATA_DIR, RESULTS_DIR, repo_root, resolve_data_file, resolve_nature2024_dir
from .protocols import FlexSolver, Observer, Policy, Projection, ProjectionResult
from .rng import make_legacy_random_state, make_rng, split_seeds
from .timebase import (
    DT_1H_HOURS,
    DT_15MIN_HOURS,
    STEPS_PER_DAY_1H,
    STEPS_PER_DAY_15MIN,
    ClockTick,
    TimebaseSpec,
)
from .training_progress import EpochHistoryLogger, TrainingProgressMonitor, format_duration_mmss
from .units import (
    GAS_CONSTANT_J_PER_MOL_K,
    HOURS_PER_DAY,
    REF_TEMP_25C_K,
    SECONDS_PER_HOUR,
    SOH_FRAC_TO_PCT,
    SOH_PCT_TO_FRAC,
    WATTS_PER_KW,
    ZERO_CELSIUS_K,
    celsius_to_kelvin,
    kw_to_watts,
    soh_frac_to_pct,
    soh_pct_to_frac,
)

__all__ = [
    "DATA_DIR",
    "RESULTS_DIR",
    "repo_root",
    "resolve_data_file",
    "resolve_nature2024_dir",
    "Observer",
    "FlexSolver",
    "Policy",
    "Projection",
    "ProjectionResult",
    "make_legacy_random_state",
    "make_rng",
    "split_seeds",
    "DT_15MIN_HOURS",
    "STEPS_PER_DAY_15MIN",
    "DT_1H_HOURS",
    "STEPS_PER_DAY_1H",
    "ClockTick",
    "TimebaseSpec",
    "EpochHistoryLogger",
    "TrainingProgressMonitor",
    "format_duration_mmss",
    "GAS_CONSTANT_J_PER_MOL_K",
    "REF_TEMP_25C_K",
    "ZERO_CELSIUS_K",
    "SECONDS_PER_HOUR",
    "HOURS_PER_DAY",
    "WATTS_PER_KW",
    "SOH_PCT_TO_FRAC",
    "SOH_FRAC_TO_PCT",
    "celsius_to_kelvin",
    "kw_to_watts",
    "soh_pct_to_frac",
    "soh_frac_to_pct",
]
