"""P2 柔性计算问题定义子包（纯定义与契约，零求解器依赖）。"""

from .flex_contracts import (
    AggregatedFlex,
    DayAheadEnvelope,
    EVFlexBox,
    FlexBox,
    InfeasibleFlexibilityError,
    ServiceFlexBox,
)
from .flex_definition import (
    FlexSpec,
    compute_conformal_safe_soh,
    compute_health_thermal_derating_factors,
    is_ev_present,
)

__all__ = [
    "InfeasibleFlexibilityError",
    "EVFlexBox",
    "FlexBox",
    "AggregatedFlex",
    "ServiceFlexBox",
    "DayAheadEnvelope",
    "FlexSpec",
    "is_ev_present",
    "compute_conformal_safe_soh",
    "compute_health_thermal_derating_factors",
]
