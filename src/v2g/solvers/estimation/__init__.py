"""P1 状态与 SOH 估计求解器包：只依赖 v2g.core 与 v2g.problem.battery。"""

from .battery_observers import (
    AggregateFleetBatteryObserver,
    FieldPartialChargeObserver,
    TTAMambaHiSequenceObserver,
    DualEKFVoltageObserver,
    EKFVoltageObserver,
    OracleTruthObserver,
    OracleNoisyBiasedTruthObserver,
    WaveformR0VoltageObserver,
    PinnHiFeatureObserver,
    MambaHiSequenceObserver,
)
from .conformal_uncertainty import AdaptiveConformalCalibrator, OnlineHIExtractor, SplitConformalCalibrator
from .continual_tta_adapter import ContinualTTAMambaAdapter, ContinualTTAMultiModalAdapter
from .ev_field_features import (
    POINT_15_NAMES,
    FieldChargingSegment,
    extract_field_charging_segments,
    extract_segments_from_dataframe,
    summarize_field_telemetry_faults,
)
from .kalman_filters import (
    KalmanBeliefFilterParams,
    KalmanNoiseSpec,
    KalmanTwinState,
    ZEAKalmanBeliefFilter,
    dual_ekf_step,
    ekf_step,
    initial_kalman_twin_state,
)
from .multimodal_soh_models import (
    CausalMonotoneFilter,
    MultiModalMambaSohNet,
    MultiModalPhysicsPINN,
    PaperMultiModalResNet,
    compute_monotonicity_violation_rate,
    compute_multimodal_pinn_loss,
)
from .pinn_soh_estimator import PinnSohEstimator
from .sequence_soh_models import (
    MambaBlock,
    MambaGNet,
    MambaSohNet,
    SelectiveSSM,
    SeqCNN1D,
    SeqGRU,
    SeqGRULSTMEnsemble,
    SeqLSTM,
    SeqMLP,
    SeqTCN,
    SeqTransformer,
    build_sequence_input,
    compute_pg_mamba_physics_loss,
    load_mamba_checkpoint,
)
