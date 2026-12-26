"""Machine learning configuration, dataset permissions, and calibration contracts."""

from ml.config import (
    ChangeMapGridContract,
    DatasetPermissionRecord,
    DatasetSplitConfig,
    MLConfig,
    ModelArchitectureConfig,
    ThresholdAndCalibrationConfig,
    default_ml_config,
    load_ml_config,
)
from ml.siamese_unet import (
    TORCH_AVAILABLE,
    BinaryChangeMetrics,
    EpochMetrics,
    PipelineResult,
    TrainingConfig,
    compute_binary_metrics,
    ensure_dataset_permitted,
    metrics_from_counts,
    run_training_pipeline,
)

__all__ = [
    "TORCH_AVAILABLE",
    "BinaryChangeMetrics",
    "ChangeMapGridContract",
    "DatasetPermissionRecord",
    "DatasetSplitConfig",
    "EpochMetrics",
    "MLConfig",
    "ModelArchitectureConfig",
    "PipelineResult",
    "ThresholdAndCalibrationConfig",
    "TrainingConfig",
    "compute_binary_metrics",
    "default_ml_config",
    "ensure_dataset_permitted",
    "load_ml_config",
    "metrics_from_counts",
    "run_training_pipeline",
]
