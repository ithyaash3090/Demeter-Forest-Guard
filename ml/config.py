"""Pydantic ML configuration and dataset-permission schemas for Demeter - Forest Guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("default_config.json")

FOREST_CHANGE_LINKED_GROUPS = 25
FOREST_CHANGE_SPLIT_COUNTS = (232, 49, 53)


class DatasetPermissionRecord(BaseModel):
    """Audited license, attribution, and permitted-use record for a dataset."""

    dataset_id: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    license: str = Field(min_length=1)
    pinned_revision: str | None = None
    sha256: str | None = None
    permitted_for_training: bool
    permitted_for_evaluation: bool
    keep_separate_from_forest_change: bool = False
    requires_group_isolation: bool = False
    scope_limitation: str = Field(min_length=1)


class DatasetSplitConfig(BaseModel):
    """Dataset split specification enforcing linked-group and dataset isolation."""

    dataset_id: Literal["Forest-Change", "JL1-CD-Trees"]
    linked_groups: int = Field(ge=1)
    train_pairs: int = Field(ge=0)
    val_pairs: int = Field(ge=0)
    test_pairs: int = Field(ge=0)
    enforce_group_isolation: bool = True
    isolated_from_brazil_sites: bool = True

    @model_validator(mode="after")
    def validate_split_integrity(self) -> DatasetSplitConfig:
        if self.dataset_id == "Forest-Change":
            if not self.enforce_group_isolation:
                raise ValueError("Forest-Change requires enforce_group_isolation=True")
            if self.linked_groups != FOREST_CHANGE_LINKED_GROUPS:
                raise ValueError(
                    f"Forest-Change must preserve all {FOREST_CHANGE_LINKED_GROUPS} linked groups"
                )
            counts = (self.train_pairs, self.val_pairs, self.test_pairs)
            if counts != FOREST_CHANGE_SPLIT_COUNTS:
                raise ValueError(
                    f"Forest-Change splits must be {FOREST_CHANGE_SPLIT_COUNTS}, got {counts}"
                )
        if not self.isolated_from_brazil_sites:
            raise ValueError("Benchmark splits must remain isolated from Brazilian triage sites")
        return self


class ChangeMapGridContract(BaseModel):
    """Shared spatial dimensions and scale contract for ML change-score maps."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pixel_size_m: float = Field(gt=0.0)
    crs_family: str = Field(min_length=1)
    nodata_value: float | None = None


class ThresholdAndCalibrationConfig(BaseModel):
    """Thresholding and calibration settings with uncalibrated-score guardrails."""

    score_type: Literal["raw_change_score", "calibrated_probability"] = "raw_change_score"
    decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    threshold_selected_on: Literal["validation_only", "baseline_heuristic"] = "baseline_heuristic"
    calibration_method: Literal["none", "platt", "isotonic", "temperature"] = "none"
    calibration_fitted_on: Literal["none", "validation_only"] = "none"
    confidence_available: bool = False

    @model_validator(mode="after")
    def validate_calibration_guardrails(self) -> ThresholdAndCalibrationConfig:
        if self.confidence_available:
            if self.calibration_method == "none":
                raise ValueError("confidence_available=True requires a calibration_method")
            if self.calibration_fitted_on != "validation_only":
                raise ValueError(
                    "Calibrated confidence must be fitted on validation_only data"
                )
            if self.score_type != "calibrated_probability":
                raise ValueError(
                    "confidence_available=True requires score_type='calibrated_probability'"
                )
        else:
            if self.score_type != "raw_change_score":
                raise ValueError(
                    "Uncalibrated runs must report score_type='raw_change_score'"
                )
        return self


class ModelArchitectureConfig(BaseModel):
    """Model selection and mandatory RGB fallback configuration."""

    primary_model: Literal["rgb_diff_baseline", "siamese_unet_resnet34"] = "rgb_diff_baseline"
    encoder: str = Field(default="resnet34", min_length=1)
    shared_weights: bool = True
    input_channels: int = Field(default=3, ge=1)
    rgb_fallback_enabled: bool = True

    @field_validator("rgb_fallback_enabled")
    @classmethod
    def require_rgb_fallback(cls, value: bool) -> bool:
        if not value:
            raise ValueError("rgb_fallback_enabled must remain True")
        return value


class MLConfig(BaseModel):
    """Top-level ML pipeline configuration schema for Demeter - Forest Guard."""

    schema_version: str = Field(default="1.0.0", min_length=1)
    dataset_permissions: list[DatasetPermissionRecord] = Field(min_length=1)
    primary_split: DatasetSplitConfig
    auxiliary_datasets: list[str] = Field(default_factory=list)
    change_map: ChangeMapGridContract
    model: ModelArchitectureConfig
    calibration: ThresholdAndCalibrationConfig

    @model_validator(mode="after")
    def validate_dataset_separation(self) -> MLConfig:
        by_id = {record.dataset_id: record for record in self.dataset_permissions}
        if self.primary_split.dataset_id not in by_id:
            raise ValueError(
                f"Primary split dataset '{self.primary_split.dataset_id}' missing from dataset_permissions"
            )
        if "JL1-CD-Trees" in by_id:
            jl1 = by_id["JL1-CD-Trees"]
            if not jl1.keep_separate_from_forest_change:
                raise ValueError("JL1-CD-Trees must have keep_separate_from_forest_change=True")
        return self


def default_ml_config() -> MLConfig:
    """Load and validate the repository default ML configuration."""
    return load_ml_config(DEFAULT_CONFIG_PATH)


def load_ml_config(path: Path | str = DEFAULT_CONFIG_PATH) -> MLConfig:
    """Load an MLConfig JSON file and validate all schema guardrails."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return MLConfig.model_validate(payload)
