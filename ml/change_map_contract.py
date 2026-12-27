"""Change-map dimensions, scale contract, and unavailable-confidence flag.

This module publishes the Phase 1 ML handoff contract shared with Imagery
(Bavan) and Backend (Ithyaash). It aligns grid metadata with
``imagery/CONTRACT.md`` and ensures uncalibrated runs always declare
``confidence_available = False``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ml.provenance import (
    DEFAULT_UNAVAILABLE_REASON,
    InferenceProvenance,
    build_inference_provenance,
)

CONTRACT_VERSION = 1
DEFAULT_SCORE_RANGE: tuple[float, float] = (0.0, 1.0)
DEFAULT_DECISION_THRESHOLD = 0.5

# Canonical Phase 1 evaluation grid presets aligned with ROADMAP.md.
PHASE1_GRID_PRESETS: dict[str, dict[str, object]] = {
    "para_hotspot_xingu": {
        "crs": "EPSG:32722",
        "size": (512, 512),
        "pixel_size_m": 10.0,
    },
    "BR051": {
        "crs": "EPSG:32720",
        "size": (256, 256),
        "pixel_size_m": 10.0,
    },
}


class ChangeMapGrid(BaseModel):
    """Spatial grid dimensions and scale matching ``imagery/CONTRACT.md``."""

    crs: str = Field(min_length=1, description="WGS84 UTM EPSG string, e.g. EPSG:32722")
    size: tuple[int, int] = Field(description="[width, height] in pixels")
    pixel_size_m: float = Field(gt=0.0, description="Ground sample distance in metres")
    transform: tuple[float, float, float, float, float, float] | None = Field(
        default=None,
        description="Optional Rasterio affine [a, b, c, d, e, f] in projected metres",
    )

    @model_validator(mode="after")
    def _validate_size(self) -> ChangeMapGrid:
        width, height = self.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Grid size must be positive, got {self.size}")
        return self


class ChangeMapContract(BaseModel):
    """Published ML change-map handoff contract for Backend and Imagery."""

    contract_version: Literal[1] = CONTRACT_VERSION
    case_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    grid: ChangeMapGrid
    score_type: Literal["raw_change_score", "calibrated_probability"]
    confidence_available: bool
    confidence_reason: str | None = None
    decision_threshold: float = Field(ge=0.0, le=1.0)
    score_range: tuple[float, float] = DEFAULT_SCORE_RANGE
    provenance: InferenceProvenance | None = None

    @model_validator(mode="after")
    def _validate_confidence_flag(self) -> ChangeMapContract:
        low, high = self.score_range
        if low >= high:
            raise ValueError(f"score_range must satisfy min < max, got {self.score_range}")
        if not self.confidence_available:
            if self.score_type != "raw_change_score":
                raise ValueError(
                    "When confidence_available is False, score_type must be "
                    "'raw_change_score'"
                )
            if not self.confidence_reason or not self.confidence_reason.strip():
                raise ValueError(
                    "confidence_reason is required when confidence_available is False"
                )
        elif self.score_type != "calibrated_probability":
            raise ValueError(
                "When confidence_available is True, score_type must be "
                "'calibrated_probability'"
            )
        return self

    @property
    def display_mode(self) -> Literal["change_score_only", "change_score_and_confidence"]:
        """UI display mode implied by ``confidence_available``."""
        return (
            "change_score_and_confidence"
            if self.confidence_available
            else "change_score_only"
        )


def build_default_uncalibrated_contract(
    case_id: str,
    *,
    crs: str,
    size: tuple[int, int],
    pixel_size_m: float = 10.0,
    transform: tuple[float, float, float, float, float, float] | None = None,
    model_name: str = "rgb_diff_baseline",
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
    confidence_reason: str = DEFAULT_UNAVAILABLE_REASON,
    provenance: InferenceProvenance | None = None,
) -> ChangeMapContract:
    """Create a Phase 1 contract declaring unavailable calibrated confidence."""
    resolved_provenance = provenance or build_inference_provenance(
        model_name=model_name,
        decision_threshold=decision_threshold,
        score_type="raw_change_score",
        confidence_available=False,
        confidence_reason=confidence_reason,
    )
    return ChangeMapContract(
        case_id=case_id,
        model_name=model_name,
        grid=ChangeMapGrid(
            crs=crs,
            size=size,
            pixel_size_m=pixel_size_m,
            transform=transform,
        ),
        score_type="raw_change_score",
        confidence_available=False,
        confidence_reason=confidence_reason,
        decision_threshold=decision_threshold,
        provenance=resolved_provenance,
    )
