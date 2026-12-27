"""RGB difference baseline change detector and raw change score output.

This module provides the mandatory, dependency-light RGB fallback detector.
Scores produced here are uncalibrated raw change scores (0.0 to 1.0) and must
never be presented as calibrated probabilities or confidence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from ml.config import ThresholdAndCalibrationConfig
from ml.provenance import (
    InferenceProvenance,
    ThresholdSelectionSource,
    build_inference_provenance,
)

RGBScorer = Literal["rgb_diff_baseline", "rgb_signed_5x5"]
RGBPixel = Sequence[int | float]
RGBGrid = Sequence[Sequence[RGBPixel]]
BoolMask = Sequence[Sequence[bool]]

# Maximum Euclidean distance between two 8-bit RGB triples: sqrt(3 * 255^2).
_MAX_RGB_EUCLIDEAN = math.sqrt(3.0 * (255.0**2))


class RGBDiffResult(BaseModel):
    """Structured output for an uncalibrated RGB difference run."""

    model_name: RGBScorer = "rgb_diff_baseline"
    score_type: Literal["raw_change_score"] = "raw_change_score"
    confidence_available: Literal[False] = False
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    decision_threshold: float = Field(ge=0.0, le=1.0)
    score_map: list[list[float]]
    binary_mask: list[list[bool]]
    raw_change_score: float = Field(ge=0.0, le=1.0)
    max_change_score: float = Field(ge=0.0, le=1.0)
    changed_pixel_count: int = Field(ge=0)
    valid_pixel_count: int = Field(ge=0)
    changed_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    provenance: InferenceProvenance | None = None


def _validate_grid_dimensions(grid: RGBGrid, label: str) -> tuple[int, int]:
    if not grid:
        raise ValueError(f"{label} image must not be empty")
    height = len(grid)
    width = len(grid[0])
    if width == 0:
        raise ValueError(f"{label} image rows must not be empty")
    for row_idx, row in enumerate(grid):
        if len(row) != width:
            raise ValueError(
                f"{label} image row {row_idx} has width {len(row)}, expected {width}"
            )
    return width, height


def _normalize_channel_pair(
    before_pixel: RGBPixel,
    after_pixel: RGBPixel,
    row_idx: int,
    col_idx: int,
) -> float:
    if len(before_pixel) < 3 or len(after_pixel) < 3:
        raise ValueError(
            f"Pixel ({row_idx}, {col_idx}) must have at least 3 RGB channels"
        )
    dr = float(after_pixel[0]) - float(before_pixel[0])
    dg = float(after_pixel[1]) - float(before_pixel[1])
    db = float(after_pixel[2]) - float(before_pixel[2])
    dist = math.sqrt((dr * dr) + (dg * dg) + (db * db))
    score = dist / _MAX_RGB_EUCLIDEAN
    return min(1.0, max(0.0, score))


def _signed_window_score(
    before: RGBGrid, after: RGBGrid, valid: BoolMask | None, y: int, x: int
) -> float:
    """Average signed deltas over the valid part of a centred 5x5 window."""
    if valid is not None and not valid[y][x]:
        return 0.0
    sums = [0.0, 0.0, 0.0]
    count = 0
    for row in range(max(0, y - 2), min(len(before), y + 3)):
        for col in range(max(0, x - 2), min(len(before[0]), x + 3)):
            if valid is not None and not valid[row][col]:
                continue
            a, b = before[row][col], after[row][col]
            if len(a) < 3 or len(b) < 3:
                raise ValueError(f"Pixel ({row}, {col}) must have at least 3 RGB channels")
            for channel in range(3):
                sums[channel] += float(b[channel]) - float(a[channel])
            count += 1
    # The centre itself is valid, so count is always positive.
    return min(1.0, math.sqrt(sum((v / count) ** 2 for v in sums)) / _MAX_RGB_EUCLIDEAN)


def compute_rgb_diff(
    before: RGBGrid,
    after: RGBGrid,
    *,
    scorer: RGBScorer = "rgb_diff_baseline",
    decision_threshold: float = 0.5,
    valid_mask: BoolMask | None = None,
    model_version: str | None = None,
    threshold_selected_on: ThresholdSelectionSource = "baseline_heuristic",
    threshold_selection_criterion: str | None = None,
    threshold_reference_split: str | None = None,
    calibration_config: ThresholdAndCalibrationConfig | None = None,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    evidence_version: int | None = None,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
) -> RGBDiffResult:
    """Compute per-pixel normalized RGB difference and summary raw change score.

    Parameters
    ----------
    before:
        2D grid (height x width) of RGB pixels in ``[0, 255]`` for the earlier date.
    after:
        2D grid (height x width) of RGB pixels in ``[0, 255]`` for the later date.
    scorer:
        Opt into rgb_signed_5x5 to average signed changes before measuring magnitude.
    decision_threshold:
        Raw change score threshold in ``[0.0, 1.0]`` used to build ``binary_mask``.
    valid_mask:
        Optional 2D boolean grid matching ``before``/``after``. When provided,
        only ``True`` pixels contribute to ``raw_change_score``, ``max_change_score``,
        ``changed_pixel_count``, and ``changed_fraction``.
    """
    if scorer not in ("rgb_diff_baseline", "rgb_signed_5x5"):
        raise ValueError(f"Unknown RGB scorer: {scorer}")
    if not (0.0 <= decision_threshold <= 1.0):
        raise ValueError(
            f"decision_threshold must be between 0.0 and 1.0, got {decision_threshold}"
        )

    before_w, before_h = _validate_grid_dimensions(before, "before")
    after_w, after_h = _validate_grid_dimensions(after, "after")
    if (before_w, before_h) != (after_w, after_h):
        raise ValueError(
            f"Misaligned grids: before is {before_w}x{before_h}, "
            f"after is {after_w}x{after_h}"
        )

    if valid_mask is not None:
        if len(valid_mask) != before_h or any(len(r) != before_w for r in valid_mask):
            raise ValueError(
                f"valid_mask must match image dimensions {before_w}x{before_h}"
            )

    score_map: list[list[float]] = []
    binary_mask: list[list[bool]] = []
    total_valid_score = 0.0
    max_score = 0.0
    valid_count = 0
    changed_count = 0

    for y in range(before_h):
        score_row: list[float] = []
        mask_row: list[bool] = []
        for x in range(before_w):
            if scorer == "rgb_signed_5x5":
                score = _signed_window_score(before, after, valid_mask, y, x)
            else:
                score = _normalize_channel_pair(before[y][x], after[y][x], y, x)
            is_valid = True if valid_mask is None else bool(valid_mask[y][x])
            is_changed = is_valid and (score >= decision_threshold)
            score_row.append(round(score, 6))
            mask_row.append(is_changed)
            if is_valid:
                valid_count += 1
                total_valid_score += score
                if score > max_score:
                    max_score = score
                if is_changed:
                    changed_count += 1
        score_map.append(score_row)
        binary_mask.append(mask_row)

    if valid_count == 0:
        raw_score = 0.0
        max_out = 0.0
        changed_fraction: float | None = None
    else:
        raw_score = round(total_valid_score / valid_count, 6)
        max_out = round(max_score, 6)
        changed_fraction = round(changed_count / valid_count, 6)

    provenance = build_inference_provenance(
        model_name=scorer,
        model_version=model_version,
        decision_threshold=decision_threshold,
        threshold_selected_on=threshold_selected_on,
        threshold_selection_criterion=threshold_selection_criterion,
        threshold_reference_split=threshold_reference_split,
        calibration_config=calibration_config,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        evidence_version=evidence_version,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
    )

    return RGBDiffResult(
        model_name=scorer,
        width=before_w,
        height=before_h,
        decision_threshold=decision_threshold,
        score_map=score_map,
        binary_mask=binary_mask,
        raw_change_score=raw_score,
        max_change_score=max_out,
        changed_pixel_count=changed_count,
        valid_pixel_count=valid_count,
        changed_fraction=changed_fraction,
        provenance=provenance,
    )
