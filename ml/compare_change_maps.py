"""Side-by-side change-score map generation for Siamese U-Net and RGB difference.

This module implements Phase 2 Task 3 (Multi-Date Inspection) for ML:
generating aligned raw change-score maps from both the PyTorch Siamese U-Net
(shared ResNet-34 encoder) and the mandatory RGB difference baseline so an
officer or downstream evaluator can inspect them side by side across dates.

All outputs enforce the uncalibrated-score guardrail:
``score_type="raw_change_score"`` and ``confidence_available=False``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ml.change_map_contract import DEFAULT_UNAVAILABLE_REASON, ChangeMapGrid
from ml.config import ThresholdAndCalibrationConfig
from ml.provenance import (
    MODEL_VERSIONS,
    InferenceProvenance,
    ThresholdSelectionSource,
    build_inference_provenance,
)
from ml.rgb_diff import BoolMask, RGBDiffResult, RGBGrid, compute_rgb_diff
from ml.siamese_unet import (
    TORCH_AVAILABLE,
    TORCHVISION_AVAILABLE,
    _require_torch,
    _safe_div,
    resolve_device,
)

if TORCH_AVAILABLE:
    import torch

    from ml.siamese_unet import SiameseUNetResNet34


class ChangeMapSummary(BaseModel):
    """Unified raw change-score map and summary stats for one model."""

    model_name: Literal["rgb_diff_baseline", "siamese_unet_resnet34"]
    score_type: Literal["raw_change_score"] = "raw_change_score"
    confidence_available: Literal[False] = False
    confidence_reason: str = DEFAULT_UNAVAILABLE_REASON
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

    @classmethod
    def from_rgb_diff(
        cls,
        result: RGBDiffResult,
        *,
        provenance: InferenceProvenance | None = None,
    ) -> ChangeMapSummary:
        """Adapt an :class:`RGBDiffResult` into a unified summary."""
        return cls(
            model_name=result.model_name,
            width=result.width,
            height=result.height,
            decision_threshold=result.decision_threshold,
            score_map=result.score_map,
            binary_mask=result.binary_mask,
            raw_change_score=result.raw_change_score,
            max_change_score=result.max_change_score,
            changed_pixel_count=result.changed_pixel_count,
            valid_pixel_count=result.valid_pixel_count,
            changed_fraction=result.changed_fraction,
            provenance=provenance or result.provenance,
        )


class SideBySideAgreement(BaseModel):
    """Pixel-level agreement between RGB difference and Siamese U-Net."""

    valid_pixel_count: int = Field(ge=0)
    both_changed_count: int = Field(ge=0)
    rgb_only_changed_count: int = Field(ge=0)
    siamese_only_changed_count: int = Field(ge=0)
    both_unchanged_count: int = Field(ge=0)
    mask_iou: float = Field(ge=0.0, le=1.0)
    mask_agreement_rate: float = Field(ge=0.0, le=1.0)
    mean_abs_score_diff: float = Field(ge=0.0, le=1.0)
    max_abs_score_diff: float = Field(ge=0.0, le=1.0)


class SideBySideComparison(BaseModel):
    """Side-by-side change-score maps for one dated image pair."""

    case_id: str | None = None
    pair_label: str = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    grid: ChangeMapGrid | None = None
    score_type: Literal["raw_change_score"] = "raw_change_score"
    confidence_available: Literal[False] = False
    confidence_reason: str = DEFAULT_UNAVAILABLE_REASON
    rgb_diff: ChangeMapSummary
    siamese_unet: ChangeMapSummary | None = None
    siamese_available: bool
    siamese_unavailable_reason: str | None = None
    agreement: SideBySideAgreement | None = None
    provenance: InferenceProvenance | None = None


class MultiDateComparisonResult(BaseModel):
    """Side-by-side comparisons across A->B and optional A->C on one footprint."""

    case_id: str = Field(min_length=1)
    baseline_to_observation: SideBySideComparison
    baseline_to_followup: SideBySideComparison | None = None


def _validate_rgb_pair(
    before: RGBGrid,
    after: RGBGrid,
    valid_mask: BoolMask | None,
    grid: ChangeMapGrid | None,
) -> tuple[int, int]:
    if not before or not after:
        raise ValueError("before and after images must not be empty")
    height = len(before)
    width = len(before[0])
    if width == 0:
        raise ValueError("before image rows must not be empty")
    if len(after) != height or any(len(r) != width for r in before) or any(
        len(r) != width for r in after
    ):
        raise ValueError(
            f"Misaligned grids: before and after must share dimensions {width}x{height}"
        )
    if valid_mask is not None:
        if len(valid_mask) != height or any(len(r) != width for r in valid_mask):
            raise ValueError(
                f"valid_mask must match image dimensions {width}x{height}"
            )
    if grid is not None and grid.size != (width, height):
        raise ValueError(
            f"Grid contract size {grid.size} does not match image dimensions {(width, height)}"
        )
    return width, height


def _rgb_grid_to_tensor(grid: RGBGrid, device: str) -> Any:
    """Convert an HxWx3 RGB grid in [0, 255] to a (1, 3, H, W) float tensor in [0, 1]."""
    height = len(grid)
    width = len(grid[0])
    channels = [[[], [], []] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            pixel = grid[y][x]
            if len(pixel) < 3:
                raise ValueError(f"Pixel ({y}, {x}) must have at least 3 RGB channels")
            for c in range(3):
                val = float(pixel[c])
                channels[y][c].append(min(1.0, max(0.0, val / 255.0)))
    # Build (3, H, W) then unsqueeze batch dim -> (1, 3, H, W)
    chw = [
        [[channels[y][c][x] for x in range(width)] for y in range(height)]
        for c in range(3)
    ]
    return torch.tensor(chw, dtype=torch.float32, device=device).unsqueeze(0)


def _summarize_score_map(
    model_name: Literal["rgb_diff_baseline", "siamese_unet_resnet34"],
    raw_scores: list[list[float]],
    *,
    decision_threshold: float,
    valid_mask: BoolMask | None,
    provenance: InferenceProvenance | None = None,
) -> ChangeMapSummary:
    height = len(raw_scores)
    width = len(raw_scores[0])
    score_map: list[list[float]] = []
    binary_mask: list[list[bool]] = []
    total_valid_score = 0.0
    max_score = 0.0
    valid_count = 0
    changed_count = 0

    for y in range(height):
        score_row: list[float] = []
        mask_row: list[bool] = []
        for x in range(width):
            score = min(1.0, max(0.0, float(raw_scores[y][x])))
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
        raw_mean = 0.0
        max_out = 0.0
        changed_fraction: float | None = None
    else:
        raw_mean = round(total_valid_score / valid_count, 6)
        max_out = round(max_score, 6)
        changed_fraction = round(changed_count / valid_count, 6)

    return ChangeMapSummary(
        model_name=model_name,
        width=width,
        height=height,
        decision_threshold=decision_threshold,
        score_map=score_map,
        binary_mask=binary_mask,
        raw_change_score=raw_mean,
        max_change_score=max_out,
        changed_pixel_count=changed_count,
        valid_pixel_count=valid_count,
        changed_fraction=changed_fraction,
        provenance=provenance,
    )


def load_siamese_checkpoint(
    checkpoint_path: str | Path,
    *,
    in_channels: int = 3,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> Any:
    """Restore v1 or v2 offline. Legacy bare state dictionaries are v1."""
    _require_torch()
    if not TORCHVISION_AVAILABLE:
        raise RuntimeError("torchvision is required to load SiameseUNetResNet34.")
    resolved = resolve_device(device)
    payload = torch.load(Path(checkpoint_path), map_location=resolved, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Expected a Siamese checkpoint dictionary")
    state_dict = payload.get("state_dict", payload)
    architecture = payload.get("architecture", "siamese_unet_resnet34")
    if architecture == "siamese_unet_v2":
        from ml.siamese_v2 import SiameseV2

        if in_channels != 3 or type(payload.get("align")) is not bool:
            raise ValueError("Expected RGB v2 checkpoint with explicit alignment metadata")
        model = SiameseV2(align=payload["align"])
    elif architecture == "siamese_unet_resnet34":
        model = SiameseUNetResNet34(in_channels=in_channels, pretrained_encoder=False)
    else:
        raise ValueError(f"Unsupported Siamese checkpoint architecture: {architecture}")
    expected = getattr(model, "model_version", MODEL_VERSIONS["siamese_unet_resnet34"])
    if payload.get("model_version", expected) != expected:
        raise ValueError("Unsupported model version for checkpoint architecture")
    model.load_state_dict(state_dict)
    model.to(resolved)
    model.eval()
    return model


def compute_siamese_change_map(
    before: RGBGrid,
    after: RGBGrid,
    *,
    model: Any | None = None,
    checkpoint_path: str | Path | None = None,
    decision_threshold: float = 0.5,
    valid_mask: BoolMask | None = None,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    pretrained_encoder: bool = False,
    tta_views: Literal[1, 2, 4, 8] = 1,
    model_version: str | None = None,
    threshold_selected_on: ThresholdSelectionSource = "baseline_heuristic",
    threshold_selection_criterion: str | None = None,
    threshold_reference_split: str | None = None,
    calibration_config: ThresholdAndCalibrationConfig | None = None,
    evidence_version: int | None = None,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
) -> ChangeMapSummary:
    """Run Siamese U-Net inference on an RGB pair and return a raw change-score map."""
    if not (0.0 <= decision_threshold <= 1.0):
        raise ValueError(
            f"decision_threshold must be between 0.0 and 1.0, got {decision_threshold}"
        )
    _validate_rgb_pair(before, after, valid_mask, grid=None)
    _require_torch()
    if not TORCHVISION_AVAILABLE:
        raise RuntimeError("torchvision is required for SiameseUNetResNet34 inference.")

    resolved_device = resolve_device(device)
    if model is not None:
        net = model.to(resolved_device)
    elif checkpoint_path is not None:
        net = load_siamese_checkpoint(checkpoint_path, device=resolved_device)
    else:
        net = SiameseUNetResNet34(
            in_channels=3, pretrained_encoder=pretrained_encoder
        ).to(resolved_device)

    net.eval()
    before_t = _rgb_grid_to_tensor(before, resolved_device)
    after_t = _rgb_grid_to_tensor(after, resolved_device)
    version = model_version or getattr(net, "model_version", None)
    with torch.no_grad():
        if tta_views == 1:
            scores_t = net.predict_raw_score_map(before_t, after_t)
        else:
            from ml.postprocess import view_scores

            scores_t = view_scores(net, before_t, after_t, (tta_views,))[tta_views]
            version = (version or MODEL_VERSIONS["siamese_unet_resnet34"]) + f"-tta{tta_views}"
    raw_scores = scores_t[0, 0].detach().cpu().tolist()

    provenance = build_inference_provenance(
        model_name="siamese_unet_resnet34",
        model_version=version,
        checkpoint_path=checkpoint_path,
        decision_threshold=decision_threshold,
        threshold_selected_on=threshold_selected_on,
        threshold_selection_criterion=threshold_selection_criterion,
        threshold_reference_split=threshold_reference_split,
        calibration_config=calibration_config,
        evidence_version=evidence_version,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
    )

    return _summarize_score_map(
        "siamese_unet_resnet34",
        raw_scores,
        decision_threshold=decision_threshold,
        valid_mask=valid_mask,
        provenance=provenance,
    )


def _compute_agreement(
    rgb: ChangeMapSummary,
    siamese: ChangeMapSummary,
    valid_mask: BoolMask | None,
) -> SideBySideAgreement:
    both_changed = 0
    rgb_only = 0
    siamese_only = 0
    both_unchanged = 0
    valid_count = 0
    abs_diff_sum = 0.0
    max_abs_diff = 0.0

    for y in range(rgb.height):
        for x in range(rgb.width):
            if valid_mask is not None and not valid_mask[y][x]:
                continue
            valid_count += 1
            r_mask = rgb.binary_mask[y][x]
            s_mask = siamese.binary_mask[y][x]
            if r_mask and s_mask:
                both_changed += 1
            elif r_mask:
                rgb_only += 1
            elif s_mask:
                siamese_only += 1
            else:
                both_unchanged += 1

            diff = abs(siamese.score_map[y][x] - rgb.score_map[y][x])
            abs_diff_sum += diff
            if diff > max_abs_diff:
                max_abs_diff = diff

    union = both_changed + rgb_only + siamese_only
    return SideBySideAgreement(
        valid_pixel_count=valid_count,
        both_changed_count=both_changed,
        rgb_only_changed_count=rgb_only,
        siamese_only_changed_count=siamese_only,
        both_unchanged_count=both_unchanged,
        mask_iou=round(_safe_div(both_changed, union), 6),
        mask_agreement_rate=round(
            _safe_div(both_changed + both_unchanged, valid_count), 6
        ),
        mean_abs_score_diff=round(_safe_div(abs_diff_sum, valid_count), 6),
        max_abs_score_diff=round(max_abs_diff, 6),
    )


def compare_change_maps(
    before: RGBGrid,
    after: RGBGrid,
    *,
    case_id: str | None = None,
    pair_label: str = "A->B",
    grid: ChangeMapGrid | None = None,
    rgb_threshold: float = 0.5,
    siamese_threshold: float = 0.5,
    valid_mask: BoolMask | None = None,
    siamese_model: Any | None = None,
    checkpoint_path: str | Path | None = None,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    pretrained_encoder: bool = False,
    tta_views: Literal[1, 2, 4, 8] = 1,
    fallback_to_rgb: bool = True,
    rgb_model_version: str | None = None,
    siamese_model_version: str | None = None,
    threshold_selected_on: ThresholdSelectionSource = "baseline_heuristic",
    threshold_selection_criterion: str | None = None,
    threshold_reference_split: str | None = None,
    calibration_config: ThresholdAndCalibrationConfig | None = None,
    evidence_version: int | None = None,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
) -> SideBySideComparison:
    """Generate RGB-diff and Siamese U-Net change-score maps for side-by-side comparison."""
    width, height = _validate_rgb_pair(before, after, valid_mask, grid)

    siamese_summary: ChangeMapSummary | None = None
    siamese_available = False
    unavailable_reason: str | None = None
    agreement: SideBySideAgreement | None = None

    if siamese_model is not None or (TORCH_AVAILABLE and TORCHVISION_AVAILABLE):
        siamese_summary = compute_siamese_change_map(
            before,
            after,
            model=siamese_model,
            checkpoint_path=checkpoint_path,
            decision_threshold=siamese_threshold,
            valid_mask=valid_mask,
            device=device,
            pretrained_encoder=pretrained_encoder,
            tta_views=tta_views,
            model_version=siamese_model_version,
            threshold_selected_on=threshold_selected_on,
            threshold_selection_criterion=threshold_selection_criterion,
            threshold_reference_split=threshold_reference_split,
            calibration_config=calibration_config,
            evidence_version=evidence_version,
            dataset_id=dataset_id,
            dataset_revision=dataset_revision,
        )
        siamese_available = True
    else:
        if not fallback_to_rgb:
            _require_torch()
            raise RuntimeError("torchvision is required when fallback_to_rgb=False.")
        missing = "PyTorch" if not TORCH_AVAILABLE else "torchvision"
        unavailable_reason = (
            f"{missing} unavailable; showing RGB difference baseline only."
        )

    rgb_result = compute_rgb_diff(
        before,
        after,
        decision_threshold=rgb_threshold,
        valid_mask=valid_mask,
        model_version=rgb_model_version,
        threshold_selected_on=threshold_selected_on,
        threshold_selection_criterion=threshold_selection_criterion,
        threshold_reference_split=threshold_reference_split,
        calibration_config=calibration_config,
        fallback_used=not siamese_available,
        fallback_reason=unavailable_reason,
        evidence_version=evidence_version,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
    )
    rgb_summary = ChangeMapSummary.from_rgb_diff(rgb_result)
    if siamese_summary is not None:
        agreement = _compute_agreement(rgb_summary, siamese_summary, valid_mask)

    primary_provenance = (
        siamese_summary.provenance
        if siamese_summary is not None
        else rgb_summary.provenance
    )

    return SideBySideComparison(
        case_id=case_id,
        pair_label=pair_label,
        width=width,
        height=height,
        grid=grid,
        rgb_diff=rgb_summary,
        siamese_unet=siamese_summary,
        siamese_available=siamese_available,
        siamese_unavailable_reason=unavailable_reason,
        agreement=agreement,
        provenance=primary_provenance,
    )


def compare_multidate_sequence(
    case_id: str,
    baseline_a: RGBGrid,
    observation_b: RGBGrid,
    followup_c: RGBGrid | None = None,
    *,
    valid_mask_ab: BoolMask | None = None,
    valid_mask_ac: BoolMask | None = None,
    grid: ChangeMapGrid | None = None,
    rgb_threshold: float = 0.5,
    siamese_threshold: float = 0.5,
    siamese_model: Any | None = None,
    checkpoint_path: str | Path | None = None,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    pretrained_encoder: bool = False,
    fallback_to_rgb: bool = True,
) -> MultiDateComparisonResult:
    """Compare A->B and optional A->C change-score maps across both models."""
    ab = compare_change_maps(
        baseline_a,
        observation_b,
        case_id=case_id,
        pair_label="A->B",
        grid=grid,
        rgb_threshold=rgb_threshold,
        siamese_threshold=siamese_threshold,
        valid_mask=valid_mask_ab,
        siamese_model=siamese_model,
        checkpoint_path=checkpoint_path,
        device=device,
        pretrained_encoder=pretrained_encoder,
        fallback_to_rgb=fallback_to_rgb,
    )
    ac: SideBySideComparison | None = None
    if followup_c is not None:
        ac = compare_change_maps(
            baseline_a,
            followup_c,
            case_id=case_id,
            pair_label="A->C",
            grid=grid,
            rgb_threshold=rgb_threshold,
            siamese_threshold=siamese_threshold,
            valid_mask=valid_mask_ac,
            siamese_model=siamese_model,
            checkpoint_path=checkpoint_path,
            device=device,
            pretrained_encoder=pretrained_encoder,
            fallback_to_rgb=fallback_to_rgb,
        )
    return MultiDateComparisonResult(
        case_id=case_id,
        baseline_to_observation=ab,
        baseline_to_followup=ac,
    )
