"""Brazil PRODES training/evaluation pipeline with masked loss and RGB fallback.

Kept strictly separate from Forest-Change v1 (``ml/forest_change_v1.json``) and
#143-#148 (``ml/forest_change_v2.json``). Trains and evaluates strictly inside
baseline forest (excluding prior losses, uncertain dates, and future features)
after geographic regions have been separated into train, val, and test splits.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from ml.prodes_holdouts import (
    EXTERNAL_PRODES_REQUIRED_MSG,
    NO_LEGAL_INFERENCE_NOTICE,
    PRODES_MODEL_TRACK,
    ExternalProdesLabelsRequiredError,
    ProdesHoldoutError,
    ProdesHoldoutManifest,
    ProdesRegionalEvaluation,
    ProdesSampleRecord,
    ProdesSourceAttribution,
    SplitName,
    aggregate_prodes_regional_metrics,
    compute_prodes_eligible_masks,
    split_prodes_regions,
    validate_sample_temporal_integrity,
    verify_geographic_holdout_integrity,
)
from ml.provenance import InferenceProvenance, build_inference_provenance
from ml.rgb_diff import RGBScorer, compute_rgb_diff

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    TensorDataset = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

PRODES_DETECTOR_NAME = "prodes_siamese_forest_loss_v1"
PRODES_DETECTOR_VERSION = "prodes-holdout-1.0.0"


class ProdesPipelineConfig(BaseModel):
    """Configuration for the separate Brazil PRODES geographic-holdout pipeline."""

    model_track: str = PRODES_MODEL_TRACK
    separate_from_v1: Literal[True] = True
    separate_from_v2_143_148: Literal[True] = True
    baseline_year: int = Field(default=2023, ge=2000, le=2100)
    target_year: int = Field(default=2024, ge=2001, le=2100)
    patch_size: int = Field(default=32, ge=16)
    patches_per_sample: int = Field(default=4, ge=1)
    epochs: int = Field(default=4, ge=1)
    batch_size: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    seed: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"
    rgb_fallback_enabled: Literal[True] = True
    rgb_scorer: RGBScorer = "rgb_diff_baseline"
    threshold_selection_metric: Literal["f1", "f1_area_balanced"] = "f1_area_balanced"
    area_bias_penalty: float = Field(default=0.15, ge=0.0, le=1.0)
    min_buffer_km: float = Field(default=0.0, ge=0.0)
    base_channels: int = Field(default=16, ge=8, le=64)

    @field_validator("rgb_fallback_enabled")
    @classmethod
    def _require_rgb_fallback(cls, value: bool) -> bool:
        if not value:
            raise ValueError("rgb_fallback_enabled must remain True")
        return value


@dataclass(frozen=True)
class ProdesSampleData:
    """In-memory aligned imagery and baseline-forest-restricted PRODES masks."""

    record: ProdesSampleRecord
    before_rgb: np.ndarray  # HxWx3 float32 in [0, 1] or uint8 [0, 255]
    after_rgb: np.ndarray  # HxWx3 float32 in [0, 1] or uint8 [0, 255]
    eligible_mask: np.ndarray  # HxW bool (baseline forest minus exclusions)
    target_clearing_mask: np.ndarray  # HxW bool (PRODES clearing within eligible_mask)
    before_extra: np.ndarray | None = None  # optional HxWxK spectral features
    after_extra: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.before_rgb.ndim != 3 or self.before_rgb.shape[2] != 3:
            raise ProdesHoldoutError("before_rgb must have shape (H, W, 3)")
        if self.after_rgb.shape != self.before_rgb.shape:
            raise ProdesHoldoutError("after_rgb shape must match before_rgb")
        h, w = self.before_rgb.shape[:2]
        if self.eligible_mask.shape != (h, w) or self.target_clearing_mask.shape != (h, w):
            raise ProdesHoldoutError("eligible_mask and target_clearing_mask must be (H, W)")
        if self.before_extra is not None:
            if self.after_extra is None or self.before_extra.shape != self.after_extra.shape:
                raise ProdesHoldoutError("before_extra and after_extra must have matching shapes")
            if self.before_extra.shape[:2] != (h, w):
                raise ProdesHoldoutError("Extra bands must match spatial dimensions (H, W)")


class ProdesEpochRecord(BaseModel):
    """Per-epoch training loss and validation-only selection metrics."""

    epoch: int = Field(ge=1)
    train_loss: float = Field(ge=0.0)
    val_threshold: float = Field(ge=0.0, le=1.0)
    val_f1: float = Field(ge=0.0, le=1.0)
    val_iou: float = Field(ge=0.0, le=1.0)
    val_relative_area_bias: float | None = None


class ProdesEvaluationReport(BaseModel):
    """Held-out geographic evaluation report comparing detector vs RGB baseline."""

    model_track: str = PRODES_MODEL_TRACK
    separate_from_v1: Literal[True] = True
    separate_from_v2_143_148: Literal[True] = True
    score_type: Literal["raw_change_score"] = "raw_change_score"
    confidence_available: Literal[False] = False
    active_model_name: str
    fallback_used: bool
    fallback_reason: str | None = None
    external_prodes_labels_used: bool
    contains_synthetic_fixtures: bool
    threshold_selected_on: Literal["validation_only", "baseline_heuristic"]
    decision_threshold: float = Field(ge=0.0, le=1.0)
    baseline_threshold: float = Field(ge=0.0, le=1.0)
    holdout_regions: dict[SplitName, list[str]]
    holdout_counts: dict[SplitName, int]
    min_cross_split_km: float | None = None
    exclusion_counts: dict[str, int]
    detector_metrics: ProdesRegionalEvaluation
    visual_baseline_metrics: ProdesRegionalEvaluation
    delta_vs_visual_baseline: dict[str, float | None]
    training_history: list[ProdesEpochRecord] = Field(default_factory=list)
    best_epoch: int | None = None
    provenance: InferenceProvenance
    attribution: ProdesSourceAttribution = Field(default_factory=ProdesSourceAttribution)
    no_legal_inference_notice: str = NO_LEGAL_INFERENCE_NOTICE


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    arr_np = np.asarray(arr)
    if arr_np.dtype == np.uint8:
        return arr_np
    arr_f = arr_np.astype(np.float32)
    if arr_f.max() <= 1.0:
        arr_f = arr_f * 255.0
    return np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)


def _to_unit_float_chw(rgb: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if extra is not None:
        ext = np.asarray(extra, dtype=np.float32)
        arr = np.concatenate([arr, ext], axis=-1)
    return np.transpose(arr, (2, 0, 1))


def score_rgb_baseline_sample(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    eligible_mask: np.ndarray,
    *,
    scorer: RGBScorer = "rgb_diff_baseline",
) -> np.ndarray:
    """Compute per-pixel uncalibrated RGB difference scores masked to baseline forest."""
    b_u8 = _to_uint8_rgb(before_rgb)
    a_u8 = _to_uint8_rgb(after_rgb)
    valid = np.asarray(eligible_mask, dtype=bool)
    result = compute_rgb_diff(
        b_u8.tolist(),
        a_u8.tolist(),
        scorer=scorer,
        decision_threshold=0.5,
        valid_mask=valid.tolist(),
    )
    scores = np.asarray(result.score_map, dtype=np.float32)
    scores[~valid] = 0.0
    return scores


def select_threshold_validation_only(
    score_maps: Sequence[np.ndarray],
    target_masks: Sequence[np.ndarray],
    valid_masks: Sequence[np.ndarray],
    *,
    metric: Literal["f1", "f1_area_balanced"] = "f1_area_balanced",
    area_bias_penalty: float = 0.15,
    split: str = "val",
) -> tuple[float, dict[str, float | None]]:
    """Select decision threshold strictly on validation pixels without touching test."""
    if split != "val":
        raise ProdesHoldoutError("Threshold selection must only run on split='val'")
    if not score_maps:
        raise ProdesHoldoutError("Validation score_maps must not be empty")

    all_scores = np.concatenate([s[v] for s, v in zip(score_maps, valid_masks, strict=True)])
    all_targets = np.concatenate([t[v] for t, v in zip(target_masks, valid_masks, strict=True)])
    if all_scores.size == 0:
        raise ProdesHoldoutError("Validation samples have zero eligible baseline-forest pixels")

    ref_pos = int(np.count_nonzero(all_targets))
    if ref_pos == 0:
        # No positive labels in validation: fall back conservatively to 0.50.
        return 0.5, {"f1": 0.0, "iou": 0.0, "relative_area_bias": None}

    grid = np.linspace(0.0, 1.0, 101, dtype=np.float32)
    best_key: tuple[float, float, float, float] | None = None
    best_threshold = 0.5
    best_summary: dict[str, float | None] = {"f1": 0.0, "iou": 0.0, "relative_area_bias": 0.0}

    for thr in grid:
        pred = all_scores >= thr
        tp = int(np.count_nonzero(pred & all_targets))
        fp = int(np.count_nonzero(pred & ~all_targets))
        fn = ref_pos - tp
        denom_f1 = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0
        denom_iou = tp + fp + fn
        iou = (tp / denom_iou) if denom_iou > 0 else 0.0
        rel_bias = ((tp + fp) - ref_pos) / ref_pos
        abs_bias = abs(rel_bias)

        objective = f1 - (area_bias_penalty * min(abs_bias, 2.0)) if metric == "f1_area_balanced" else f1
        key = (round(objective, 8), round(f1, 8), -round(abs_bias, 8), float(thr))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = round(float(thr), 2)
            best_summary = {
                "f1": round(f1, 6),
                "iou": round(iou, 6),
                "relative_area_bias": round(rel_bias, 6),
            }

    return best_threshold, best_summary


def _evaluate_score_maps(
    samples: Sequence[ProdesSampleData],
    score_maps: Sequence[np.ndarray],
    threshold: float,
    *,
    split: SplitName,
    pixel_size_m: float | None = 10.0,
) -> ProdesRegionalEvaluation:
    rows: list[tuple[str, int, int, int, int, int]] = []
    for sample, score_map in zip(samples, score_maps, strict=True):
        valid = sample.eligible_mask
        pred = (score_map >= threshold) & valid
        tgt = sample.target_clearing_mask & valid
        p_val = pred[valid]
        t_val = tgt[valid]
        tp = int(np.count_nonzero(p_val & t_val))
        fp = int(np.count_nonzero(p_val & ~t_val))
        tn = int(np.count_nonzero(~p_val & ~t_val))
        fn = int(np.count_nonzero(~p_val & t_val))
        excluded = int(valid.size - valid.sum())
        rows.append((sample.record.region_id, tp, fp, tn, fn, excluded))
    return aggregate_prodes_regional_metrics(rows, split=split, pixel_size_m=pixel_size_m)


def sample_patches_within_split(
    split_samples: Sequence[ProdesSampleData],
    manifest: ProdesHoldoutManifest,
    split_name: SplitName,
    *,
    patch_size: int,
    patches_per_sample: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample training/validation patches strictly AFTER region separation.

    Returns ``(x_before, x_after, y_clearing, valid_forest_mask)`` arrays with
    shape ``(N, C, patch_size, patch_size)`` and ``(N, 1, patch_size, patch_size)``.
    """
    allowed_ids = {s.sample_id for s in manifest.samples[split_name]}
    if not split_samples:
        raise ProdesHoldoutError(f"No samples provided for split '{split_name}'")
    for item in split_samples:
        if item.record.sample_id not in allowed_ids:
            raise ProdesHoldoutError(
                f"Sample '{item.record.sample_id}' does not belong to split '{split_name}'"
            )

    rng = random.Random(f"{seed}:{split_name}")
    xs_a: list[np.ndarray] = []
    xs_b: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    for item in split_samples:
        xa = _to_unit_float_chw(item.before_rgb, item.before_extra)
        xb = _to_unit_float_chw(item.after_rgb, item.after_extra)
        h, w = item.eligible_mask.shape
        if h < patch_size or w < patch_size:
            raise ProdesHoldoutError(
                f"Sample '{item.record.sample_id}' size ({h}x{w}) is smaller than patch_size={patch_size}"
            )
        max_y = h - patch_size
        max_x = w - patch_size

        for _ in range(patches_per_sample):
            best_box = (0, 0)
            best_score = -1
            # Pick among 3 candidate crops to avoid empty all-excluded patches when possible.
            for _attempt in range(3):
                top = rng.randint(0, max_y) if max_y > 0 else 0
                left = rng.randint(0, max_x) if max_x > 0 else 0
                v_crop = item.eligible_mask[top : top + patch_size, left : left + patch_size]
                t_crop = item.target_clearing_mask[top : top + patch_size, left : left + patch_size]
                score = int(v_crop.sum()) + 4 * int(t_crop.sum())
                if score > best_score:
                    best_score = score
                    best_box = (top, left)
            top, left = best_box
            xs_a.append(xa[:, top : top + patch_size, left : left + patch_size])
            xs_b.append(xb[:, top : top + patch_size, left : left + patch_size])
            ys.append(
                item.target_clearing_mask[top : top + patch_size, left : left + patch_size][None].astype(
                    np.float32
                )
            )
            masks.append(
                item.eligible_mask[top : top + patch_size, left : left + patch_size][None].astype(
                    np.float32
                )
            )

    return np.stack(xs_a), np.stack(xs_b), np.stack(ys), np.stack(masks)


if TORCH_AVAILABLE:

    class MaskedBCEDiceLoss(nn.Module):
        """BCE + soft Dice evaluated strictly inside eligible baseline forest pixels."""

        def forward(
            self,
            logits: torch.Tensor,
            targets: torch.Tensor,
            valid_mask: torch.Tensor,
        ) -> torch.Tensor:
            logits = logits.float()
            targets = targets.float()
            mask = valid_mask.float()
            valid_count = mask.sum().clamp_min(1.0)

            bce_per_px = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            bce = (bce_per_px * mask).sum() / valid_count

            probs = logits.sigmoid() * mask
            masked_targets = targets * mask
            intersection = (probs * masked_targets).sum()
            dice = (2.0 * intersection + 1.0) / (probs.sum() + masked_targets.sum() + 1.0)
            return 0.5 * (bce + (1.0 - dice))


    class _ConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class ProdesSiameseDetector(nn.Module):
        """Lightweight shared-encoder Siamese U-Net for Brazil PRODES clearing.

        Kept strictly separate from Forest-Change v1 and #143-#148 v2. Supports
        3-channel RGB or multi-band optical stacks without external pretrained weights.
        """

        architecture = PRODES_DETECTOR_NAME
        model_version = PRODES_DETECTOR_VERSION

        def __init__(self, in_channels: int = 3, base_channels: int = 16) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            self.enc1 = _ConvBlock(in_channels, c1)
            self.pool = nn.MaxPool2d(2)
            self.enc2 = _ConvBlock(c1, c2)
            self.fuse2 = _ConvBlock(c2 * 2, c2)
            self.fuse1 = _ConvBlock(c1 * 2, c1)
            self.dec = _ConvBlock(c2 + c1, c1)
            self.head = nn.Conv2d(c1, 1, kernel_size=1)

        def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
            if before.shape != after.shape or before.ndim != 4:
                raise ValueError("Expected aligned NCHW before/after tensors")
            f1_a = self.enc1(before)
            f1_b = self.enc1(after)
            f2_a = self.enc2(self.pool(f1_a))
            f2_b = self.enc2(self.pool(f1_b))

            d1 = self.fuse1(torch.cat([(f1_a - f1_b).abs(), 0.5 * (f1_a + f1_b)], dim=1))
            d2 = self.fuse2(torch.cat([(f2_a - f2_b).abs(), 0.5 * (f2_a + f2_b)], dim=1))
            up2 = F.interpolate(d2, size=d1.shape[-2:], mode="bilinear", align_corners=False)
            return self.head(self.dec(torch.cat([up2, d1], dim=1)))

        @torch.no_grad()
        def predict_raw_score_map(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
            was_training = self.training
            try:
                return self.eval()(before, after).sigmoid()
            finally:
                self.train(was_training)


def _resolve_prodes_device(requested: Literal["auto", "cpu", "cuda"]) -> str:
    if not TORCH_AVAILABLE:
        return "cpu"
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for PRODES pipeline but unavailable")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_mask_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)
    with Image.open(path) as img:
        return np.asarray(img)


def _load_rgb_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_external_prodes_dataset(manifest_path: Path) -> list[ProdesSampleData]:
    """Load an external INPE PRODES dataset manifest and aligned rasters from disk.

    Raises :class:`ExternalProdesLabelsRequiredError` if the manifest is missing
    or does not declare verified external INPE PRODES labels.
    """
    if not manifest_path.is_file():
        raise ExternalProdesLabelsRequiredError(
            f"{EXTERNAL_PRODES_REQUIRED_MSG} (Manifest not found: {manifest_path})"
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_samples = payload.get("samples", [])
    if not raw_samples:
        raise ExternalProdesLabelsRequiredError(EXTERNAL_PRODES_REQUIRED_MSG)

    base_dir = manifest_path.parent
    loaded: list[ProdesSampleData] = []
    for item in raw_samples:
        rec = ProdesSampleRecord.model_validate(item)
        if not rec.prodes_label_available or rec.prodes_label_source != "external_inpe_prodes":
            raise ExternalProdesLabelsRequiredError(
                f"Sample '{rec.sample_id}' does not provide external INPE PRODES labels"
            )
        if not (rec.before_rgb_path and rec.after_rgb_path and rec.prodes_label_path and rec.baseline_forest_path):
            raise ProdesHoldoutError(
                f"Sample '{rec.sample_id}' is missing required raster paths"
            )
        before_rgb = _load_rgb_array((base_dir / rec.before_rgb_path).resolve())
        after_rgb = _load_rgb_array((base_dir / rec.after_rgb_path).resolve())
        base_forest = _load_mask_array((base_dir / rec.baseline_forest_path).resolve()) > 0
        prodes_mask = _load_mask_array((base_dir / rec.prodes_label_path).resolve()) > 0
        prior_mask = (
            _load_mask_array((base_dir / rec.prior_loss_path).resolve()) > 0
            if rec.prior_loss_path
            else None
        )
        unc_mask = (
            _load_mask_array((base_dir / rec.uncertain_mask_path).resolve()) > 0
            if rec.uncertain_mask_path
            else None
        )
        eligible, target_clearing, _ = compute_prodes_eligible_masks(
            prodes_clearing_mask=prodes_mask,
            baseline_forest_mask=base_forest,
            prior_loss_mask=prior_mask,
            uncertain_mask=unc_mask,
            baseline_year=rec.baseline_year,
            case_id=rec.sample_id,
        )
        loaded.append(
            ProdesSampleData(
                record=rec,
                before_rgb=before_rgb,
                after_rgb=after_rgb,
                eligible_mask=eligible,
                target_clearing_mask=target_clearing,
            )
        )
    return loaded


def make_synthetic_prodes_smoke_samples(
    *,
    num_regions: int = 5,
    samples_per_region: int = 2,
    size: int = 64,
    seed: int = 42,
) -> list[ProdesSampleData]:
    """Generate deterministic synthetic fixtures for smoke/unit testing ONLY.

    Marked explicitly with ``prodes_label_source='synthetic_smoke_fixture'`` so
    they can never be confused with real external INPE PRODES labels.
    """
    rng = np.random.default_rng(seed)
    items: list[ProdesSampleData] = []
    for r_idx in range(num_regions):
        region_id = f"REG_SYNTH_{r_idx + 1:02d}"
        lat = -4.0 - r_idx * 1.5
        lon = -55.0 + r_idx * 1.5
        for s_idx in range(samples_per_region):
            sample_id = f"SYNTH_{r_idx + 1:02d}_{s_idx + 1:02d}"
            before = rng.integers(25, 55, size=(size, size, 3), dtype=np.uint8)
            before[:, :, 1] = np.clip(before[:, :, 1].astype(np.int32) + 45, 0, 255).astype(np.uint8)
            after = before.copy()

            baseline_forest = np.ones((size, size), dtype=bool)
            baseline_forest[:6, :] = False  # non-forest border
            prior_loss = np.zeros((size, size), dtype=bool)
            prior_loss[6:12, :12] = True  # prior clearing excluded
            uncertain = np.zeros((size, size), dtype=bool)
            uncertain[-4:, -4:] = True

            prodes_raw = np.zeros((size, size), dtype=bool)
            y0, x0 = 18 + (s_idx * 6) % 12, 18 + (r_idx * 4) % 12
            prodes_raw[y0 : y0 + 14, x0 : x0 + 14] = True
            # Also put non-forest disturbance outside baseline forest to test masking.
            prodes_raw[:4, :10] = True
            after[prodes_raw] = np.array([195, 130, 85], dtype=np.uint8)
            after[prior_loss] = np.array([170, 125, 95], dtype=np.uint8)

            eligible, target_clearing, _ = compute_prodes_eligible_masks(
                prodes_clearing_mask=prodes_raw,
                baseline_forest_mask=baseline_forest,
                prior_loss_mask=prior_loss,
                uncertain_mask=uncertain,
                baseline_year=2023,
                case_id=sample_id,
            )
            record = ProdesSampleRecord(
                sample_id=sample_id,
                region_id=region_id,
                baseline_year=2023,
                target_year=2024,
                frame_a_date="2023-07-15",
                frame_b_date="2024-07-15",
                feature_dates={"frame_a": "2023-07-15", "frame_b": "2024-07-15"},
                target_cutoff_date="2024-12-31",
                prodes_label_available=True,
                prodes_label_source="synthetic_smoke_fixture",
                latitude=lat + s_idx * 0.05,
                longitude=lon + s_idx * 0.05,
                pixel_size_m=10.0,
            )
            items.append(
                ProdesSampleData(
                    record=record,
                    before_rgb=before,
                    after_rgb=after,
                    eligible_mask=eligible,
                    target_clearing_mask=target_clearing,
                )
            )
    return items


def train_and_evaluate_prodes_pipeline(
    samples: Sequence[ProdesSampleData],
    *,
    config: ProdesPipelineConfig | None = None,
    require_external_labels: bool = True,
    allow_synthetic_fixture: bool = False,
    use_rgb_fallback: bool = False,
    explicit_splits: dict[str, SplitName] | None = None,
    checkpoint_out: Path | None = None,
) -> ProdesEvaluationReport:
    """Run geographic-holdout region splitting, validation selection, and test evaluation."""
    cfg = config or ProdesPipelineConfig()
    if not samples:
        raise ProdesHoldoutError("Cannot run PRODES pipeline on empty sample sequence")

    for item in samples:
        validate_sample_temporal_integrity(item.record, strict=False)

    manifest = split_prodes_regions(
        [item.record for item in samples],
        seed=cfg.seed,
        require_external_labels=require_external_labels,
        allow_synthetic_fixture=allow_synthetic_fixture,
        min_buffer_km=cfg.min_buffer_km,
        explicit_splits=explicit_splits,
    )
    verify_geographic_holdout_integrity(manifest)

    by_id = {item.record.sample_id: item for item in samples}
    split_data: dict[SplitName, list[ProdesSampleData]] = {
        split: [by_id[rec.sample_id] for rec in manifest.samples[split]]
        for split in ("train", "val", "test")
    }

    pixel_size_vals = {item.record.pixel_size_m for item in samples}
    pixel_size_m = next(iter(pixel_size_vals)) if len(pixel_size_vals) == 1 else None

    # Always compute the mandatory visual RGB baseline on val (threshold) -> test.
    val_rgb_scores = [
        score_rgb_baseline_sample(
            item.before_rgb, item.after_rgb, item.eligible_mask, scorer=cfg.rgb_scorer
        )
        for item in split_data["val"]
    ]
    baseline_thr, _ = select_threshold_validation_only(
        val_rgb_scores,
        [item.target_clearing_mask for item in split_data["val"]],
        [item.eligible_mask for item in split_data["val"]],
        metric=cfg.threshold_selection_metric,
        area_bias_penalty=cfg.area_bias_penalty,
        split="val",
    )
    test_rgb_scores = [
        score_rgb_baseline_sample(
            item.before_rgb, item.after_rgb, item.eligible_mask, scorer=cfg.rgb_scorer
        )
        for item in split_data["test"]
    ]
    visual_baseline_eval = _evaluate_score_maps(
        split_data["test"],
        test_rgb_scores,
        baseline_thr,
        split="test",
        pixel_size_m=pixel_size_m,
    )

    fallback_used = bool(use_rgb_fallback or not TORCH_AVAILABLE)
    fallback_reason: str | None = None
    if use_rgb_fallback:
        fallback_reason = "Explicit RGB fallback requested for inference/evaluation."
    elif not TORCH_AVAILABLE:
        fallback_reason = "PyTorch unavailable; falling back to RGB visual baseline."

    external_used = not manifest.contains_synthetic_fixtures and all(
        item.record.prodes_label_source == "external_inpe_prodes"
        for split in ("train", "val", "test")
        for item in split_data[split]
    )
    dataset_label = (
        "INPE-PRODES-Brazil-External"
        if external_used
        else "PRODES-Synthetic-Smoke-Fixture"
    )

    history: list[ProdesEpochRecord] = []
    best_epoch: int | None = None
    saved_ckpt_path: Path | None = None

    if fallback_used:
        detector_eval = visual_baseline_eval
        chosen_threshold = baseline_thr
        active_name = cfg.rgb_scorer
        active_version = "rgb-diff-1.0.0"
        encoder_name: str | None = None
    else:
        assert TORCH_AVAILABLE
        torch.manual_seed(cfg.seed)
        device = _resolve_prodes_device(cfg.device)
        tx_a, tx_b, ty, tmask = sample_patches_within_split(
            split_data["train"],
            manifest,
            "train",
            patch_size=cfg.patch_size,
            patches_per_sample=cfg.patches_per_sample,
            seed=cfg.seed,
        )
        in_channels = tx_a.shape[1]
        model = ProdesSiameseDetector(
            in_channels=in_channels, base_channels=cfg.base_channels
        ).to(device)
        criterion = MaskedBCEDiceLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=1e-4
        )
        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(tx_a),
                torch.from_numpy(tx_b),
                torch.from_numpy(ty),
                torch.from_numpy(tmask),
            ),
            batch_size=cfg.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(cfg.seed),
        )

        best_rank: tuple[float, float, float] | None = None
        best_state: dict[str, Any] | None = None
        chosen_threshold = 0.5

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            running_loss = 0.0
            seen = 0
            for ba, bb, by, bm in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(ba.to(device), bb.to(device))
                loss = criterion(logits, by.to(device), bm.to(device))
                loss.backward()
                optimizer.step()
                running_loss += float(loss.detach().item()) * len(ba)
                seen += len(ba)

            val_scores: list[np.ndarray] = []
            for item in split_data["val"]:
                xa = torch.from_numpy(_to_unit_float_chw(item.before_rgb, item.before_extra))[None].to(
                    device
                )
                xb = torch.from_numpy(_to_unit_float_chw(item.after_rgb, item.after_extra))[None].to(
                    device
                )
                prob = model.predict_raw_score_map(xa, xb)[0, 0].cpu().numpy()
                prob[~item.eligible_mask] = 0.0
                val_scores.append(prob)

            val_thr, val_sum = select_threshold_validation_only(
                val_scores,
                [item.target_clearing_mask for item in split_data["val"]],
                [item.eligible_mask for item in split_data["val"]],
                metric=cfg.threshold_selection_metric,
                area_bias_penalty=cfg.area_bias_penalty,
                split="val",
            )
            history.append(
                ProdesEpochRecord(
                    epoch=epoch,
                    train_loss=round(running_loss / max(1, seen), 6),
                    val_threshold=val_thr,
                    val_f1=float(val_sum["f1"] or 0.0),
                    val_iou=float(val_sum["iou"] or 0.0),
                    val_relative_area_bias=val_sum["relative_area_bias"],
                )
            )
            bias_pen = abs(val_sum["relative_area_bias"] or 0.0)
            rank = (float(val_sum["f1"] or 0.0), float(val_sum["iou"] or 0.0), -bias_pen)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_epoch = epoch
                chosen_threshold = val_thr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        if checkpoint_out is not None:
            checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_track": PRODES_MODEL_TRACK,
                    "architecture": PRODES_DETECTOR_NAME,
                    "model_version": PRODES_DETECTOR_VERSION,
                    "in_channels": in_channels,
                    "base_channels": cfg.base_channels,
                    "best_epoch": best_epoch,
                    "decision_threshold": chosen_threshold,
                    "state_dict": best_state,
                },
                checkpoint_out,
            )
            saved_ckpt_path = checkpoint_out

        # Held-out test evaluation runs once with the frozen validation-only threshold.
        test_scores: list[np.ndarray] = []
        for item in split_data["test"]:
            xa = torch.from_numpy(_to_unit_float_chw(item.before_rgb, item.before_extra))[None].to(
                device
            )
            xb = torch.from_numpy(_to_unit_float_chw(item.after_rgb, item.after_extra))[None].to(
                device
            )
            prob = model.predict_raw_score_map(xa, xb)[0, 0].cpu().numpy()
            prob[~item.eligible_mask] = 0.0
            test_scores.append(prob)

        detector_eval = _evaluate_score_maps(
            split_data["test"],
            test_scores,
            chosen_threshold,
            split="test",
            pixel_size_m=pixel_size_m,
        )
        active_name = PRODES_DETECTOR_NAME
        active_version = PRODES_DETECTOR_VERSION
        encoder_name = "prodes_siamese_conv"

    det_p = detector_eval.pooled
    base_p = visual_baseline_eval.pooled
    area_bias_red: float | None = None
    if det_p.abs_relative_area_bias is not None and base_p.abs_relative_area_bias is not None:
        area_bias_red = round(base_p.abs_relative_area_bias - det_p.abs_relative_area_bias, 6)

    provenance = build_inference_provenance(
        model_name=active_name,
        model_version=active_version,
        encoder=encoder_name,
        checkpoint_path=saved_ckpt_path,
        decision_threshold=chosen_threshold,
        threshold_selected_on="validation_only",
        threshold_selection_criterion=cfg.threshold_selection_metric,
        threshold_reference_split="val",
        calibration_method="none",
        calibration_fitted_on="none",
        score_type="raw_change_score",
        confidence_available=False,
        confidence_reason=(
            "PRODES holdout scores are uncalibrated raw change scores; external "
            "validation calibration is not enabled."
        ),
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        dataset_id=dataset_label,
        dataset_revision=f"baseline-{cfg.baseline_year}_target-{cfg.target_year}",
    )

    return ProdesEvaluationReport(
        active_model_name=active_name,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        external_prodes_labels_used=external_used,
        contains_synthetic_fixtures=manifest.contains_synthetic_fixtures,
        threshold_selected_on="validation_only",
        decision_threshold=chosen_threshold,
        baseline_threshold=baseline_thr,
        holdout_regions=manifest.regions,
        holdout_counts=manifest.counts,
        min_cross_split_km=manifest.min_cross_split_km,
        exclusion_counts=manifest.exclusion_audit.counts_by_reason,
        detector_metrics=detector_eval,
        visual_baseline_metrics=visual_baseline_eval,
        delta_vs_visual_baseline={
            "iou_delta": round(det_p.iou - base_p.iou, 6),
            "f1_delta": round(det_p.f1 - base_p.f1, 6),
            "precision_delta": round(det_p.precision - base_p.precision, 6),
            "recall_delta": round(det_p.recall - base_p.recall, 6),
            "abs_relative_area_bias_reduction": area_bias_red,
        },
        training_history=history,
        best_epoch=best_epoch,
        provenance=provenance,
    )
