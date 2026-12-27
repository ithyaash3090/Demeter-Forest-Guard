"""Held-out test split evaluation and model benchmark reporting (Phase 3 Task 4).

This module implements the Phase 3 checkpoint for ML & Calibration:
- Enforces dataset permissions (``Forest-Change`` allowed; ``JL1-CD-Trees`` blocked)
  and split-isolation verification (25 linked groups, zero cross-split image leakage)
  prior to any evaluation.
- Fits probability calibration and selects decision thresholds strictly on the
  validation split (``split="val"``), falling back to uncalibrated raw change
  scores whenever calibration is disabled or fails validation guardrails.
- Evaluates held-out IoU, precision, recall, F1, and false-positive rate once on
  the held-out test split (``split="test"``), comparing ``siamese_unet_resnet34``
  against the mandatory ``rgb_diff_baseline`` fallback.
- Attaches validated :class:`ml.confidence.ConfidenceDisplayPayload` and
  :class:`ml.provenance.InferenceProvenance` metadata plus dataset scope limits.
"""

from __future__ import annotations

import argparse
import io
import math
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from ml.calibration import (
    CalibrationMethod,
    CalibrationMetrics,
    CalibrationResult,
    IsotonicParameters,
    PlattParameters,
    ReliabilityBin,
    TemperatureParameters,
    ThresholdObjective,
    ValidationCalibrationReport,
    apply_calibration,
    compute_calibration_metrics,
    run_validation_calibration_pipeline,
)
from ml.confidence import (
    ConfidenceDisplayPayload,
    resolve_confidence_availability,
)
from ml.config import (
    FOREST_CHANGE_LINKED_GROUPS,
    FOREST_CHANGE_SPLIT_COUNTS,
    MLConfig,
    ThresholdAndCalibrationConfig,
    default_ml_config,
)
from ml.dataset_loader import (
    DatasetPair,
    DatasetSplitManifest,
    load_group_isolated_forest_change_manifest,
    verify_split_isolation,
)
from ml.provenance import (
    DEFAULT_UNAVAILABLE_REASON,
    MODEL_VERSIONS,
    InferenceProvenance,
    ThresholdSelectionSource,
    build_inference_provenance,
)
from ml.rgb_diff import _MAX_RGB_EUCLIDEAN, RGBScorer
from ml.siamese_unet import (
    TORCH_AVAILABLE,
    TORCHVISION_AVAILABLE,
    BinaryChangeMetrics,
    TrainingConfig,
    _require_torch,
    _safe_div,
    ensure_dataset_permitted,
    metrics_from_counts,
    resolve_device,
    run_training_pipeline,
)

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in numpy-free environments
    np = None  # type: ignore[assignment]
    NUMPY_AVAILABLE = False

if TORCH_AVAILABLE:
    import torch
    from torch.utils.data import DataLoader, Dataset

    from ml.compare_change_maps import load_siamese_checkpoint

ModelName = Literal["rgb_diff_baseline", "siamese_unet_resnet34"]
DEFAULT_MAX_CALIBRATION_SAMPLES = 200_000
DEFAULT_SCOPE_LIMITATION = (
    "Benchmark accuracy on Forest-Change cannot establish accuracy at Brazilian Sentinel-2 sites."
)


class ModelEvaluationReport(BaseModel):
    """Held-out test split metrics, calibration summary, and provenance for one model."""

    model_name: ModelName
    model_version: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_revision: str | None = None
    evaluation_split: Literal["test"] = "test"
    score_type: Literal["raw_change_score", "calibrated_probability"]
    confidence_available: bool
    display_mode: Literal["change_score_only", "change_score_and_confidence"]
    display_label: str = Field(min_length=1)
    decision_threshold: float = Field(ge=0.0, le=1.0)
    threshold_selected_on: ThresholdSelectionSource
    threshold_objective: ThresholdObjective | None = None
    threshold_on_calibrated: bool = False
    calibration_method: CalibrationMethod = "none"
    calibration_fitted_on: Literal["none", "validation_only"] = "none"
    calibration_fallback_used: bool = False
    calibration_fallback_reason: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    test_pair_count: int = Field(ge=1)
    valid_pixel_count: int = Field(ge=1)
    positive_pixel_count: int = Field(ge=0)
    negative_pixel_count: int = Field(ge=0)
    positive_prevalence: float = Field(ge=0.0, le=1.0)
    predicted_positive_rate: float = Field(ge=0.0, le=1.0)
    metrics: BinaryChangeMetrics
    mean_pair_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_pair_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_raw_change_score: float = Field(ge=0.0, le=1.0)
    mean_calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    validation_calibration: ValidationCalibrationReport | None = None
    test_raw_calibration_metrics: CalibrationMetrics | None = None
    test_calibrated_calibration_metrics: CalibrationMetrics | None = None
    confidence_payload: ConfidenceDisplayPayload
    provenance: InferenceProvenance
    scope_limitation: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_invariants(self) -> ModelEvaluationReport:
        m = self.metrics
        if m.tp + m.fp + m.tn + m.fn != self.valid_pixel_count:
            raise ValueError(
                "Confusion matrix sum must equal valid_pixel_count "
                f"({m.tp + m.fp + m.tn + m.fn} != {self.valid_pixel_count})"
            )
        if m.tp + m.fn != self.positive_pixel_count:
            raise ValueError("tp + fn must equal positive_pixel_count")
        if m.fp + m.tn != self.negative_pixel_count:
            raise ValueError("fp + tn must equal negative_pixel_count")
        if self.confidence_available != self.confidence_payload.confidence_available:
            raise ValueError("confidence_available must match confidence_payload")
        if self.confidence_available != self.provenance.calibration.confidence_available:
            raise ValueError("confidence_available must match provenance.calibration")
        if self.score_type != self.confidence_payload.score_type:
            raise ValueError("score_type must match confidence_payload.score_type")
        if self.score_type != self.provenance.calibration.score_type:
            raise ValueError("score_type must match provenance.calibration.score_type")
        if not self.confidence_available:
            if self.display_mode != "change_score_only":
                raise ValueError("Uncalibrated evaluation must use display_mode='change_score_only'")
            if self.calibration_method != "none" or self.calibration_fitted_on != "none":
                raise ValueError(
                    "Uncalibrated evaluation must set calibration_method='none' and "
                    "calibration_fitted_on='none'"
                )
            if self.mean_calibrated_confidence is not None:
                raise ValueError(
                    "mean_calibrated_confidence must be None when confidence_available is False"
                )
        elif self.mean_calibrated_confidence is None:
            raise ValueError(
                "mean_calibrated_confidence is required when confidence_available is True"
            )
        if self.fallback_used and (
            not self.fallback_reason or not self.fallback_reason.strip()
        ):
            raise ValueError("fallback_reason is required when fallback_used is True")
        return self


class HeldOutComparisonReport(BaseModel):
    """Phase 3 Task 4 benchmark report comparing models on the held-out test split."""

    schema_version: str = Field(default="1.0.0", min_length=1)
    checkpoint_stage: Literal["phase3_task4"] = "phase3_task4"
    dataset_id: str = Field(min_length=1)
    dataset_revision: str | None = None
    split_counts: dict[str, int]
    linked_groups: int | None = Field(default=None, ge=1)
    zero_split_leakage_verified: bool
    isolated_from_brazil_sites: bool = True
    rgb_diff_baseline: ModelEvaluationReport
    siamese_unet: ModelEvaluationReport | None = None
    siamese_available: bool
    siamese_unavailable_reason: str | None = None
    comparison_summary: dict[str, float] | None = None
    scope_limitation: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_siamese_state(self) -> HeldOutComparisonReport:
        if self.siamese_available and self.siamese_unet is None:
            raise ValueError("siamese_unet report is required when siamese_available=True")
        if not self.siamese_available and (
            not self.siamese_unavailable_reason or not self.siamese_unavailable_reason.strip()
        ):
            raise ValueError(
                "siamese_unavailable_reason is required when siamese_available=False"
            )
        return self

    def to_metrics_table(self) -> list[dict[str, Any]]:
        """Return a flat list of held-out metric rows suitable for tables and exports."""
        rows: list[dict[str, Any]] = []
        reports = [self.rgb_diff_baseline]
        if self.siamese_unet is not None:
            reports.append(self.siamese_unet)
        for rep in reports:
            rows.append(
                {
                    "model_name": rep.model_name,
                    "model_version": rep.model_version,
                    "evaluation_split": rep.evaluation_split,
                    "score_type": rep.score_type,
                    "confidence_available": rep.confidence_available,
                    "display_mode": rep.display_mode,
                    "decision_threshold": rep.decision_threshold,
                    "threshold_selected_on": rep.threshold_selected_on,
                    "calibration_method": rep.calibration_method,
                    "test_pair_count": rep.test_pair_count,
                    "iou": rep.metrics.iou,
                    "precision": rep.metrics.precision,
                    "recall": rep.metrics.recall,
                    "f1": rep.metrics.f1,
                    "false_positive_rate": rep.metrics.false_positive_rate,
                    "provenance_id": rep.provenance.provenance_id,
                }
            )
        return rows

    def to_markdown(self) -> str:
        """Render a human-readable Markdown summary table of held-out test metrics."""
        lines = [
            f"### Held-Out Test Split Report (`{self.dataset_id}`, `P3-T4`)",
            "",
            f"- **Splits:** train={self.split_counts.get('train', 0)}, "
            f"val={self.split_counts.get('val', 0)}, "
            f"test={self.split_counts.get('test', 0)}"
            + (
                f" ({self.linked_groups} linked groups, zero leakage verified: {self.zero_split_leakage_verified})"
                if self.linked_groups is not None
                else f" (zero leakage verified: {self.zero_split_leakage_verified})"
            ),
            "",
            "| Model | Score Type | Confidence Available | Threshold (Source) | IoU | Precision | Recall | F1 | FPR |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in self.to_metrics_table():
            thresh_str = f"{row['decision_threshold']:.3f} ({row['threshold_selected_on']})"
            lines.append(
                f"| `{row['model_name']}` | `{row['score_type']}` | "
                f"{'Yes' if row['confidence_available'] else 'No (change score only)'} | "
                f"{thresh_str} | {row['iou']:.4f} | {row['precision']:.4f} | "
                f"{row['recall']:.4f} | {row['f1']:.4f} | {row['false_positive_rate']:.4f} |"
            )
        if not self.siamese_available and self.siamese_unavailable_reason:
            lines.extend(["", f"> Note: {self.siamese_unavailable_reason}"])
        if self.comparison_summary:
            deltas = self.comparison_summary
            lines.extend(
                [
                    "",
                    "**Siamese U-Net vs. RGB-diff delta (test split):** "
                    f"IoU {deltas['iou_delta']:+.4f}, "
                    f"Precision {deltas['precision_delta']:+.4f}, "
                    f"Recall {deltas['recall_delta']:+.4f}, "
                    f"F1 {deltas['f1_delta']:+.4f}, "
                    f"FPR {deltas['false_positive_rate_delta']:+.4f}.",
                ]
            )
        lines.extend(["", f"**Scope limitation:** {self.scope_limitation}"])
        return "\n".join(lines)


def _lookup_dataset_metadata(
    ml_config: MLConfig, dataset_id: str
) -> tuple[str | None, str]:
    record = next(
        (item for item in ml_config.dataset_permissions if item.dataset_id == dataset_id),
        None,
    )
    revision = record.pinned_revision if record else None
    limitation = record.scope_limitation if record else DEFAULT_SCOPE_LIMITATION
    return revision, limitation


def _validate_and_extract_flat(
    scores: Sequence[float],
    targets: Sequence[bool | int],
    valid_mask: Sequence[bool] | None,
    split_label: str,
) -> tuple[Any, Any]:
    """Return validated 1D float/int score and target vectors (numpy arrays or Python lists)."""
    if NUMPY_AVAILABLE and isinstance(scores, np.ndarray):
        s_arr = np.asarray(scores, dtype=np.float64).ravel()
        t_raw = np.asarray(targets).ravel()
        if s_arr.shape != t_raw.shape:
            raise ValueError(
                f"{split_label}: scores and targets must match in length "
                f"({s_arr.shape[0]} vs {t_raw.shape[0]})"
            )
        if valid_mask is not None:
            m_arr = np.asarray(valid_mask, dtype=bool).ravel()
            if m_arr.shape != s_arr.shape:
                raise ValueError(
                    f"{split_label}: valid_mask length {m_arr.shape[0]} != {s_arr.shape[0]}"
                )
            s_arr = s_arr[m_arr]
            t_raw = t_raw[m_arr]
        if s_arr.size == 0:
            raise ValueError(f"{split_label} split contains zero valid samples")
        if not np.all(np.isfinite(s_arr)):
            raise ValueError(f"{split_label}: non-finite score encountered")
        if np.any(s_arr < 0.0) or np.any(s_arr > 1.0):
            raise ValueError(f"{split_label}: all scores must lie in [0.0, 1.0]")
        if t_raw.dtype == np.bool_:
            t_arr = t_raw.astype(np.int64)
        else:
            if not np.all((t_raw == 0) | (t_raw == 1)):
                raise ValueError(f"{split_label}: targets must be binary (0/1 or bool)")
            t_arr = t_raw.astype(np.int64)
        return s_arr, t_arr

    if len(scores) != len(targets):
        raise ValueError(
            f"{split_label}: scores and targets must have equal length "
            f"({len(scores)} vs {len(targets)})"
        )
    if valid_mask is not None and len(valid_mask) != len(scores):
        raise ValueError(
            f"{split_label}: valid_mask length {len(valid_mask)} != {len(scores)}"
        )

    out_scores: list[float] = []
    out_targets: list[int] = []
    for idx, (raw_s, raw_t) in enumerate(zip(scores, targets)):
        if valid_mask is not None and not valid_mask[idx]:
            continue
        val = float(raw_s)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(
                f"{split_label}: score at index {idx} must be finite in [0.0, 1.0], got {raw_s!r}"
            )
        if isinstance(raw_t, bool):
            label = 1 if raw_t else 0
        elif raw_t in (0, 1):
            label = int(raw_t)
        else:
            raise ValueError(
                f"{split_label}: target at index {idx} must be binary, got {raw_t!r}"
            )
        out_scores.append(val)
        out_targets.append(label)

    if not out_scores:
        raise ValueError(f"{split_label} split contains zero valid samples")

    if NUMPY_AVAILABLE:
        return np.asarray(out_scores, dtype=np.float64), np.asarray(out_targets, dtype=np.int64)
    return out_scores, out_targets


def _deterministic_stride_subsample(
    scores: Any,
    targets: Any,
    max_samples: int,
) -> tuple[list[float], list[int]]:
    """Deterministically subsample uniformly across a vector for calibration fitting."""
    total = len(scores)
    if total <= max_samples:
        if NUMPY_AVAILABLE and isinstance(scores, np.ndarray):
            return scores.tolist(), targets.tolist()
        return list(scores), list(targets)

    if NUMPY_AVAILABLE and isinstance(scores, np.ndarray):
        indices = np.linspace(0, total - 1, num=max_samples, dtype=np.int64)
        return scores[indices].tolist(), targets[indices].tolist()

    step = (total - 1) / float(max_samples - 1)
    sampled_s = [float(scores[int(round(i * step))]) for i in range(max_samples)]
    sampled_t = [int(targets[int(round(i * step))]) for i in range(max_samples)]
    return sampled_s, sampled_t


def apply_platt_array(clamped: Any, params: PlattParameters) -> Any:
    """Apply the same validation fit for benchmark replay and site inference."""
    p = np.clip(clamped, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    z = np.clip((params.slope * logits) + params.intercept, -60.0, 60.0)
    return np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)


def _apply_calibration_fast(scores: Any, calibration: CalibrationResult) -> Any:
    """Apply fitted calibration parameters to a 1D score array or list."""
    if not calibration.confidence_available or calibration.parameters is None:
        if NUMPY_AVAILABLE and isinstance(scores, np.ndarray):
            return np.clip(scores, 0.0, 1.0)
        return apply_calibration(scores, calibration)

    params = calibration.parameters
    if NUMPY_AVAILABLE and isinstance(scores, np.ndarray):
        clamped = np.clip(scores, 0.0, 1.0)
        if isinstance(params, PlattParameters):
            return apply_platt_array(clamped, params)
        if isinstance(params, TemperatureParameters):
            p = np.clip(clamped, 1e-6, 1.0 - 1e-6)
            logits = np.log(p / (1.0 - p))
            z = np.clip(logits / params.temperature, -60.0, 60.0)
            return np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)
        if isinstance(params, IsotonicParameters):
            xs = np.asarray(params.x_thresholds, dtype=np.float64)
            ys = np.asarray(params.y_values, dtype=np.float64)
            return np.clip(np.interp(clamped, xs, ys), 0.0, 1.0)

    return apply_calibration(list(scores), calibration)


def _compute_calibration_metrics_fast(
    scores: Any,
    targets: Any,
    *,
    n_bins: int = 10,
) -> CalibrationMetrics:
    """Compute Brier score, log-loss, ECE, and reliability bins (NumPy fast path)."""
    if not (NUMPY_AVAILABLE and isinstance(scores, np.ndarray)) or len(scores) <= 50_000:
        s_list = scores.tolist() if NUMPY_AVAILABLE and isinstance(scores, np.ndarray) else list(scores)
        t_list = targets.tolist() if NUMPY_AVAILABLE and isinstance(targets, np.ndarray) else list(targets)
        return compute_calibration_metrics(s_list, t_list, n_bins=n_bins)

    probs = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(targets, dtype=np.int64)
    count = int(probs.size)
    pos_count = int(labels.sum())
    neg_count = count - pos_count

    brier = float(np.mean((probs - labels) ** 2))
    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    log_loss = float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped)))

    bin_indices = np.minimum(n_bins - 1, (probs * n_bins).astype(np.int64))
    bin_counts = np.bincount(bin_indices, minlength=n_bins)
    bin_pred_sums = np.bincount(bin_indices, weights=probs, minlength=n_bins)
    bin_pos_sums = np.bincount(bin_indices, weights=labels.astype(np.float64), minlength=n_bins)

    ece = 0.0
    bins: list[ReliabilityBin] = []
    for idx in range(n_bins):
        lower = round(idx / n_bins, 6)
        upper = round((idx + 1) / n_bins, 6)
        b_count = int(bin_counts[idx])
        if b_count == 0:
            bins.append(
                ReliabilityBin(
                    bin_lower=lower,
                    bin_upper=upper,
                    count=0,
                    mean_predicted=None,
                    empirical_positive_rate=None,
                )
            )
            continue
        mean_pred = float(bin_pred_sums[idx] / b_count)
        emp_rate = float(bin_pos_sums[idx] / b_count)
        ece += (b_count / count) * abs(mean_pred - emp_rate)
        bins.append(
            ReliabilityBin(
                bin_lower=lower,
                bin_upper=upper,
                count=b_count,
                mean_predicted=round(min(1.0, max(0.0, mean_pred)), 6),
                empirical_positive_rate=round(min(1.0, max(0.0, emp_rate)), 6),
            )
        )

    return CalibrationMetrics(
        sample_count=count,
        positive_count=pos_count,
        negative_count=neg_count,
        brier_score=round(min(1.0, max(0.0, brier)), 6),
        log_loss=round(max(0.0, log_loss), 6),
        ece=round(min(1.0, max(0.0, ece)), 6),
        n_bins=n_bins,
        reliability_bins=bins,
    )


def _confusion_counts_and_mean(
    scores: Any,
    targets: Any,
    threshold: float,
) -> tuple[int, int, int, int, float]:
    """Compute (tp, fp, tn, fn, mean_score) for a 1D score/target array or list."""
    if NUMPY_AVAILABLE and isinstance(scores, np.ndarray):
        preds = scores >= threshold
        truth = targets == 1
        tp = int(np.count_nonzero(preds & truth))
        fp = int(np.count_nonzero(preds & ~truth))
        fn = int(np.count_nonzero(~preds & truth))
        tn = int(scores.size) - tp - fp - fn
        mean_score = float(np.mean(scores))
        return tp, fp, tn, fn, mean_score

    tp = fp = tn = fn = 0
    total = 0.0
    for s_val, t_val in zip(scores, targets):
        total += float(s_val)
        pred = float(s_val) >= threshold
        if pred and t_val == 1:
            tp += 1
        elif pred and t_val == 0:
            fp += 1
        elif not pred and t_val == 1:
            fn += 1
        else:
            tn += 1
    return tp, fp, tn, fn, total / len(scores)


def evaluate_scores_on_held_out_split(
    *,
    model_name: ModelName,
    test_scores: Sequence[float] | Any,
    test_targets: Sequence[bool | int] | Any,
    val_scores: Sequence[float] | Any | None = None,
    val_targets: Sequence[bool | int] | Any | None = None,
    val_valid_mask: Sequence[bool] | Any | None = None,
    test_valid_mask: Sequence[bool] | Any | None = None,
    test_pair_count: int = 1,
    pair_ious: Sequence[float] | None = None,
    pair_f1s: Sequence[float] | None = None,
    ml_config: MLConfig | None = None,
    dataset_id: str | None = None,
    model_version: str | None = None,
    encoder: str | None = None,
    checkpoint_path: str | Path | None = None,
    use_validation_threshold: bool = True,
    fixed_threshold: float = 0.5,
    calibration_method: CalibrationMethod = "platt",
    threshold_objective: ThresholdObjective = "f1",
    candidate_thresholds: Sequence[float] | None = None,
    max_fpr: float | None = None,
    min_calibration_samples: int = 20,
    max_calibration_samples: int = DEFAULT_MAX_CALIBRATION_SAMPLES,
    require_calibration_improvement: bool = True,
    allow_calibration_fallback: bool = True,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
) -> ModelEvaluationReport:
    """Tune calibration/thresholds on validation only and report held-out test metrics."""
    cfg = ml_config or default_ml_config()
    target_dataset = dataset_id or cfg.primary_split.dataset_id
    ensure_dataset_permitted(cfg, target_dataset, purpose="evaluation")
    dataset_revision, scope_limitation = _lookup_dataset_metadata(cfg, target_dataset)

    if test_pair_count < 1:
        raise ValueError(f"test_pair_count must be >= 1, got {test_pair_count}")
    if not (0.0 <= fixed_threshold <= 1.0):
        raise ValueError(f"fixed_threshold must be in [0.0, 1.0], got {fixed_threshold}")

    test_s, test_t = _validate_and_extract_flat(
        test_scores, test_targets, test_valid_mask, "test"
    )

    val_report: ValidationCalibrationReport | None = None
    if use_validation_threshold:
        if val_scores is None or val_targets is None:
            raise ValueError(
                "val_scores and val_targets are required when use_validation_threshold=True"
            )
        val_s, val_t = _validate_and_extract_flat(
            val_scores, val_targets, val_valid_mask, "val"
        )
        sampled_val_s, sampled_val_t = _deterministic_stride_subsample(
            val_s, val_t, max_calibration_samples
        )
        val_report = run_validation_calibration_pipeline(
            sampled_val_s,
            sampled_val_t,
            split="val",
            calibration_method=calibration_method,
            threshold_objective=threshold_objective,
            candidate_thresholds=candidate_thresholds,
            max_fpr=max_fpr,
            min_samples=min_calibration_samples,
            require_improvement=require_calibration_improvement,
            allow_fallback=allow_calibration_fallback,
        )
        decision_threshold = val_report.threshold.decision_threshold
        threshold_selected_on: ThresholdSelectionSource = "validation_only"
        cal_result = val_report.calibration
        cal_method_used = cal_result.calibration_method
        cal_fitted_on = cal_result.calibration_fitted_on
        cal_available = cal_result.confidence_available
        score_type = cal_result.score_type
        cal_fallback_used = cal_result.fallback_used
        cal_fallback_reason = cal_result.fallback_reason
        thresh_on_cal = val_report.threshold_on_calibrated
        cal_cfg = val_report.to_ml_calibration_config()
        criterion_label = f"max_{threshold_objective}" + (
            f" (max_fpr={max_fpr})" if max_fpr is not None else ""
        )
        ref_split = f"{target_dataset}:val"
        active_objective: ThresholdObjective | None = threshold_objective
    else:
        decision_threshold = round(float(fixed_threshold), 6)
        threshold_selected_on = "baseline_heuristic"
        cal_result = None
        cal_method_used = "none"
        cal_fitted_on = "none"
        cal_available = False
        score_type = "raw_change_score"
        cal_fallback_used = False
        cal_fallback_reason = (
            "Validation threshold/calibration fitting skipped; using heuristic threshold "
            "and uncalibrated raw change score."
        )
        thresh_on_cal = False
        cal_cfg = ThresholdAndCalibrationConfig(
            score_type="raw_change_score",
            decision_threshold=decision_threshold,
            threshold_selected_on="baseline_heuristic",
            calibration_method="none",
            calibration_fitted_on="none",
            confidence_available=False,
        )
        criterion_label = None
        ref_split = None
        active_objective = None

    test_raw_cal = _compute_calibration_metrics_fast(test_s, test_t)
    mean_raw = round(
        float(np.mean(test_s))
        if NUMPY_AVAILABLE and isinstance(test_s, np.ndarray)
        else sum(test_s) / len(test_s),
        6,
    )

    if cal_available and cal_result is not None:
        cal_test_s = _apply_calibration_fast(test_s, cal_result)
        test_cal_metrics = _compute_calibration_metrics_fast(cal_test_s, test_t)
        eval_scores = cal_test_s if thresh_on_cal else test_s
        tp, fp, tn, fn, mean_eval = _confusion_counts_and_mean(
            eval_scores, test_t, decision_threshold
        )
        mean_cal = (
            round(mean_eval, 6)
            if thresh_on_cal
            else round(
                float(np.mean(cal_test_s))
                if NUMPY_AVAILABLE and isinstance(cal_test_s, np.ndarray)
                else sum(cal_test_s) / len(cal_test_s),
                6,
            )
        )
    else:
        test_cal_metrics = None
        mean_cal = None
        tp, fp, tn, fn, _ = _confusion_counts_and_mean(
            test_s, test_t, decision_threshold
        )

    metrics = metrics_from_counts(tp, fp, tn, fn)
    valid_count = tp + fp + tn + fn
    pos_count = tp + fn
    neg_count = fp + tn

    conf_reason = None if cal_available else (cal_fallback_reason or DEFAULT_UNAVAILABLE_REASON)
    confidence_payload = resolve_confidence_availability(
        mean_raw,
        model_name=model_name,
        decision_threshold=decision_threshold,
        calibration=cal_cfg,
        candidate_confidence=mean_cal,
        calibration_validated=cal_available,
        confidence_reason=conf_reason,
    )

    resolved_version = model_version or MODEL_VERSIONS.get(model_name, f"{model_name}-1.0.0")
    cal_version = f"{cal_method_used}-val-1.0.0" if cal_available else None
    provenance = build_inference_provenance(
        model_name=model_name,
        model_version=resolved_version,
        encoder=encoder,
        checkpoint_path=checkpoint_path,
        decision_threshold=decision_threshold,
        threshold_selected_on=threshold_selected_on,
        threshold_selection_criterion=criterion_label,
        threshold_reference_split=ref_split,
        calibration_config=cal_cfg,
        calibration_version=cal_version,
        confidence_reason=confidence_payload.confidence_reason,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        dataset_id=target_dataset,
        dataset_revision=dataset_revision,
    )

    mean_pair_iou = (
        round(sum(pair_ious) / len(pair_ious), 6) if pair_ious else None
    )
    mean_pair_f1 = (
        round(sum(pair_f1s) / len(pair_f1s), 6) if pair_f1s else None
    )

    return ModelEvaluationReport(
        model_name=model_name,
        model_version=resolved_version,
        dataset_id=target_dataset,
        dataset_revision=dataset_revision,
        score_type=score_type,
        confidence_available=cal_available,
        display_mode=confidence_payload.display_mode,
        display_label=confidence_payload.display_label,
        decision_threshold=decision_threshold,
        threshold_selected_on=threshold_selected_on,
        threshold_objective=active_objective,
        threshold_on_calibrated=thresh_on_cal,
        calibration_method=cal_method_used,
        calibration_fitted_on=cal_fitted_on,
        calibration_fallback_used=cal_fallback_used,
        calibration_fallback_reason=cal_fallback_reason,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        test_pair_count=test_pair_count,
        valid_pixel_count=valid_count,
        positive_pixel_count=pos_count,
        negative_pixel_count=neg_count,
        positive_prevalence=round(_safe_div(pos_count, valid_count), 6),
        predicted_positive_rate=round(_safe_div(tp + fp, valid_count), 6),
        metrics=metrics,
        mean_pair_iou=mean_pair_iou,
        mean_pair_f1=mean_pair_f1,
        mean_raw_change_score=mean_raw,
        mean_calibrated_confidence=mean_cal,
        validation_calibration=val_report,
        test_raw_calibration_metrics=test_raw_cal,
        test_calibrated_calibration_metrics=test_cal_metrics,
        confidence_payload=confidence_payload,
        provenance=provenance,
        scope_limitation=scope_limitation,
    )


def _compute_pair_level_summaries(
    score_grids: Sequence[Any],
    target_grids: Sequence[Any],
    calibration: CalibrationResult | None,
    threshold: float,
    apply_cal: bool,
) -> tuple[list[float], list[float]]:
    pair_ious: list[float] = []
    pair_f1s: list[float] = []
    for s_grid, t_grid in zip(score_grids, target_grids):
        eval_s = _apply_calibration_fast(s_grid, calibration) if (apply_cal and calibration is not None) else s_grid
        tp, fp, tn, fn, _ = _confusion_counts_and_mean(eval_s, t_grid, threshold)
        pair_m = metrics_from_counts(tp, fp, tn, fn)
        pair_ious.append(pair_m.iou)
        pair_f1s.append(pair_m.f1)
    return pair_ious, pair_f1s


def _concat_vectors(vectors: Sequence[Any]) -> Any:
    if NUMPY_AVAILABLE and vectors and isinstance(vectors[0], np.ndarray):
        return np.concatenate(vectors)
    combined: list[Any] = []
    for vec in vectors:
        combined.extend(vec)
    return combined


def _evaluate_pair_grids(
    *,
    model_name: ModelName,
    model_version: str | None = None,
    val_pair_scores: Sequence[Any],
    val_pair_targets: Sequence[Any],
    test_pair_scores: Sequence[Any],
    test_pair_targets: Sequence[Any],
    ml_config: MLConfig,
    dataset_id: str,
    calibration_method: CalibrationMethod,
    threshold_objective: ThresholdObjective,
    candidate_thresholds: Sequence[float] | None,
    max_fpr: float | None,
    use_validation_threshold: bool,
    fixed_threshold: float,
    checkpoint_path: str | Path | None = None,
    encoder: str | None = None,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
) -> ModelEvaluationReport:
    flat_val_s = _concat_vectors(val_pair_scores) if val_pair_scores else None
    flat_val_t = _concat_vectors(val_pair_targets) if val_pair_targets else None
    flat_test_s = _concat_vectors(test_pair_scores)
    flat_test_t = _concat_vectors(test_pair_targets)

    report = evaluate_scores_on_held_out_split(
        model_name=model_name,
        model_version=model_version,
        test_scores=flat_test_s,
        test_targets=flat_test_t,
        val_scores=flat_val_s,
        val_targets=flat_val_t,
        test_pair_count=len(test_pair_scores),
        ml_config=ml_config,
        dataset_id=dataset_id,
        encoder=encoder,
        checkpoint_path=checkpoint_path,
        use_validation_threshold=use_validation_threshold,
        fixed_threshold=fixed_threshold,
        calibration_method=calibration_method,
        threshold_objective=threshold_objective,
        candidate_thresholds=candidate_thresholds,
        max_fpr=max_fpr,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )
    cal_res = report.validation_calibration.calibration if report.validation_calibration else None
    pair_ious, pair_f1s = _compute_pair_level_summaries(
        test_pair_scores,
        test_pair_targets,
        cal_res,
        report.decision_threshold,
        report.confidence_available and report.threshold_on_calibrated,
    )
    return report.model_copy(
        update={
            "mean_pair_iou": round(sum(pair_ious) / len(pair_ious), 6),
            "mean_pair_f1": round(sum(pair_f1s) / len(pair_f1s), 6),
        }
    )


def _comparison_deltas(
    rgb_report: ModelEvaluationReport,
    siamese_report: ModelEvaluationReport | None,
) -> dict[str, float] | None:
    if siamese_report is None:
        return None
    a = siamese_report.metrics
    b = rgb_report.metrics
    return {
        "iou_delta": round(a.iou - b.iou, 6),
        "precision_delta": round(a.precision - b.precision, 6),
        "recall_delta": round(a.recall - b.recall, 6),
        "f1_delta": round(a.f1 - b.f1, 6),
        "false_positive_rate_delta": round(a.false_positive_rate - b.false_positive_rate, 6),
    }


def compare_models_on_held_out_scores(
    *,
    rgb_val_scores: Sequence[float] | Any,
    rgb_val_targets: Sequence[bool | int] | Any,
    rgb_test_scores: Sequence[float] | Any,
    rgb_test_targets: Sequence[bool | int] | Any,
    siamese_val_scores: Sequence[float] | Any | None = None,
    siamese_val_targets: Sequence[bool | int] | Any | None = None,
    siamese_test_scores: Sequence[float] | Any | None = None,
    siamese_test_targets: Sequence[bool | int] | Any | None = None,
    siamese_unavailable_reason: str | None = None,
    siamese_checkpoint_path: str | Path | None = None,
    split_counts: dict[str, int] | None = None,
    linked_groups: int | None = None,
    zero_split_leakage_verified: bool = True,
    ml_config: MLConfig | None = None,
    dataset_id: str | None = None,
    calibration_method: CalibrationMethod = "platt",
    threshold_objective: ThresholdObjective = "f1",
    candidate_thresholds: Sequence[float] | None = None,
    max_fpr: float | None = None,
    test_pair_count: int = 1,
) -> HeldOutComparisonReport:
    """Compare RGB-diff baseline and optional Siamese U-Net on the same held-out test split."""
    cfg = ml_config or default_ml_config()
    target_dataset = dataset_id or cfg.primary_split.dataset_id
    ensure_dataset_permitted(cfg, target_dataset, purpose="evaluation")
    revision, limitation = _lookup_dataset_metadata(cfg, target_dataset)

    rgb_report = evaluate_scores_on_held_out_split(
        model_name="rgb_diff_baseline",
        test_scores=rgb_test_scores,
        test_targets=rgb_test_targets,
        val_scores=rgb_val_scores,
        val_targets=rgb_val_targets,
        test_pair_count=test_pair_count,
        ml_config=cfg,
        dataset_id=target_dataset,
        calibration_method=calibration_method,
        threshold_objective=threshold_objective,
        candidate_thresholds=candidate_thresholds,
        max_fpr=max_fpr,
    )

    siamese_report: ModelEvaluationReport | None = None
    siamese_available = (
        siamese_test_scores is not None
        and siamese_test_targets is not None
        and siamese_val_scores is not None
        and siamese_val_targets is not None
    )
    resolved_unavailable_reason = siamese_unavailable_reason
    if siamese_available:
        siamese_report = evaluate_scores_on_held_out_split(
            model_name="siamese_unet_resnet34",
            encoder=cfg.model.encoder,
            checkpoint_path=siamese_checkpoint_path,
            test_scores=siamese_test_scores,
            test_targets=siamese_test_targets,
            val_scores=siamese_val_scores,
            val_targets=siamese_val_targets,
            test_pair_count=test_pair_count,
            ml_config=cfg,
            dataset_id=target_dataset,
            calibration_method=calibration_method,
            threshold_objective=threshold_objective,
            candidate_thresholds=candidate_thresholds,
            max_fpr=max_fpr,
        )
        resolved_unavailable_reason = None
    elif not resolved_unavailable_reason:
        resolved_unavailable_reason = (
            "Siamese U-Net predictions unavailable; reporting RGB difference baseline only."
        )

    counts = split_counts or {
        "train": cfg.primary_split.train_pairs,
        "val": cfg.primary_split.val_pairs,
        "test": cfg.primary_split.test_pairs,
    }
    return HeldOutComparisonReport(
        dataset_id=target_dataset,
        dataset_revision=revision,
        split_counts=counts,
        linked_groups=linked_groups,
        zero_split_leakage_verified=zero_split_leakage_verified,
        isolated_from_brazil_sites=True,
        rgb_diff_baseline=rgb_report,
        siamese_unet=siamese_report,
        siamese_available=siamese_available,
        siamese_unavailable_reason=resolved_unavailable_reason,
        comparison_summary=_comparison_deltas(rgb_report, siamese_report),
        scope_limitation=limitation,
    )


def _open_pair_arrays(
    pair: DatasetPair,
    read_bytes,
) -> tuple[Any, Any, Any]:
    """Decode (before_rgb, after_rgb, binary_target) for a manifest pair."""
    with Image.open(io.BytesIO(read_bytes(pair.path_a))) as im_a:
        arr_a = im_a.convert("RGB")
    with Image.open(io.BytesIO(read_bytes(pair.path_b))) as im_b:
        arr_b = im_b.convert("RGB")
    with Image.open(io.BytesIO(read_bytes(pair.path_label))) as im_l:
        arr_l = im_l.convert("L")

    if NUMPY_AVAILABLE:
        a_np = np.asarray(arr_a, dtype=np.float32)
        b_np = np.asarray(arr_b, dtype=np.float32)
        l_np = (np.asarray(arr_l, dtype=np.uint8) >= 128).astype(np.int64)
        if a_np.shape != b_np.shape or a_np.shape[:2] != l_np.shape:
            raise ValueError(
                f"Misaligned image/label dimensions in pair '{pair.pair_id}': "
                f"A={a_np.shape}, B={b_np.shape}, label={l_np.shape}"
            )
        return a_np, b_np, l_np

    if arr_a.size != arr_b.size or arr_a.size != arr_l.size:
        raise ValueError(f"Misaligned image/label dimensions in pair '{pair.pair_id}'")
    raw_a = arr_a.tobytes()
    raw_b = arr_b.tobytes()
    raw_l = arr_l.tobytes()
    pixels_a = [(raw_a[i], raw_a[i + 1], raw_a[i + 2]) for i in range(0, len(raw_a), 3)]
    pixels_b = [(raw_b[i], raw_b[i + 1], raw_b[i + 2]) for i in range(0, len(raw_b), 3)]
    labels = [1 if v >= 128 else 0 for v in raw_l]
    return pixels_a, pixels_b, labels


def _window_sums(values: Any) -> Any:
    """Sum clipped 5x5 windows using a zero-bordered integral image."""
    h, w = values.shape[:2]
    integral = np.zeros((h + 1, w + 1, *values.shape[2:]), dtype=np.float64)
    integral[1:, 1:] = values.cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    y, x = np.ogrid[:h, :w]
    top, bottom = np.maximum(y - 2, 0), np.minimum(y + 3, h)
    left, right = np.maximum(x - 2, 0), np.minimum(x + 3, w)
    return (integral[bottom, right] - integral[top, right]
            - integral[bottom, left] + integral[top, left])


def rgb_pair_scores(
    before: Any, after: Any, *, scorer: RGBScorer = "rgb_diff_baseline",
    valid_mask: Any = None,
) -> Any:
    """Return flat raw scores for aligned NumPy grids. Exclude masked centres from metrics."""
    if not NUMPY_AVAILABLE:
        raise RuntimeError("Array scoring requires NumPy")
    a, b = np.asarray(before), np.asarray(after)
    if a.ndim != 3 or a.shape != b.shape or a.shape[2] < 3 or not a.size:
        raise ValueError("Expected aligned, nonempty RGB grids")
    valid = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid is not None and valid.shape != a.shape[:2]:
        raise ValueError("valid_mask must match image dimensions")
    if scorer == "rgb_diff_baseline":
        return _rgb_diff_pair_scores(a[..., :3].astype(float), b[..., :3].astype(float))
    if scorer != "rgb_signed_5x5":
        raise ValueError(f"Unknown RGB scorer: {scorer}")
    if valid is None:
        valid = np.ones(a.shape[:2], dtype=bool)
    delta = np.subtract(b[..., :3], a[..., :3], dtype=np.float64)
    delta[~valid] = 0
    counts = _window_sums(valid)
    means = _window_sums(delta) / np.maximum(counts, 1)[..., None]
    means[~valid] = 0
    return np.clip(np.linalg.norm(means, axis=2) / _MAX_RGB_EUCLIDEAN, 0, 1).ravel()


def _rgb_diff_pair_scores(before: Any, after: Any) -> Any:
    """Compute per-pixel normalized Euclidean RGB difference in [0.0, 1.0]."""
    if NUMPY_AVAILABLE and isinstance(before, np.ndarray):
        diff = after - before
        dist = np.sqrt(np.sum(diff * diff, axis=2, dtype=np.float64))
        return np.clip(dist / _MAX_RGB_EUCLIDEAN, 0.0, 1.0).ravel()

    scores: list[float] = []
    for p_a, p_b in zip(before, after):
        dr = float(p_b[0]) - float(p_a[0])
        dg = float(p_b[1]) - float(p_a[1])
        db = float(p_b[2]) - float(p_a[2])
        dist = math.sqrt((dr * dr) + (dg * dg) + (db * db))
        scores.append(min(1.0, max(0.0, dist / _MAX_RGB_EUCLIDEAN)))
    return scores


class GroupedValidation:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        before, after, mask = self.dataset[index]
        return {
            "before": before,
            "after": after,
            "mask": mask,
            "group_id": self.dataset.pairs[index].group_id,
        }


def _make_pair_byte_reader(manifest: DatasetSplitManifest):
    """Return a context-aware pair byte reader for zip or extracted folder manifests."""
    source = Path(manifest.source_path)
    if source.is_file() and source.suffix.lower() == ".zip":
        archive = zipfile.ZipFile(source, "r")
        return archive, archive.read
    return None, lambda rel_or_abs: Path(rel_or_abs).read_bytes()


if TORCH_AVAILABLE:

    class _ManifestPairDataset(Dataset):
        """Lightweight PyTorch dataset over a split of :class:`DatasetPair` records."""

        def __init__(self, pairs: Sequence[DatasetPair], read_bytes) -> None:
            self.pairs = list(pairs)
            self._payloads: list[tuple[bytes, bytes, bytes]] = [
                (
                    read_bytes(p.path_a),
                    read_bytes(p.path_b),
                    read_bytes(p.path_label),
                )
                for p in self.pairs
            ]

        def __len__(self) -> int:
            return len(self._payloads)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            raw_a, raw_b, raw_l = self._payloads[idx]
            with Image.open(io.BytesIO(raw_a)) as im_a:
                rgb_a = im_a.convert("RGB")
            with Image.open(io.BytesIO(raw_b)) as im_b:
                rgb_b = im_b.convert("RGB")
            with Image.open(io.BytesIO(raw_l)) as im_l:
                lbl = im_l.convert("L")

            if NUMPY_AVAILABLE:
                t_a = torch.from_numpy(
                    np.asarray(rgb_a, dtype=np.float32).transpose(2, 0, 1) / 255.0
                )
                t_b = torch.from_numpy(
                    np.asarray(rgb_b, dtype=np.float32).transpose(2, 0, 1) / 255.0
                )
                t_l = torch.from_numpy(
                    (np.asarray(lbl, dtype=np.uint8) >= 128).astype(np.float32)
                ).unsqueeze(0)
                return t_a, t_b, t_l

            w, h = rgb_a.size
            t_a = torch.tensor(list(rgb_a.tobytes()), dtype=torch.float32).view(h, w, 3).permute(2, 0, 1) / 255.0
            t_b = torch.tensor(list(rgb_b.tobytes()), dtype=torch.float32).view(h, w, 3).permute(2, 0, 1) / 255.0
            t_l = (torch.tensor(list(lbl.tobytes()), dtype=torch.float32).view(1, h, w) >= 128.0).float()
            return t_a, t_b, t_l


@torch.no_grad() if TORCH_AVAILABLE else (lambda fn: fn)
def _collect_siamese_pair_scores(
    model: Any,
    loader: Any,
    device: str,
) -> tuple[list[Any], list[Any]]:
    model.eval()
    score_vectors: list[Any] = []
    target_vectors: list[Any] = []
    for before, after, mask in loader:
        before_d = before.to(device=device, dtype=torch.float32)
        after_d = after.to(device=device, dtype=torch.float32)
        probs = model.predict_raw_score_map(before_d, after_d).detach().cpu()
        masks_cpu = (mask >= 0.5).cpu()
        for idx in range(probs.shape[0]):
            p_arr = probs[idx, 0].numpy().astype(np.float64).ravel() if NUMPY_AVAILABLE else probs[idx, 0].reshape(-1).tolist()
            m_arr = masks_cpu[idx, 0].numpy().astype(np.int64).ravel() if NUMPY_AVAILABLE else masks_cpu[idx, 0].reshape(-1).to(torch.int64).tolist()
            score_vectors.append(p_arr)
            target_vectors.append(m_arr)
    return score_vectors, target_vectors


def evaluate_forest_change_benchmark(
    source_path: Path | str | None = None,
    *,
    manifest: DatasetSplitManifest | None = None,
    ml_config: MLConfig | None = None,
    expected_counts: tuple[int, int, int] | None = FOREST_CHANGE_SPLIT_COUNTS,
    expected_groups: int | None = FOREST_CHANGE_LINKED_GROUPS,
    include_siamese: bool = True,
    siamese_model: Any | None = None,
    checkpoint_path: str | Path | None = None,
    train_siamese_if_missing: bool = False,
    train_config: TrainingConfig | None = None,
    batch_size: int = 4,
    calibration_method: CalibrationMethod = "platt",
    threshold_objective: ThresholdObjective = "f1",
    candidate_thresholds: Sequence[float] | None = None,
    max_fpr: float | None = None,
) -> HeldOutComparisonReport:
    """Run group-isolated held-out benchmark evaluation on Forest-Change (P3-T4).

    Verifies dataset permissions and split isolation first, tunes thresholds and
    calibration strictly on ``val``, and evaluates held-out IoU, precision, recall,
    F1, and false-positive rate once on ``test`` for ``rgb_diff_baseline`` and
    optional ``siamese_unet_resnet34``.
    """
    if train_config is not None and train_config.validation_only:
        raise ValueError("Held-out evaluation disabled. Use scripts.compare_selectors for validation only.")
    cfg = ml_config or default_ml_config()
    if manifest is None:
        if source_path is None:
            raise ValueError("Either source_path or manifest must be provided")
        target_counts = expected_counts or FOREST_CHANGE_SPLIT_COUNTS
        manifest = load_group_isolated_forest_change_manifest(
            source_path,
            dataset_id=cfg.primary_split.dataset_id,
            target_counts=target_counts,
            expected_groups=expected_groups,
        )

    ensure_dataset_permitted(cfg, manifest.dataset_id, purpose="evaluation")
    revision, limitation = _lookup_dataset_metadata(cfg, manifest.dataset_id)

    ctx, read_bytes = _make_pair_byte_reader(manifest)
    try:
        # Ensure every pair has A/B SHA-256 hashes so split isolation cannot be bypassed.
        hydrated_splits = {}
        needs_hydration = any(
            not pair.sha256_a or not pair.sha256_b
            for split_pairs in manifest.splits.values()
            for pair in split_pairs
        )
        if needs_hydration:
            import hashlib

            for split_name, split_pairs in manifest.splits.items():
                hydrated_splits[split_name] = [
                    DatasetPair(
                        pair_id=pair.pair_id,
                        split=pair.split,
                        group_id=pair.group_id,
                        path_a=pair.path_a,
                        path_b=pair.path_b,
                        path_label=pair.path_label,
                        sha256_a=pair.sha256_a
                        or hashlib.sha256(read_bytes(pair.path_a)).hexdigest(),
                        sha256_b=pair.sha256_b
                        or hashlib.sha256(read_bytes(pair.path_b)).hexdigest(),
                    )
                    for pair in split_pairs
                ]
            manifest = DatasetSplitManifest(
                dataset_id=manifest.dataset_id,
                source_path=manifest.source_path,
                splits=hydrated_splits,
                linked_groups=manifest.linked_groups,
                group_map_provided=manifest.group_map_provided,
                isolated_from_brazil_sites=manifest.isolated_from_brazil_sites,
            )

        verify_split_isolation(
            manifest,
            expected_counts=expected_counts,
            expected_groups=expected_groups,
            require_zero_hash_overlap=True,
        )
        rgb_val_scores: list[Any] = []
        rgb_val_targets: list[Any] = []
        for pair in manifest.splits["val"]:
            arr_a, arr_b, arr_l = _open_pair_arrays(pair, read_bytes)
            rgb_val_scores.append(_rgb_diff_pair_scores(arr_a, arr_b))
            rgb_val_targets.append(arr_l.ravel() if NUMPY_AVAILABLE and isinstance(arr_l, np.ndarray) else arr_l)

        rgb_test_scores: list[Any] = []
        rgb_test_targets: list[Any] = []
        for pair in manifest.splits["test"]:
            arr_a, arr_b, arr_l = _open_pair_arrays(pair, read_bytes)
            rgb_test_scores.append(_rgb_diff_pair_scores(arr_a, arr_b))
            rgb_test_targets.append(arr_l.ravel() if NUMPY_AVAILABLE and isinstance(arr_l, np.ndarray) else arr_l)

        rgb_report = _evaluate_pair_grids(
            model_name="rgb_diff_baseline",
            val_pair_scores=rgb_val_scores,
            val_pair_targets=rgb_val_targets,
            test_pair_scores=rgb_test_scores,
            test_pair_targets=rgb_test_targets,
            ml_config=cfg,
            dataset_id=manifest.dataset_id,
            calibration_method=calibration_method,
            threshold_objective=threshold_objective,
            candidate_thresholds=candidate_thresholds,
            max_fpr=max_fpr,
            use_validation_threshold=True,
            fixed_threshold=cfg.calibration.decision_threshold,
        )

        siamese_report: ModelEvaluationReport | None = None
        siamese_available = False
        siamese_unavailable_reason: str | None = None

        if not include_siamese:
            siamese_unavailable_reason = (
                "Siamese U-Net evaluation disabled by caller; showing RGB difference baseline only."
            )
        elif siamese_model is None and not (TORCH_AVAILABLE and TORCHVISION_AVAILABLE):
            if not cfg.model.rgb_fallback_enabled:
                _require_torch()
                raise RuntimeError("torchvision is required when rgb_fallback_enabled=False.")
            missing = "PyTorch" if not TORCH_AVAILABLE else "torchvision"
            siamese_unavailable_reason = (
                f"{missing} unavailable; reporting RGB difference baseline only."
            )
        else:
            tcfg = train_config or TrainingConfig()
            resolved_device = resolve_device(tcfg.device)
            resolved_ckpt = checkpoint_path or tcfg.checkpoint_path
            net = siamese_model

            if net is None and resolved_ckpt is not None and Path(resolved_ckpt).is_file():
                net = load_siamese_checkpoint(
                    resolved_ckpt,
                    in_channels=cfg.model.input_channels,
                    device=resolved_device,
                )
            elif net is None and train_siamese_if_missing:
                ensure_dataset_permitted(cfg, manifest.dataset_id, purpose="training")
                train_ds = _ManifestPairDataset(manifest.splits["train"], read_bytes)
                val_ds = _ManifestPairDataset(manifest.splits["val"], read_bytes)
                if tcfg.selector == "group_oof":
                    val_ds = GroupedValidation(val_ds)
                train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
                val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
                if resolved_ckpt is not None:
                    run_training_pipeline(
                        train_loader,
                        val_loader,
                        ml_config=cfg,
                        train_config=tcfg.model_copy(
                            update={"checkpoint_path": str(resolved_ckpt)}
                        ),
                        test_loader=None,
                        dataset_id=manifest.dataset_id,
                    )
                    net = load_siamese_checkpoint(
                        resolved_ckpt,
                        in_channels=cfg.model.input_channels,
                        device=resolved_device,
                    )
                else:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        tmp_ckpt = Path(tmpdir) / "siamese_eval_tmp.pt"
                        run_training_pipeline(
                            train_loader,
                            val_loader,
                            ml_config=cfg,
                            train_config=tcfg.model_copy(
                                update={"checkpoint_path": str(tmp_ckpt)}
                            ),
                            test_loader=None,
                            dataset_id=manifest.dataset_id,
                        )
                        net = load_siamese_checkpoint(
                            tmp_ckpt,
                            in_channels=cfg.model.input_channels,
                            device=resolved_device,
                        )
            elif net is None:
                siamese_unavailable_reason = (
                    "No Siamese U-Net model or checkpoint provided and train_siamese_if_missing=False; "
                    "reporting RGB difference baseline only."
                )

            if net is not None:
                val_ds = _ManifestPairDataset(manifest.splits["val"], read_bytes)
                test_ds = _ManifestPairDataset(manifest.splits["test"], read_bytes)
                val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
                test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
                s_val_scores, s_val_targets = _collect_siamese_pair_scores(
                    net, val_loader, resolved_device
                )
                s_test_scores, s_test_targets = _collect_siamese_pair_scores(
                    net, test_loader, resolved_device
                )
                siamese_report = _evaluate_pair_grids(
                    model_name="siamese_unet_resnet34",
                    model_version=getattr(net, "model_version", None),
                    val_pair_scores=s_val_scores,
                    val_pair_targets=s_val_targets,
                    test_pair_scores=s_test_scores,
                    test_pair_targets=s_test_targets,
                    ml_config=cfg,
                    dataset_id=manifest.dataset_id,
                    calibration_method=calibration_method,
                    threshold_objective=threshold_objective,
                    candidate_thresholds=candidate_thresholds,
                    max_fpr=max_fpr,
                    use_validation_threshold=True,
                    fixed_threshold=tcfg.decision_threshold,
                    checkpoint_path=resolved_ckpt if resolved_ckpt and Path(resolved_ckpt).is_file() else None,
                    encoder=cfg.model.encoder,
                )
                siamese_available = True
                siamese_unavailable_reason = None
    finally:
        if ctx is not None:
            ctx.close()

    return HeldOutComparisonReport(
        dataset_id=manifest.dataset_id,
        dataset_revision=revision,
        split_counts={
            "train": len(manifest.splits.get("train", ())),
            "val": len(manifest.splits.get("val", ())),
            "test": len(manifest.splits.get("test", ())),
        },
        linked_groups=manifest.linked_groups if manifest.linked_groups > 0 else None,
        zero_split_leakage_verified=True,
        isolated_from_brazil_sites=manifest.isolated_from_brazil_sites,
        rgb_diff_baseline=rgb_report,
        siamese_unet=siamese_report,
        siamese_available=siamese_available,
        siamese_unavailable_reason=siamese_unavailable_reason,
        comparison_summary=_comparison_deltas(rgb_report, siamese_report),
        scope_limitation=limitation,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to run the Phase 3 Task 4 held-out Forest-Change evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate RGB-diff and Siamese U-Net on held-out Forest-Change test split."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/Forest-Change/Forest-Change-dataset.zip"),
        help="Path to Forest-Change zip archive or extracted folder.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional Siamese U-Net checkpoint path (loaded if present, saved if --train-siamese).",
    )
    parser.add_argument(
        "--train-siamese",
        action="store_true",
        help="Train Siamese U-Net on the train split if no checkpoint exists.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument(
        "--calibration-method",
        choices=("none", "platt", "isotonic", "temperature"),
        default="platt",
    )
    parser.add_argument(
        "--objective",
        choices=("f1", "iou", "youden_j"),
        default="f1",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON HeldOutComparisonReport.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = evaluate_forest_change_benchmark(
        args.dataset,
        include_siamese=args.train_siamese or (args.checkpoint is not None and args.checkpoint.is_file()),
        checkpoint_path=args.checkpoint,
        train_siamese_if_missing=args.train_siamese,
        train_config=TrainingConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            pos_weight=args.pos_weight,
            checkpoint_path=str(args.checkpoint) if args.checkpoint else None,
        ),
        batch_size=args.batch_size,
        calibration_method=args.calibration_method,
        threshold_objective=args.objective,
    )
    print(report.to_markdown())
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
