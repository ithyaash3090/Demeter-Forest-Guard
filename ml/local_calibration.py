"""Unseen-region/season local calibration, release-gate validation, error slices, and immutable model cards.

Implements Issue #159:
- Evaluates calibration and threshold reliability on unseen regions and seasons
  while fitting calibration parameters and decision thresholds strictly on
  validation data (``split == "val"``).
- Enforces an independent held-out test release gate before allowing
  ``case_confidence_enabled=True``; any missing test, split/region/season
  leakage, or metric failure fails closed to raw change scores.
- Generates structured error-slice breakdowns (region, season, region x season,
  visibility tier, and land-cover strata) and uncertainty summaries (ECE, MCE,
  Brier skill score, predictive entropy, uncertain margin fraction, seeded
  sample-level bootstrap intervals, source date bounds, and missing inputs).
- Defines an executable fallback policy that preserves the mandatory RGB
  baseline, routes low-visibility tiles to clearer imagery, never auto-dismisses
  empty masks, and forbids any inference of illegality.
- Produces and verifies a SHA-256 content-addressed immutable model card.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ml.calibration import (
    CalibrationMethod,
    CalibrationMetrics,
    CalibrationParameters,
    CalibrationResult,
    ThresholdObjective,
    ValidationCalibrationReport,
    apply_calibration,
    compute_calibration_metrics,
    run_validation_calibration_pipeline,
)
from ml.confidence import ConfidenceDisplayPayload, resolve_confidence_availability
from ml.config import ThresholdAndCalibrationConfig
from ml.provenance import (
    MODEL_VERSIONS,
    InferenceProvenance,
    build_inference_provenance,
)
from ml.siamese_unet import BinaryChangeMetrics, metrics_from_counts

SplitName = Literal["train", "val", "test"]
QueueRecommendation = Literal["ranked", "needs_clearer_imagery", "open_review"]

NON_ILLEGALITY_STATEMENT = (
    "Change scores, calibrated probabilities, and RGB baselines indicate physical or "
    "spectral surface differences only; they never establish illegality, which requires "
    "independent external evidence."
)

PRIVATE_DATA_NOTICE = (
    "Private field annotations, raw satellite scenes, and binary model weights are "
    "excluded from Git artifacts; only aggregate metrics, calibration parameters, and "
    "provenance digests are published."
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".tif", ".tiff")
_DEFAULT_VISIBILITY_CUTOFF = 0.70
_MARGIN_HALF_WIDTH = 0.10


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _contains_local_path_or_weight(value: str) -> bool:
    lowered = value.strip().lower()
    if "/" in lowered or "\\" in lowered:
        # Allow explicit URLs in documentation references, reject local paths.
        if not lowered.startswith(("https://", "http://")):
            return True
    return any(lowered.endswith(suffix) for suffix in _FORBIDDEN_WEIGHT_SUFFIXES)


def _binary_entropy_bits(prob: float) -> float:
    p = min(max(prob, 1e-12), 1.0 - 1e-12)
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _confusion_counts(
    probs: Sequence[float],
    labels: Sequence[int],
    threshold: float,
) -> tuple[int, int, int, int]:
    tp = fp = tn = fn = 0
    for prob, label in zip(probs, labels):
        pred = prob >= threshold
        if pred and label == 1:
            tp += 1
        elif pred and label == 0:
            fp += 1
        elif not pred and label == 1:
            fn += 1
        else:
            tn += 1
    return tp, fp, tn, fn


def _mce_from_metrics(metrics: CalibrationMetrics) -> float:
    gaps = [
        abs(b.mean_predicted - b.empirical_positive_rate)
        for b in metrics.reliability_bins
        if b.count > 0
        and b.mean_predicted is not None
        and b.empirical_positive_rate is not None
    ]
    return round(max(gaps, default=0.0), 6)


def _brier_skill_score(brier_score: float, positive_rate: float) -> float | None:
    climatology_brier = positive_rate * (1.0 - positive_rate)
    if climatology_brier <= 1e-12:
        return None
    return round(1.0 - (brier_score / climatology_brier), 6)


class CalibrationEvaluationSample(BaseModel):
    """Single region/season evaluation sample with pixel scores, targets, and gaps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    season: str = Field(min_length=1)
    split: SplitName
    acquired_dates: tuple[str, ...] = Field(min_length=1)
    raw_scores: tuple[float, ...] = Field(min_length=1)
    targets: tuple[int, ...] = Field(min_length=1)
    valid_mask: tuple[bool, ...] | None = None
    usable_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    missing_inputs: tuple[str, ...] = ()
    rgb_fallback_scores: tuple[float, ...] | None = None
    land_cover_strata: str = Field(default="unknown", min_length=1)

    @field_validator("sample_id", "region", "season", "land_cover_strata")
    @classmethod
    def _clean_identifier(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier fields must not be blank")
        if _contains_local_path_or_weight(cleaned):
            raise ValueError(f"Identifier must not reference a local path or weight file: {value!r}")
        return cleaned

    @field_validator("acquired_dates")
    @classmethod
    def _validate_dates(cls, dates: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for raw in dates:
            item = raw.strip()
            if not _ISO_DATE_RE.fullmatch(item):
                raise ValueError(f"acquired_dates must use YYYY-MM-DD format, got {raw!r}")
            cleaned.append(item)
        if cleaned != sorted(cleaned):
            raise ValueError("acquired_dates must be chronologically ordered")
        return tuple(cleaned)

    @field_validator("targets", mode="before")
    @classmethod
    def _coerce_binary_targets(cls, value: Any) -> tuple[int, ...]:
        if isinstance(value, (str, bytes)):
            raise ValueError("targets must be a sequence of binary values")
        out: list[int] = []
        for item in value:
            if isinstance(item, bool):
                out.append(1 if item else 0)
            elif item in (0, 1):
                out.append(int(item))
            else:
                raise ValueError(f"Target values must be binary (0/1/bool), got {item!r}")
        return tuple(out)

    @model_validator(mode="after")
    def _validate_alignment(self) -> CalibrationEvaluationSample:
        n = len(self.raw_scores)
        if len(self.targets) != n:
            raise ValueError(
                f"raw_scores ({n}) and targets ({len(self.targets)}) length mismatch"
            )
        if self.valid_mask is not None and len(self.valid_mask) != n:
            raise ValueError(
                f"valid_mask ({len(self.valid_mask)}) must match raw_scores ({n})"
            )
        if self.rgb_fallback_scores is not None and len(self.rgb_fallback_scores) != n:
            raise ValueError(
                f"rgb_fallback_scores ({len(self.rgb_fallback_scores)}) must match raw_scores ({n})"
            )
        for idx, score in enumerate(self.raw_scores):
            if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                raise ValueError(f"raw_scores[{idx}] must be finite in [0, 1], got {score!r}")
        if self.rgb_fallback_scores is not None:
            for idx, score in enumerate(self.rgb_fallback_scores):
                if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                    raise ValueError(
                        f"rgb_fallback_scores[{idx}] must be finite in [0, 1], got {score!r}"
                    )
        if self.usable_fraction is None:
            if self.valid_mask is None:
                object.__setattr__(self, "usable_fraction", 1.0)
            else:
                frac = round(sum(1 for flag in self.valid_mask if flag) / n, 6)
                object.__setattr__(self, "usable_fraction", frac)
        return self

    def valid_indices(self) -> list[int]:
        if self.valid_mask is None:
            return list(range(len(self.raw_scores)))
        return [idx for idx, ok in enumerate(self.valid_mask) if ok]


class SplitIsolationSummary(BaseModel):
    """Audit summary of split separation and unseen-region/season holdout integrity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_counts: dict[str, int]
    train_regions: tuple[str, ...]
    val_regions: tuple[str, ...]
    test_regions: tuple[str, ...]
    train_seasons: tuple[str, ...]
    val_seasons: tuple[str, ...]
    test_seasons: tuple[str, ...]
    overlapping_test_regions: tuple[str, ...]
    overlapping_test_seasons: tuple[str, ...]
    unseen_region_verified: bool
    unseen_season_verified: bool
    zero_sample_overlap_verified: bool


class ErrorSliceMetrics(BaseModel):
    """Classification and calibration metrics for one region/season/strata slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slice_type: str = Field(min_length=1)
    slice_key: str = Field(min_length=1)
    sample_count: int = Field(ge=1)
    valid_pixel_count: int = Field(ge=1)
    excluded_pixel_count: int = Field(ge=0)
    positive_rate: float = Field(ge=0.0, le=1.0)
    predicted_positive_rate: float = Field(ge=0.0, le=1.0)
    area_bias_ratio: float | None = Field(default=None, ge=0.0)
    classification: BinaryChangeMetrics
    calibration: CalibrationMetrics
    mean_predictive_entropy_bits: float = Field(ge=0.0, le=1.0)
    uncertain_margin_fraction: float = Field(ge=0.0, le=1.0)
    rgb_fallback_f1: float | None = Field(default=None, ge=0.0, le=1.0)


class BootstrapInterval(BaseModel):
    """Deterministic sample-cluster bootstrap 95% confidence interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_name: str = Field(min_length=1)
    estimate: float
    ci_lower_95: float
    ci_upper_95: float
    n_bootstrap: int = Field(ge=1)
    seed: int


class SourceDateSummary(BaseModel):
    """Observed acquisition date range and distinct dates across evaluated samples."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_acquired_date: str | None = None
    max_acquired_date: str | None = None
    distinct_dates_count: int = Field(ge=0)
    dates_by_split: dict[str, tuple[str, ...]]


class UncertaintyReport(BaseModel):
    """Reliability, epistemic spread, bootstrap CIs, missing inputs, and limitations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int = Field(ge=0)
    valid_pixel_count: int = Field(ge=0)
    excluded_pixel_count: int = Field(ge=0)
    mean_usable_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    low_visibility_sample_count: int = Field(ge=0)
    source_dates: SourceDateSummary
    missing_inputs_counts: dict[str, int]
    calibration_metrics: CalibrationMetrics | None = None
    max_calibration_error: float | None = Field(default=None, ge=0.0, le=1.0)
    brier_skill_score: float | None = None
    mean_predictive_entropy_bits: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertain_margin_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    regional_f1_range: tuple[float, float] | None = None
    regional_ece_range: tuple[float, float] | None = None
    seasonal_f1_range: tuple[float, float] | None = None
    seasonal_ece_range: tuple[float, float] | None = None
    bootstrap_intervals: tuple[BootstrapInterval, ...] = ()
    limitations: tuple[str, ...] = Field(min_length=1)


class ErrorSliceReport(BaseModel):
    """Multi-dimensional error-slice breakdown for independent test evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pooled_test_metrics: ErrorSliceMetrics | None = None
    by_region: tuple[ErrorSliceMetrics, ...] = ()
    by_season: tuple[ErrorSliceMetrics, ...] = ()
    by_region_season: tuple[ErrorSliceMetrics, ...] = ()
    by_visibility: tuple[ErrorSliceMetrics, ...] = ()
    by_land_cover_strata: tuple[ErrorSliceMetrics, ...] = ()
    worst_f1_slice: str | None = None
    worst_ece_slice: str | None = None


class FallbackTriggerRule(BaseModel):
    """Single deterministic fallback policy rule mapping a failure mode to action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trigger_id: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    action: str = Field(min_length=1)
    queue_state: QueueRecommendation
    confidence_available: Literal[False] = False
    preserves_rgb_fallback: Literal[True] = True


class FallbackPolicy(BaseModel):
    """Mandatory fail-closed fallback policy preserving RGB triage and safe review."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_version: str = Field(default="1.0.0", min_length=1)
    rgb_fallback_enabled: Literal[True] = True
    min_usable_fraction: float = Field(default=_DEFAULT_VISIBILITY_CUTOFF, ge=0.0, le=1.0)
    require_independent_test: Literal[True] = True
    empty_mask_auto_dismiss: Literal[False] = False
    non_illegality_statement: str = Field(default=NON_ILLEGALITY_STATEMENT, min_length=1)
    rules: tuple[FallbackTriggerRule, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _verify_non_illegality(self) -> FallbackPolicy:
        lowered = self.non_illegality_statement.lower()
        if "illegal" not in lowered:
            raise ValueError("FallbackPolicy must explicitly forbid any inference of illegality")
        return self


def default_fallback_policy(
    *,
    min_usable_fraction: float = _DEFAULT_VISIBILITY_CUTOFF,
) -> FallbackPolicy:
    """Return the canonical fail-closed fallback policy for Demeter local calibration."""
    return FallbackPolicy(
        min_usable_fraction=min_usable_fraction,
        rules=(
            FallbackTriggerRule(
                trigger_id="untested_region_or_season",
                condition="Target region or season lacks a passing independent held-out test.",
                action="Suppress calibrated probability; emit change_score_only with RGB fallback available.",
                queue_state="open_review",
            ),
            FallbackTriggerRule(
                trigger_id="release_gate_failed",
                condition="Calibration or detection release gate failed or was not executed.",
                action="Disable case confidence globally; fall back to raw change score.",
                queue_state="open_review",
            ),
            FallbackTriggerRule(
                trigger_id="low_usable_visibility",
                condition=f"Usable observation fraction < {min_usable_fraction:.2f} or follow-up C missing.",
                action="Route case to needs_clearer_imagery and disable calibrated confidence.",
                queue_state="needs_clearer_imagery",
            ),
            FallbackTriggerRule(
                trigger_id="missing_required_inputs_or_weights",
                condition="Primary model weights unavailable or required spectral/reference inputs missing.",
                action="Fall back to rgb_diff_baseline raw change score and log missing_inputs.",
                queue_state="open_review",
            ),
            FallbackTriggerRule(
                trigger_id="empty_change_mask",
                condition="Predicted binary change mask is empty on clear imagery.",
                action="Never auto-dismiss; keep case in open_review because empty masks cannot rule out loss.",
                queue_state="open_review",
            ),
        ),
    )


class ReleaseGateCriteria(BaseModel):
    """Explicit acceptance criteria required before enabling calibrated case confidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_test_samples: int = Field(default=2, ge=1)
    min_test_pixels: int = Field(default=40, ge=1)
    require_unseen_region: bool = True
    require_unseen_season: bool = True
    max_test_ece: float = Field(default=0.12, ge=0.0, le=1.0)
    max_test_brier: float = Field(default=0.20, ge=0.0, le=1.0)
    max_test_log_loss: float = Field(default=0.65, gt=0.0)
    min_test_brier_improvement: float = Field(default=0.0, ge=-1.0, le=1.0)
    min_test_f1: float = Field(default=0.50, ge=0.0, le=1.0)
    min_test_recall: float = Field(default=0.45, ge=0.0, le=1.0)
    max_test_fpr: float = Field(default=0.15, ge=0.0, le=1.0)
    min_slice_f1: float = Field(default=0.30, ge=0.0, le=1.0)
    require_rgb_fallback: Literal[True] = True


class GateCheckResult(BaseModel):
    """Individual release-gate verification outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_id: str = Field(min_length=1)
    passed: bool
    blocking: bool = True
    observed: str = Field(min_length=1)
    expected: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class ReleaseGateDecision(BaseModel):
    """Aggregate release-gate outcome governing ``case_confidence_enabled``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    case_confidence_enabled: bool
    blocking_failures: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    checks: tuple[GateCheckResult, ...] = Field(min_length=1)
    summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _enforce_fail_closed_gate(self) -> ReleaseGateDecision:
        if self.case_confidence_enabled != self.passed:
            raise ValueError("case_confidence_enabled must equal release gate passed status")
        if self.passed and self.blocking_failures:
            raise ValueError("Release gate cannot pass while blocking_failures is non-empty")
        if not self.passed and not self.blocking_failures:
            raise ValueError("Failed release gate must record at least one blocking_failure")
        return self


class ValidationCrossSliceStability(BaseModel):
    """Leave-one-region-out and leave-one-season-out calibration diagnostics on val only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split_used: Literal["val"] = "val"
    leave_one_region_out_ece: dict[str, float]
    leave_one_season_out_ece: dict[str, float]
    mean_cross_region_ece: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_cross_season_ece: float | None = Field(default=None, ge=0.0, le=1.0)


class CaseConfidenceEvaluation(BaseModel):
    """Runtime case confidence and queue decision under the active fallback policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    season: str = Field(min_length=1)
    active_model_name: str = Field(min_length=1)
    effective_score: float = Field(ge=0.0, le=1.0)
    queue_recommendation: QueueRecommendation
    triggered_rules: tuple[str, ...]
    confidence_payload: ConfidenceDisplayPayload
    non_illegality_statement: str = Field(default=NON_ILLEGALITY_STATEMENT, min_length=1)


class ImmutableModelCard(BaseModel):
    """SHA-256 content-addressed immutable model card for local calibration release."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    card_schema_version: str = Field(default="1.0.0", min_length=1)
    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    checkpoint_ref: str | None = None
    checkpoint_sha256: str | None = None
    provenance: InferenceProvenance
    case_confidence_enabled: bool
    calibration_fitted_on: Literal["none", "validation_only"]
    threshold_selected_on: Literal["validation_only", "baseline_heuristic"]
    calibration_method: CalibrationMethod
    decision_threshold: float = Field(ge=0.0, le=1.0)
    calibration_parameters: CalibrationParameters | None = None
    validation_report: ValidationCalibrationReport | None = None
    validation_stability: ValidationCrossSliceStability | None = None
    split_isolation: SplitIsolationSummary
    release_gate: ReleaseGateDecision
    release_criteria: ReleaseGateCriteria
    error_slices: ErrorSliceReport
    uncertainty_report: UncertaintyReport
    fallback_policy: FallbackPolicy
    dataset_boundaries: tuple[str, ...] = Field(min_length=1)
    limitations: tuple[str, ...] = Field(min_length=1)
    non_illegality_notice: str = Field(default=NON_ILLEGALITY_STATEMENT, min_length=1)
    private_data_notice: str = Field(default=PRIVATE_DATA_NOTICE, min_length=1)
    private_data_excluded: Literal[True] = True
    card_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("checkpoint_ref")
    @classmethod
    def _validate_checkpoint_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if "/" in cleaned or "\\" in cleaned:
            raise ValueError("checkpoint_ref must be a basename without path separators")
        return cleaned

    @field_validator("checkpoint_sha256", "card_sha256")
    @classmethod
    def _validate_hex_digest(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not _SHA256_RE.fullmatch(normalized):
            raise ValueError(f"Expected 64-char lowercase hex SHA-256 digest, got {value!r}")
        return normalized

    @model_validator(mode="after")
    def _verify_card_invariants_and_digest(self) -> ImmutableModelCard:
        if self.case_confidence_enabled != self.release_gate.case_confidence_enabled:
            raise ValueError("Model card case_confidence_enabled must match release_gate")
        if self.case_confidence_enabled:
            if self.calibration_fitted_on != "validation_only":
                raise ValueError("Enabled case confidence requires calibration_fitted_on='validation_only'")
            if self.threshold_selected_on != "validation_only":
                raise ValueError("Enabled case confidence requires threshold_selected_on='validation_only'")
            if not self.provenance.calibration.confidence_available:
                raise ValueError("Provenance confidence_available must be True when case confidence is enabled")
        else:
            if self.provenance.calibration.confidence_available:
                raise ValueError("Provenance confidence_available must be False when case confidence is disabled")
        if not self.fallback_policy.rgb_fallback_enabled:
            raise ValueError("RGB fallback must remain enabled in immutable model card")
        if "illegal" not in self.non_illegality_notice.lower():
            raise ValueError("non_illegality_notice must explicitly avoid any inference of illegality")
        expected = compute_model_card_sha256(self)
        if self.card_sha256 != expected:
            raise ValueError(
                f"ImmutableModelCard digest mismatch: got {self.card_sha256}, expected {expected}"
            )
        return self


def compute_model_card_sha256(card: ImmutableModelCard | dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest over all model card fields except ``card_sha256``."""
    payload = card.model_dump(mode="json") if isinstance(card, ImmutableModelCard) else dict(card)
    payload.pop("card_sha256", None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_immutable_model_card(card: ImmutableModelCard | dict[str, Any] | Path) -> ImmutableModelCard:
    """Load and cryptographically verify an immutable model card (fails closed on tampering)."""
    if isinstance(card, Path):
        raw = json.loads(card.read_text(encoding="utf-8"))
        return ImmutableModelCard.model_validate(raw, strict=False)
    if isinstance(card, dict):
        return ImmutableModelCard.model_validate(card, strict=False)
    expected = compute_model_card_sha256(card)
    if card.card_sha256 != expected:
        raise ValueError(f"ImmutableModelCard digest mismatch: {card.card_sha256} != {expected}")
    return ImmutableModelCard.model_validate(card.model_dump(mode="python"))


def _audit_split_isolation(samples: Sequence[CalibrationEvaluationSample]) -> SplitIsolationSummary:
    by_split: dict[SplitName, list[CalibrationEvaluationSample]] = {"train": [], "val": [], "test": []}
    seen_ids: dict[str, SplitName] = {}
    for sample in samples:
        prev = seen_ids.get(sample.sample_id)
        if prev is not None:
            raise ValueError(
                f"Duplicate sample_id {sample.sample_id!r} found across/within splits ({prev}, {sample.split})"
            )
        seen_ids[sample.sample_id] = sample.split
        by_split[sample.split].append(sample)

    train_regions = tuple(sorted({s.region for s in by_split["train"]}))
    val_regions = tuple(sorted({s.region for s in by_split["val"]}))
    test_regions = tuple(sorted({s.region for s in by_split["test"]}))

    train_seasons = tuple(sorted({s.season for s in by_split["train"]}))
    val_seasons = tuple(sorted({s.season for s in by_split["val"]}))
    test_seasons = tuple(sorted({s.season for s in by_split["test"]}))

    non_test_regions = set(train_regions) | set(val_regions)
    non_test_seasons = set(train_seasons) | set(val_seasons)
    overlapping_regions = tuple(sorted(set(test_regions) & non_test_regions))
    overlapping_seasons = tuple(sorted(set(test_seasons) & non_test_seasons))

    return SplitIsolationSummary(
        sample_counts={k: len(v) for k, v in by_split.items()},
        train_regions=train_regions,
        val_regions=val_regions,
        test_regions=test_regions,
        train_seasons=train_seasons,
        val_seasons=val_seasons,
        test_seasons=test_seasons,
        overlapping_test_regions=overlapping_regions,
        overlapping_test_seasons=overlapping_seasons,
        unseen_region_verified=bool(test_regions) and not overlapping_regions,
        unseen_season_verified=bool(test_seasons) and not overlapping_seasons,
        zero_sample_overlap_verified=True,
    )


def _extract_sample_vectors(
    samples: Sequence[CalibrationEvaluationSample],
    calibration: CalibrationResult | None = None,
) -> tuple[list[float], list[float], list[int], list[float]]:
    raw_all: list[float] = []
    eval_all: list[float] = []
    targets_all: list[int] = []
    rgb_all: list[float] = []
    has_rgb = all(s.rgb_fallback_scores is not None for s in samples) and bool(samples)

    for sample in samples:
        idxs = sample.valid_indices()
        if not idxs:
            continue
        raw_sub = [sample.raw_scores[i] for i in idxs]
        tgt_sub = [sample.targets[i] for i in idxs]
        raw_all.extend(raw_sub)
        targets_all.extend(tgt_sub)
        if calibration is not None and calibration.confidence_available:
            eval_all.extend(apply_calibration(raw_sub, calibration))
        else:
            eval_all.extend([round(_clamp01(x), 6) for x in raw_sub])
        if has_rgb and sample.rgb_fallback_scores is not None:
            rgb_all.extend(sample.rgb_fallback_scores[i] for i in idxs)
    return raw_all, eval_all, targets_all, rgb_all


def _compute_slice_metrics(
    slice_type: str,
    slice_key: str,
    samples: Sequence[CalibrationEvaluationSample],
    calibration: CalibrationResult | None,
    threshold: float,
    *,
    n_bins: int = 10,
) -> ErrorSliceMetrics:
    _, eval_scores, targets, rgb_scores = _extract_sample_vectors(samples, calibration)
    if not eval_scores:
        raise ValueError(f"Slice {slice_type}={slice_key} has zero valid pixels")

    total_pixels = sum(len(s.raw_scores) for s in samples)
    valid_pixels = len(eval_scores)
    excluded_pixels = total_pixels - valid_pixels
    tp, fp, tn, fn = _confusion_counts(eval_scores, targets, threshold)
    cls_metrics = metrics_from_counts(tp, fp, tn, fn)
    cal_metrics = compute_calibration_metrics(eval_scores, targets, n_bins=n_bins)

    actual_pos = tp + fn
    pred_pos = tp + fp
    area_bias = round(pred_pos / actual_pos, 6) if actual_pos > 0 else None
    entropy_mean = round(
        sum(_binary_entropy_bits(p) for p in eval_scores) / valid_pixels, 6
    )
    margin_frac = round(
        sum(1 for p in eval_scores if abs(p - threshold) <= _MARGIN_HALF_WIDTH) / valid_pixels,
        6,
    )

    rgb_f1: float | None = None
    if rgb_scores and len(rgb_scores) == len(targets):
        rtp, rfp, rtn, rfn = _confusion_counts(rgb_scores, targets, threshold)
        rgb_f1 = metrics_from_counts(rtp, rfp, rtn, rfn).f1

    return ErrorSliceMetrics(
        slice_type=slice_type,
        slice_key=slice_key,
        sample_count=len(samples),
        valid_pixel_count=valid_pixels,
        excluded_pixel_count=excluded_pixels,
        positive_rate=round(actual_pos / valid_pixels, 6),
        predicted_positive_rate=round(pred_pos / valid_pixels, 6),
        area_bias_ratio=area_bias,
        classification=cls_metrics,
        calibration=cal_metrics,
        mean_predictive_entropy_bits=entropy_mean,
        uncertain_margin_fraction=margin_frac,
        rgb_fallback_f1=rgb_f1,
    )


def _group_slices(
    samples: Sequence[CalibrationEvaluationSample],
    slice_type: str,
    key_fn: Any,
    calibration: CalibrationResult | None,
    threshold: float,
    *,
    n_bins: int = 10,
) -> tuple[ErrorSliceMetrics, ...]:
    grouped: dict[str, list[CalibrationEvaluationSample]] = defaultdict(list)
    for sample in samples:
        if sample.valid_indices():
            grouped[str(key_fn(sample))].append(sample)
    return tuple(
        _compute_slice_metrics(
            slice_type,
            key,
            grouped[key],
            calibration,
            threshold,
            n_bins=n_bins,
        )
        for key in sorted(grouped)
    )


def _compute_bootstrap_intervals(
    samples: Sequence[CalibrationEvaluationSample],
    calibration: CalibrationResult | None,
    threshold: float,
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
    n_bins: int = 10,
) -> tuple[BootstrapInterval, ...]:
    usable_samples = [s for s in samples if s.valid_indices()]
    if len(usable_samples) < 2:
        return ()

    _, pooled_scores, pooled_targets, _ = _extract_sample_vectors(usable_samples, calibration)
    tp, fp, tn, fn = _confusion_counts(pooled_scores, pooled_targets, threshold)
    pooled_cls = metrics_from_counts(tp, fp, tn, fn)
    pooled_cal = compute_calibration_metrics(pooled_scores, pooled_targets, n_bins=n_bins)

    per_sample: list[tuple[list[float], list[int]]] = []
    for sample in usable_samples:
        _, s_eval, s_tgt, _ = _extract_sample_vectors([sample], calibration)
        per_sample.append((s_eval, s_tgt))

    rng = random.Random(seed)
    f1_draws: list[float] = []
    brier_draws: list[float] = []
    ece_draws: list[float] = []
    n = len(per_sample)
    for _ in range(n_bootstrap):
        drawn_scores: list[float] = []
        drawn_targets: list[int] = []
        for _ in range(n):
            s_eval, s_tgt = per_sample[rng.randrange(n)]
            drawn_scores.extend(s_eval)
            drawn_targets.extend(s_tgt)
        dtp, dfp, dtn, dfn = _confusion_counts(drawn_scores, drawn_targets, threshold)
        f1_draws.append(metrics_from_counts(dtp, dfp, dtn, dfn).f1)
        dcal = compute_calibration_metrics(drawn_scores, drawn_targets, n_bins=n_bins)
        brier_draws.append(dcal.brier_score)
        ece_draws.append(dcal.ece)

    def _ci(name: str, point: float, draws: list[float]) -> BootstrapInterval:
        ordered = sorted(draws)
        lo_idx = max(0, int(math.floor(0.025 * (len(ordered) - 1))))
        hi_idx = min(len(ordered) - 1, int(math.ceil(0.975 * (len(ordered) - 1))))
        return BootstrapInterval(
            metric_name=name,
            estimate=round(point, 6),
            ci_lower_95=round(ordered[lo_idx], 6),
            ci_upper_95=round(ordered[hi_idx], 6),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    return (
        _ci("test_f1", pooled_cls.f1, f1_draws),
        _ci("test_brier_score", pooled_cal.brier_score, brier_draws),
        _ci("test_ece", pooled_cal.ece, ece_draws),
    )


def _validation_cross_slice_stability(
    val_samples: Sequence[CalibrationEvaluationSample],
    *,
    calibration_method: CalibrationMethod,
    min_samples: int,
    n_bins: int,
) -> ValidationCrossSliceStability | None:
    if len(val_samples) < 2:
        return None

    def _leave_one_out(key_fn: Any) -> dict[str, float]:
        groups = sorted({str(key_fn(s)) for s in val_samples})
        if len(groups) < 2:
            return {}
        out: dict[str, float] = {}
        for held_group in groups:
            fit_part = [s for s in val_samples if str(key_fn(s)) != held_group]
            eval_part = [s for s in val_samples if str(key_fn(s)) == held_group]
            fit_raw, _, fit_tgt, _ = _extract_sample_vectors(fit_part, None)
            eval_raw, _, eval_tgt, _ = _extract_sample_vectors(eval_part, None)
            if not fit_raw or not eval_raw:
                continue
            fit_report = run_validation_calibration_pipeline(
                fit_raw,
                fit_tgt,
                split="val",
                calibration_method=calibration_method,
                min_samples=min(min_samples, len(fit_raw)),
                n_bins=n_bins,
                require_improvement=False,
                allow_fallback=True,
            )
            eval_calibrated = apply_calibration(eval_raw, fit_report.calibration)
            out[held_group] = compute_calibration_metrics(
                eval_calibrated, eval_tgt, n_bins=n_bins
            ).ece
        return out

    region_ece = _leave_one_out(lambda s: s.region)
    season_ece = _leave_one_out(lambda s: s.season)
    return ValidationCrossSliceStability(
        leave_one_region_out_ece=region_ece,
        leave_one_season_out_ece=season_ece,
        mean_cross_region_ece=(
            round(sum(region_ece.values()) / len(region_ece), 6) if region_ece else None
        ),
        mean_cross_season_ece=(
            round(sum(season_ece.values()) / len(season_ece), 6) if season_ece else None
        ),
    )


def _build_source_dates(samples: Sequence[CalibrationEvaluationSample]) -> SourceDateSummary:
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    all_dates: set[str] = set()
    for sample in samples:
        for dt in sample.acquired_dates:
            by_split[sample.split].add(dt)
            all_dates.add(dt)
    ordered = sorted(all_dates)
    return SourceDateSummary(
        min_acquired_date=ordered[0] if ordered else None,
        max_acquired_date=ordered[-1] if ordered else None,
        distinct_dates_count=len(ordered),
        dates_by_split={k: tuple(sorted(v)) for k, v in by_split.items()},
    )


def validate_local_calibration_and_release(
    samples: Sequence[CalibrationEvaluationSample],
    *,
    model_id: str = "siamese_unet_resnet34",
    model_version: str | None = None,
    checkpoint_ref: str | None = None,
    checkpoint_sha256: str | None = None,
    calibration_method: CalibrationMethod = "platt",
    threshold_objective: ThresholdObjective = "f1",
    candidate_thresholds: Sequence[float] | None = None,
    max_val_fpr: float | None = None,
    min_calibration_samples: int = 20,
    n_bins: int = 10,
    criteria: ReleaseGateCriteria | None = None,
    fallback_policy: FallbackPolicy | None = None,
    dataset_boundaries: Sequence[str] | None = None,
    extra_limitations: Sequence[str] | None = None,
    bootstrap_resamples: int = 200,
    bootstrap_seed: int = 42,
) -> ImmutableModelCard:
    """Run validation-only calibration, independent test gate checks, and build an immutable model card."""
    resolved_criteria = criteria or ReleaseGateCriteria()
    resolved_policy = fallback_policy or default_fallback_policy()
    resolved_version = model_version or MODEL_VERSIONS.get(model_id, f"{model_id}-1.0.0")
    isolation = _audit_split_isolation(samples)
    source_dates = _build_source_dates(samples)

    val_samples = [s for s in samples if s.split == "val"]
    test_samples = [s for s in samples if s.split == "test"]
    val_raw, _, val_tgt, _ = _extract_sample_vectors(val_samples, None)

    val_report: ValidationCalibrationReport | None = None
    val_stability: ValidationCrossSliceStability | None = None
    if val_raw:
        val_report = run_validation_calibration_pipeline(
            val_raw,
            val_tgt,
            split="val",
            calibration_method=calibration_method,
            threshold_objective=threshold_objective,
            candidate_thresholds=candidate_thresholds,
            max_fpr=max_val_fpr,
            min_samples=min_calibration_samples,
            n_bins=n_bins,
            require_improvement=True,
            allow_fallback=True,
            threshold_on_calibrated=True,
        )
        val_stability = _validation_cross_slice_stability(
            val_samples,
            calibration_method=calibration_method,
            min_samples=min_calibration_samples,
            n_bins=n_bins,
        )

    active_cal = val_report.calibration if val_report is not None else None
    active_threshold = (
        val_report.threshold.decision_threshold if val_report is not None else 0.5
    )

    test_raw, test_eval, test_tgt, _ = _extract_sample_vectors(test_samples, active_cal)
    pooled_test: ErrorSliceMetrics | None = None
    by_region: tuple[ErrorSliceMetrics, ...] = ()
    by_season: tuple[ErrorSliceMetrics, ...] = ()
    by_region_season: tuple[ErrorSliceMetrics, ...] = ()
    by_visibility: tuple[ErrorSliceMetrics, ...] = ()
    by_strata: tuple[ErrorSliceMetrics, ...] = ()
    worst_f1_slice: str | None = None
    worst_ece_slice: str | None = None

    if test_eval:
        pooled_test = _compute_slice_metrics(
            "pooled", "test", test_samples, active_cal, active_threshold, n_bins=n_bins
        )
        by_region = _group_slices(
            test_samples, "region", lambda s: s.region, active_cal, active_threshold, n_bins=n_bins
        )
        by_season = _group_slices(
            test_samples, "season", lambda s: s.season, active_cal, active_threshold, n_bins=n_bins
        )
        by_region_season = _group_slices(
            test_samples,
            "region_season",
            lambda s: f"{s.region}::{s.season}",
            active_cal,
            active_threshold,
            n_bins=n_bins,
        )
        by_visibility = _group_slices(
            test_samples,
            "visibility",
            lambda s: (
                "clear_ge_70pct"
                if (s.usable_fraction or 0.0) >= resolved_policy.min_usable_fraction
                else "low_visibility_lt_70pct"
            ),
            active_cal,
            active_threshold,
            n_bins=n_bins,
        )
        by_strata = _group_slices(
            test_samples,
            "land_cover_strata",
            lambda s: s.land_cover_strata,
            active_cal,
            active_threshold,
            n_bins=n_bins,
        )
        named_slices = [*by_region, *by_season, *by_region_season]
        if named_slices:
            min_f1_item = min(named_slices, key=lambda item: item.classification.f1)
            max_ece_item = max(named_slices, key=lambda item: item.calibration.ece)
            worst_f1_slice = f"{min_f1_item.slice_type}:{min_f1_item.slice_key} (F1={min_f1_item.classification.f1:.4f})"
            worst_ece_slice = f"{max_ece_item.slice_type}:{max_ece_item.slice_key} (ECE={max_ece_item.calibration.ece:.4f})"

    error_slices = ErrorSliceReport(
        pooled_test_metrics=pooled_test,
        by_region=by_region,
        by_season=by_season,
        by_region_season=by_region_season,
        by_visibility=by_visibility,
        by_land_cover_strata=by_strata,
        worst_f1_slice=worst_f1_slice,
        worst_ece_slice=worst_ece_slice,
    )

    missing_counter: Counter[str] = Counter()
    low_vis_count = 0
    usable_fractions: list[float] = []
    target_samples = test_samples if test_samples else list(samples)
    for sample in target_samples:
        for item in sample.missing_inputs:
            missing_counter[item] += 1
        frac = sample.usable_fraction if sample.usable_fraction is not None else 1.0
        usable_fractions.append(frac)
        if frac < resolved_policy.min_usable_fraction:
            low_vis_count += 1

    raw_test_cal = (
        compute_calibration_metrics(test_raw, test_tgt, n_bins=n_bins) if test_raw else None
    )
    test_brier_gain = (
        round(raw_test_cal.brier_score - pooled_test.calibration.brier_score, 6)
        if (raw_test_cal is not None and pooled_test is not None)
        else None
    )

    limitations: list[str] = [
        "Thresholds and probability calibration are fitted exclusively on validation samples.",
        "Accuracy on evaluated slices does not establish accuracy in untested regions or seasons.",
        NON_ILLEGALITY_STATEMENT,
    ]
    if not test_samples:
        limitations.append(
            "No independent test samples were evaluated; case confidence remains disabled."
        )
    if missing_counter:
        limitations.append(
            f"Missing inputs observed across evaluated samples: {dict(sorted(missing_counter.items()))}."
        )
    if extra_limitations:
        limitations.extend(item.strip() for item in extra_limitations if item.strip())

    def _range(items: Sequence[ErrorSliceMetrics], getter: Any) -> tuple[float, float] | None:
        if not items:
            return None
        vals = [float(getter(item)) for item in items]
        return (round(min(vals), 6), round(max(vals), 6))

    uncertainty_report = UncertaintyReport(
        sample_count=len(target_samples),
        valid_pixel_count=(
            pooled_test.valid_pixel_count
            if pooled_test is not None
            else sum(len(s.valid_indices()) for s in target_samples)
        ),
        excluded_pixel_count=(
            pooled_test.excluded_pixel_count
            if pooled_test is not None
            else sum(len(s.raw_scores) - len(s.valid_indices()) for s in target_samples)
        ),
        mean_usable_fraction=(
            round(sum(usable_fractions) / len(usable_fractions), 6) if usable_fractions else None
        ),
        low_visibility_sample_count=low_vis_count,
        source_dates=source_dates,
        missing_inputs_counts=dict(sorted(missing_counter.items())),
        calibration_metrics=pooled_test.calibration if pooled_test is not None else None,
        max_calibration_error=_mce_from_metrics(pooled_test.calibration) if pooled_test is not None else None,
        brier_skill_score=(
            _brier_skill_score(pooled_test.calibration.brier_score, pooled_test.positive_rate)
            if pooled_test is not None
            else None
        ),
        mean_predictive_entropy_bits=(
            pooled_test.mean_predictive_entropy_bits if pooled_test is not None else None
        ),
        uncertain_margin_fraction=(
            pooled_test.uncertain_margin_fraction if pooled_test is not None else None
        ),
        regional_f1_range=_range(by_region, lambda m: m.classification.f1),
        regional_ece_range=_range(by_region, lambda m: m.calibration.ece),
        seasonal_f1_range=_range(by_season, lambda m: m.classification.f1),
        seasonal_ece_range=_range(by_season, lambda m: m.calibration.ece),
        bootstrap_intervals=(
            _compute_bootstrap_intervals(
                test_samples,
                active_cal,
                active_threshold,
                n_bootstrap=bootstrap_resamples,
                seed=bootstrap_seed,
                n_bins=n_bins,
            )
            if test_eval
            else ()
        ),
        limitations=tuple(dict.fromkeys(limitations)),
    )

    checks: list[GateCheckResult] = []
    checks.append(
        GateCheckResult(
            check_id="validation_calibration_available",
            passed=bool(val_report is not None and val_report.calibration.confidence_available),
            observed=(
                f"method={val_report.calibration.calibration_method}, "
                f"fallback={val_report.calibration.fallback_used}"
                if val_report is not None
                else "missing_validation_split"
            ),
            expected="validation_only calibration succeeded without fallback",
            detail=(
                "Validation calibration fitted cleanly."
                if (val_report is not None and val_report.calibration.confidence_available)
                else (
                    val_report.calibration.fallback_reason
                    if val_report is not None and val_report.calibration.fallback_reason
                    else "Validation split missing or empty."
                )
            ),
        )
    )

    enough_test = (
        len(test_samples) >= resolved_criteria.min_test_samples
        and pooled_test is not None
        and pooled_test.valid_pixel_count >= resolved_criteria.min_test_pixels
    )
    checks.append(
        GateCheckResult(
            check_id="independent_test_required",
            passed=enough_test,
            observed=(
                f"samples={len(test_samples)}, pixels={pooled_test.valid_pixel_count if pooled_test else 0}"
            ),
            expected=(
                f"samples>={resolved_criteria.min_test_samples}, "
                f"pixels>={resolved_criteria.min_test_pixels}"
            ),
            detail=(
                "Independent test set meets minimum sample and pixel counts."
                if enough_test
                else "Independent test set missing or below minimum size; case confidence blocked."
            ),
        )
    )

    if resolved_criteria.require_unseen_region:
        checks.append(
            GateCheckResult(
                check_id="unseen_region_holdout",
                passed=isolation.unseen_region_verified,
                observed=(
                    f"test={list(isolation.test_regions)}, overlap={list(isolation.overlapping_test_regions)}"
                ),
                expected="non-empty test regions disjoint from train/val regions",
                detail=(
                    "Test regions are unseen during training and validation."
                    if isolation.unseen_region_verified
                    else "Test split lacks unseen regions or overlaps train/val regions."
                ),
            )
        )

    if resolved_criteria.require_unseen_season:
        checks.append(
            GateCheckResult(
                check_id="unseen_season_holdout",
                passed=isolation.unseen_season_verified,
                observed=(
                    f"test={list(isolation.test_seasons)}, overlap={list(isolation.overlapping_test_seasons)}"
                ),
                expected="non-empty test seasons disjoint from train/val seasons",
                detail=(
                    "Test seasons are unseen during training and validation."
                    if isolation.unseen_season_verified
                    else "Test split lacks unseen seasons or overlaps train/val seasons."
                ),
            )
        )

    if pooled_test is not None:
        cal_ok = (
            pooled_test.calibration.ece <= resolved_criteria.max_test_ece
            and pooled_test.calibration.brier_score <= resolved_criteria.max_test_brier
            and pooled_test.calibration.log_loss <= resolved_criteria.max_test_log_loss
            and (test_brier_gain is not None and test_brier_gain >= resolved_criteria.min_test_brier_improvement)
        )
        checks.append(
            GateCheckResult(
                check_id="independent_test_calibration",
                passed=cal_ok,
                observed=(
                    f"ECE={pooled_test.calibration.ece:.4f}, "
                    f"Brier={pooled_test.calibration.brier_score:.4f}, "
                    f"LogLoss={pooled_test.calibration.log_loss:.4f}, "
                    f"BrierGain={test_brier_gain:+.4f}"
                ),
                expected=(
                    f"ECE<={resolved_criteria.max_test_ece}, "
                    f"Brier<={resolved_criteria.max_test_brier}, "
                    f"LogLoss<={resolved_criteria.max_test_log_loss}, "
                    f"BrierGain>={resolved_criteria.min_test_brier_improvement}"
                ),
                detail=(
                    "Independent test calibration satisfies all reliability thresholds."
                    if cal_ok
                    else "Independent test calibration failed reliability thresholds."
                ),
            )
        )

        det_ok = (
            pooled_test.classification.f1 >= resolved_criteria.min_test_f1
            and pooled_test.classification.recall >= resolved_criteria.min_test_recall
            and pooled_test.classification.false_positive_rate <= resolved_criteria.max_test_fpr
        )
        checks.append(
            GateCheckResult(
                check_id="independent_test_detection",
                passed=det_ok,
                observed=(
                    f"F1={pooled_test.classification.f1:.4f}, "
                    f"Recall={pooled_test.classification.recall:.4f}, "
                    f"FPR={pooled_test.classification.false_positive_rate:.4f}"
                ),
                expected=(
                    f"F1>={resolved_criteria.min_test_f1}, "
                    f"Recall>={resolved_criteria.min_test_recall}, "
                    f"FPR<={resolved_criteria.max_test_fpr}"
                ),
                detail=(
                    "Independent test detection metrics meet release criteria."
                    if det_ok
                    else "Independent test detection metrics below release criteria."
                ),
            )
        )

        slice_candidates = [*by_region, *by_season]
        min_slice_observed = min((s.classification.f1 for s in slice_candidates), default=0.0)
        slice_ok = bool(slice_candidates) and min_slice_observed >= resolved_criteria.min_slice_f1
        checks.append(
            GateCheckResult(
                check_id="slice_floor_f1",
                passed=slice_ok,
                observed=f"min_slice_f1={min_slice_observed:.4f}",
                expected=f"min_slice_f1>={resolved_criteria.min_slice_f1}",
                detail=(
                    "All unseen region/season slices meet minimum F1 floor."
                    if slice_ok
                    else "At least one unseen region/season slice fell below F1 floor."
                ),
            )
        )

    checks.append(
        GateCheckResult(
            check_id="rgb_fallback_preserved",
            passed=resolved_policy.rgb_fallback_enabled,
            observed=f"rgb_fallback_enabled={resolved_policy.rgb_fallback_enabled}",
            expected="rgb_fallback_enabled=True",
            detail="Mandatory RGB baseline fallback remains enabled.",
        )
    )

    blocking_failures = tuple(c.check_id for c in checks if c.blocking and not c.passed)
    gate_passed = len(blocking_failures) == 0
    gate_summary = (
        "All unseen-region/season calibration and release gates passed; calibrated case confidence enabled."
        if gate_passed
        else (
            "Release gate blocked ("
            + ", ".join(blocking_failures)
            + "); case confidence disabled and RGB raw-score fallback active."
        )
    )
    release_gate = ReleaseGateDecision(
        passed=gate_passed,
        case_confidence_enabled=gate_passed,
        blocking_failures=blocking_failures,
        checks=tuple(checks),
        summary=gate_summary,
    )

    eff_method: CalibrationMethod = (
        val_report.calibration.calibration_method
        if (gate_passed and val_report is not None and val_report.calibration.confidence_available)
        else "none"
    )
    eff_fitted_on: Literal["none", "validation_only"] = (
        "validation_only" if eff_method != "none" else "none"
    )
    provenance = build_inference_provenance(
        model_name=model_id,
        model_version=resolved_version,
        decision_threshold=active_threshold,
        checkpoint_ref=checkpoint_ref,
        checkpoint_sha256=checkpoint_sha256,
        fallback_used=not gate_passed,
        fallback_reason=None if gate_passed else gate_summary,
        threshold_selected_on="validation_only" if val_report is not None else "baseline_heuristic",
        threshold_selection_criterion=threshold_objective if val_report is not None else None,
        threshold_reference_split="val" if val_report is not None else None,
        calibration_method=eff_method,
        calibration_fitted_on=eff_fitted_on,
        score_type="calibrated_probability" if gate_passed else "raw_change_score",
        confidence_available=gate_passed,
        confidence_reason=None if gate_passed else gate_summary,
        calibration_version="local-cal-1.0.0" if gate_passed else None,
        dataset_id="local_region_season_validation",
    )

    boundaries = tuple(
        dataset_boundaries
        or (
            "Forest-Change (MIT) remains isolated from Brazilian Sentinel-2 triage sites.",
            "JL1-CD-Trees remains excluded from Forest-Change and Brazilian calibration.",
            "Private field data and model weights are kept out of Git.",
        )
    )

    raw_card: dict[str, Any] = {
        "card_schema_version": "1.0.0",
        "model_id": model_id,
        "model_version": resolved_version,
        "checkpoint_ref": checkpoint_ref,
        "checkpoint_sha256": checkpoint_sha256,
        "provenance": provenance,
        "case_confidence_enabled": gate_passed,
        "calibration_fitted_on": (
            val_report.calibration.calibration_fitted_on if val_report is not None else "none"
        ),
        "threshold_selected_on": (
            val_report.threshold.threshold_selected_on
            if val_report is not None
            else "baseline_heuristic"
        ),
        "calibration_method": (
            val_report.calibration.calibration_method if val_report is not None else "none"
        ),
        "decision_threshold": active_threshold,
        "calibration_parameters": (
            val_report.calibration.parameters if val_report is not None else None
        ),
        "validation_report": val_report,
        "validation_stability": val_stability,
        "split_isolation": isolation,
        "release_gate": release_gate,
        "release_criteria": resolved_criteria,
        "error_slices": error_slices,
        "uncertainty_report": uncertainty_report,
        "fallback_policy": resolved_policy,
        "dataset_boundaries": boundaries,
        "limitations": tuple(dict.fromkeys(limitations)),
        "non_illegality_notice": NON_ILLEGALITY_STATEMENT,
        "private_data_notice": PRIVATE_DATA_NOTICE,
        "private_data_excluded": True,
    }
    card_probe = ImmutableModelCard.model_construct(**raw_card, card_sha256="0" * 64)
    digest = compute_model_card_sha256(card_probe)
    return ImmutableModelCard(**raw_card, card_sha256=digest)


def build_untested_baseline_model_card(
    *,
    model_id: str = "siamese_unet_resnet34",
    checkpoint_ref: str | None = None,
    checkpoint_sha256: str | None = None,
    decision_threshold: float = 0.17,
    source_dates: tuple[str, ...] = ("2023-07-12", "2024-07-21", "2025-07-21", "2026-10-25"),
    extra_limitations: Sequence[str] | None = None,
) -> ImmutableModelCard:
    """Build a fail-closed immutable model card when no independent local test has run."""
    policy = default_fallback_policy()
    criteria = ReleaseGateCriteria()
    isolation = SplitIsolationSummary(
        sample_counts={"train": 0, "val": 0, "test": 0},
        train_regions=(),
        val_regions=(),
        test_regions=(),
        train_seasons=(),
        val_seasons=(),
        test_seasons=(),
        overlapping_test_regions=(),
        overlapping_test_seasons=(),
        unseen_region_verified=False,
        unseen_season_verified=False,
        zero_sample_overlap_verified=True,
    )
    reason = (
        "Independent unseen-region/season test has not been executed on licensed local "
        "reference data; calibrated case confidence is disabled and RGB fallback is active."
    )
    checks = (
        GateCheckResult(
            check_id="independent_test_required",
            passed=False,
            observed="samples=0, pixels=0",
            expected=f"samples>={criteria.min_test_samples}, pixels>={criteria.min_test_pixels}",
            detail=reason,
        ),
        GateCheckResult(
            check_id="rgb_fallback_preserved",
            passed=True,
            observed="rgb_fallback_enabled=True",
            expected="rgb_fallback_enabled=True",
            detail="Mandatory RGB baseline fallback remains enabled.",
        ),
    )
    gate = ReleaseGateDecision(
        passed=False,
        case_confidence_enabled=False,
        blocking_failures=("independent_test_required",),
        checks=checks,
        summary=reason,
    )
    provenance = build_inference_provenance(
        model_name=model_id,
        model_version=MODEL_VERSIONS.get(model_id, f"{model_id}-1.0.0"),
        decision_threshold=decision_threshold,
        checkpoint_ref=checkpoint_ref,
        checkpoint_sha256=checkpoint_sha256,
        fallback_used=True,
        fallback_reason=reason,
        threshold_selected_on="baseline_heuristic",
        calibration_method="none",
        calibration_fitted_on="none",
        score_type="raw_change_score",
        confidence_available=False,
        confidence_reason=reason,
        dataset_id="untested_brazil_local_calibration",
    )
    limitations = [
        "No field-verified Brazilian ground-truth labels are committed to the repository.",
        "Independent unseen-region/season validation must pass before enabling case confidence.",
        NON_ILLEGALITY_STATEMENT,
    ]
    if extra_limitations:
        limitations.extend(item.strip() for item in extra_limitations if item.strip())
    ordered_dates = tuple(sorted(source_dates))
    uncertainty = UncertaintyReport(
        sample_count=0,
        valid_pixel_count=0,
        excluded_pixel_count=0,
        mean_usable_fraction=None,
        low_visibility_sample_count=0,
        source_dates=SourceDateSummary(
            min_acquired_date=ordered_dates[0] if ordered_dates else None,
            max_acquired_date=ordered_dates[-1] if ordered_dates else None,
            distinct_dates_count=len(ordered_dates),
            dates_by_split={"train": (), "val": (), "test": ()},
        ),
        missing_inputs_counts={"licensed_local_reference_labels": 1},
        limitations=tuple(dict.fromkeys(limitations)),
    )
    raw_card: dict[str, Any] = {
        "card_schema_version": "1.0.0",
        "model_id": model_id,
        "model_version": MODEL_VERSIONS.get(model_id, f"{model_id}-1.0.0"),
        "checkpoint_ref": checkpoint_ref,
        "checkpoint_sha256": checkpoint_sha256,
        "provenance": provenance,
        "case_confidence_enabled": False,
        "calibration_fitted_on": "none",
        "threshold_selected_on": "baseline_heuristic",
        "calibration_method": "none",
        "decision_threshold": decision_threshold,
        "calibration_parameters": None,
        "validation_report": None,
        "validation_stability": None,
        "split_isolation": isolation,
        "release_gate": gate,
        "release_criteria": criteria,
        "error_slices": ErrorSliceReport(),
        "uncertainty_report": uncertainty,
        "fallback_policy": policy,
        "dataset_boundaries": (
            "Forest-Change (MIT) benchmarks cannot establish accuracy in Brazil.",
            "Sentinel-2 L2A (Copernicus 2023-2026) and GFW/PRODES references remain separate.",
            "Private field data and weights are kept out of Git.",
        ),
        "limitations": tuple(dict.fromkeys(limitations)),
        "non_illegality_notice": NON_ILLEGALITY_STATEMENT,
        "private_data_notice": PRIVATE_DATA_NOTICE,
        "private_data_excluded": True,
    }
    probe = ImmutableModelCard.model_construct(**raw_card, card_sha256="0" * 64)
    return ImmutableModelCard(**raw_card, card_sha256=compute_model_card_sha256(probe))


def apply_case_fallback_policy(
    *,
    case_id: str,
    region: str,
    season: str,
    raw_score: float,
    usable_fraction: float,
    model_card: ImmutableModelCard,
    rgb_fallback_score: float | None = None,
    model_available: bool = True,
    missing_inputs: Sequence[str] = (),
    predicted_mask_nonempty: bool = True,
) -> CaseConfidenceEvaluation:
    """Evaluate runtime case confidence & queue state under the immutable card's fallback policy."""
    verify_immutable_model_card(model_card)
    policy = model_card.fallback_policy
    triggered: list[str] = []

    use_rgb_fallback = (not model_available) or bool(missing_inputs)
    if use_rgb_fallback:
        triggered.append("missing_required_inputs_or_weights")

    active_model = "rgb_diff_baseline" if use_rgb_fallback else model_card.model_id
    effective_raw = (
        rgb_fallback_score
        if (use_rgb_fallback and rgb_fallback_score is not None)
        else raw_score
    )
    effective_raw = round(_clamp01(float(effective_raw)), 6)

    low_visibility = usable_fraction < policy.min_usable_fraction
    if low_visibility:
        triggered.append("low_usable_visibility")

    if not model_card.case_confidence_enabled:
        triggered.append("release_gate_failed")

    tested_regions = set(model_card.split_isolation.test_regions)
    tested_seasons = set(model_card.split_isolation.test_seasons)
    if region not in tested_regions or season not in tested_seasons:
        triggered.append("untested_region_or_season")

    if not predicted_mask_nonempty and not low_visibility:
        triggered.append("empty_change_mask")

    allow_confidence = (
        model_card.case_confidence_enabled
        and not use_rgb_fallback
        and not low_visibility
        and region in tested_regions
        and season in tested_seasons
        and model_card.calibration_parameters is not None
    )

    candidate_conf: float | None = None
    if allow_confidence and model_card.validation_report is not None:
        candidate_conf = apply_calibration(
            [effective_raw], model_card.validation_report.calibration
        )[0]

    reason: str | None = None
    if not allow_confidence:
        reason = (
            f"Fallback policy active ({', '.join(triggered) or 'uncalibrated'}); "
            "displaying raw change score only."
        )

    cal_cfg = ThresholdAndCalibrationConfig(
        score_type="calibrated_probability" if allow_confidence else "raw_change_score",
        decision_threshold=model_card.decision_threshold,
        threshold_selected_on=model_card.threshold_selected_on,
        calibration_method=model_card.calibration_method if allow_confidence else "none",
        calibration_fitted_on="validation_only" if allow_confidence else "none",
        confidence_available=allow_confidence,
    )
    payload = resolve_confidence_availability(
        effective_raw,
        model_name=active_model,
        case_id=case_id,
        decision_threshold=model_card.decision_threshold,
        calibration=cal_cfg,
        candidate_confidence=candidate_conf,
        calibration_validated=allow_confidence,
        confidence_reason=reason,
    )

    if low_visibility:
        queue_state: QueueRecommendation = "needs_clearer_imagery"
    elif not predicted_mask_nonempty:
        queue_state = "open_review"
    elif effective_raw >= model_card.decision_threshold:
        queue_state = "ranked"
    else:
        queue_state = "open_review"

    return CaseConfidenceEvaluation(
        case_id=case_id,
        region=region,
        season=season,
        active_model_name=active_model,
        effective_score=effective_raw,
        queue_recommendation=queue_state,
        triggered_rules=tuple(triggered),
        confidence_payload=payload,
        non_illegality_statement=policy.non_illegality_statement,
    )


def render_immutable_model_card_markdown(card: ImmutableModelCard) -> str:
    """Render a deterministic Markdown model card and error/uncertainty report."""
    verify_immutable_model_card(card)
    lines = [
        "# Demeter - Forest Guard Local Calibration & Release-Gate Model Card",
        "",
        f"- **Model ID:** `{card.model_id}` (`{card.model_version}`)",
        f"- **Immutable Card SHA-256:** `{card.card_sha256}`",
        f"- **Provenance ID:** `{card.provenance.provenance_id}`",
        f"- **Release Gate Passed:** `{card.release_gate.passed}`",
        f"- **Case Confidence Enabled:** `{card.case_confidence_enabled}`",
        f"- **Calibration Method / Fit Split:** `{card.calibration_method}` / `{card.calibration_fitted_on}`",
        f"- **Decision Threshold / Selection:** `{card.decision_threshold}` / `{card.threshold_selected_on}`",
        f"- **RGB Fallback Preserved:** `{card.fallback_policy.rgb_fallback_enabled}`",
        "",
        "## 1. Release Gate Summary",
        "",
        card.release_gate.summary,
        "",
        "| Gate Check | Status | Observed | Expected |",
        "| --- | --- | --- | --- |",
    ]
    for chk in card.release_gate.checks:
        status = "PASS" if chk.passed else "BLOCKED"
        lines.append(f"| `{chk.check_id}` | {status} | {chk.observed} | {chk.expected} |")

    unc = card.uncertainty_report
    lines.extend(
        [
            "",
            "## 2. Uncertainty & Source Dates",
            "",
            f"- **Evaluated Samples:** {unc.sample_count} (valid pixels: {unc.valid_pixel_count:,}, excluded pixels: {unc.excluded_pixel_count:,})",
            f"- **Source Date Range:** {unc.source_dates.min_acquired_date or 'none'} to {unc.source_dates.max_acquired_date or 'none'} ({unc.source_dates.distinct_dates_count} distinct dates)",
            f"- **Mean Usable Fraction:** {unc.mean_usable_fraction if unc.mean_usable_fraction is not None else 'n/a'} (low-visibility < 70%: {unc.low_visibility_sample_count})",
            f"- **Missing Inputs:** `{json.dumps(unc.missing_inputs_counts, sort_keys=True)}`",
        ]
    )
    if unc.calibration_metrics is not None:
        cm = unc.calibration_metrics
        lines.extend(
            [
                f"- **Independent Test ECE / MCE / Brier / LogLoss:** `{cm.ece:.4f}` / `{unc.max_calibration_error:.4f}` / `{cm.brier_score:.4f}` / `{cm.log_loss:.4f}`",
                f"- **Brier Skill Score:** `{unc.brier_skill_score}`",
                f"- **Mean Predictive Entropy (bits) / Margin Band Fraction:** `{unc.mean_predictive_entropy_bits:.4f}` / `{unc.uncertain_margin_fraction:.4f}`",
            ]
        )
    if unc.bootstrap_intervals:
        lines.extend(["", "| Metric | Estimate | 95% Bootstrap CI | Resamples |", "| --- | ---: | --- | ---: |"])
        for bi in unc.bootstrap_intervals:
            lines.append(
                f"| `{bi.metric_name}` | {bi.estimate:.4f} | [{bi.ci_lower_95:.4f}, {bi.ci_upper_95:.4f}] | {bi.n_bootstrap} |"
            )

    lines.extend(["", "## 3. Error Slices", ""])
    slice_rows = [
        *card.error_slices.by_region,
        *card.error_slices.by_season,
        *card.error_slices.by_visibility,
        *card.error_slices.by_land_cover_strata,
    ]
    if slice_rows:
        lines.extend(
            [
                f"- **Worst F1 Slice:** {card.error_slices.worst_f1_slice or 'n/a'}",
                f"- **Worst ECE Slice:** {card.error_slices.worst_ece_slice or 'n/a'}",
                "",
                "| Slice Type | Key | Samples | F1 | Recall | FPR | ECE | Brier | RGB Fallback F1 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in slice_rows:
            rgb_str = f"{row.rgb_fallback_f1:.4f}" if row.rgb_fallback_f1 is not None else "n/a"
            lines.append(
                f"| `{row.slice_type}` | `{row.slice_key}` | {row.sample_count} | "
                f"{row.classification.f1:.4f} | {row.classification.recall:.4f} | "
                f"{row.classification.false_positive_rate:.4f} | {row.calibration.ece:.4f} | "
                f"{row.calibration.brier_score:.4f} | {rgb_str} |"
            )
    else:
        lines.append("No independent test error slices recorded; release gate blocked.")

    lines.extend(
        [
            "",
            "## 4. Fallback Policy & Guardrails",
            "",
            f"- **Non-Illegality Notice:** {card.non_illegality_notice}",
            f"- **Private Data & Weights:** {card.private_data_notice}",
            "",
            "| Trigger ID | Condition | Action | Queue State |",
            "| --- | --- | --- | --- |",
        ]
    )
    for rule in card.fallback_policy.rules:
        lines.append(
            f"| `{rule.trigger_id}` | {rule.condition} | {rule.action} | `{rule.queue_state}` |"
        )

    lines.extend(["", "## 5. Dataset Boundaries & Limitations", ""])
    for boundary in card.dataset_boundaries:
        lines.append(f"- {boundary}")
    for limit in card.limitations:
        lines.append(f"- {limit}")

    return "\n".join(lines) + "\n"


def publish_local_calibration_bundle(
    card: ImmutableModelCard,
    destination: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write immutable JSON model card, Markdown card, and slice/uncertainty reports."""
    verify_immutable_model_card(card)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and destination.exists():
        # Write into a sibling staging folder and replace cleanly.
        for child in destination.iterdir():
            if child.is_dir():
                raise IsADirectoryError(f"Unexpected directory inside destination: {child}")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        (stage / "local_calibration_card.json").write_text(
            json.dumps(card.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (stage / "LOCAL_CALIBRATION_MODEL_CARD.md").write_text(
            render_immutable_model_card_markdown(card),
            encoding="utf-8",
        )
        slice_uncertainty_payload = {
            "card_sha256": card.card_sha256,
            "case_confidence_enabled": card.case_confidence_enabled,
            "release_gate": card.release_gate.model_dump(mode="json"),
            "error_slices": card.error_slices.model_dump(mode="json"),
            "uncertainty_report": card.uncertainty_report.model_dump(mode="json"),
            "fallback_policy": card.fallback_policy.model_dump(mode="json"),
        }
        (stage / "error_uncertainty_report.json").write_text(
            json.dumps(slice_uncertainty_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if overwrite and destination.exists():
            for file in stage.iterdir():
                (destination / file.name).write_bytes(file.read_bytes())
        else:
            stage.rename(destination)
    return destination
