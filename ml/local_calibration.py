"""Local regional/seasonal validation calibration and release-criteria gate (#159).

Fits thresholds and calibration strictly on validation samples, evaluates reliability
and error slices across unseen regions and seasons, publishes fallback rules and an
immutable model-card digest, and gates ``confidence_available`` on independent test checks.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from ml.calibration import (
    CalibrationMetrics,
    apply_calibration,
    compute_calibration_metrics,
    run_validation_calibration_pipeline,
)
from ml.siamese_unet import compute_binary_metrics


@dataclass(frozen=True)
class RegionalSliceReport:
    """Reliability and binary error slice for one unseen region or season."""

    slice_type: str
    slice_name: str
    sample_count: int
    positive_count: int
    brier_score: float
    ece: float
    f1: float
    precision: float
    recall: float
    false_positive_rate: float
    uncertainty_band: str


@dataclass(frozen=True)
class ReleaseCriteriaSpec:
    """Explicit numeric thresholds gating case-level confidence publication."""

    max_slice_ece: float = 0.08
    max_slice_brier: float = 0.20
    max_fpr: float = 0.05
    min_unseen_slices: int = 2
    require_independent_test_pass: bool = True
    require_rgb_fallback: bool = True


@dataclass(frozen=True)
class LocalCalibrationReleaseCard:
    """Immutable local calibration audit, fallback policy, and release verdict."""

    model_version: str
    calibration_method: str
    threshold: float
    threshold_selected_on: str
    confidence_available: bool
    score_type: str
    independent_test_verified: bool
    release_passed: bool
    blocking_reasons: tuple[str, ...]
    fallback_policy: dict
    regional_slices: tuple[RegionalSliceReport, ...]
    seasonal_slices: tuple[RegionalSliceReport, ...]
    overall_test_metrics: dict
    criteria: ReleaseCriteriaSpec
    card_sha256: str


def _evaluate_slice(
    *,
    slice_type: str,
    slice_name: str,
    calibrated_or_raw: list[float],
    targets: list[bool],
    threshold: float,
) -> RegionalSliceReport:
    metrics: CalibrationMetrics = compute_calibration_metrics(calibrated_or_raw, targets, n_bins=10)
    preds = [score >= threshold for score in calibrated_or_raw]
    binary = compute_binary_metrics([preds], [targets])
    uncertainty = (
        "low"
        if metrics.ece <= 0.03 and binary.false_positive_rate <= 0.02
        else ("moderate" if metrics.ece <= 0.08 else "high")
    )
    return RegionalSliceReport(
        slice_type=slice_type,
        slice_name=slice_name,
        sample_count=len(targets),
        positive_count=sum(1 for t in targets if t),
        brier_score=metrics.brier_score,
        ece=metrics.ece,
        f1=binary.f1,
        precision=binary.precision,
        recall=binary.recall,
        false_positive_rate=binary.false_positive_rate,
        uncertainty_band=uncertainty,
    )


def evaluate_local_calibration_release(
    *,
    model_version: str,
    val_scores: list[float],
    val_targets: list[bool],
    test_records: list[dict],
    independent_test_passed: bool,
    criteria: ReleaseCriteriaSpec | None = None,
) -> LocalCalibrationReleaseCard:
    """Fit calibration on validation only, audit unseen region/season slices, and gate confidence."""
    gate = criteria or ReleaseCriteriaSpec()
    pipeline = run_validation_calibration_pipeline(
        val_scores,
        val_targets,
        split="val",
        calibration_method="platt",
        max_fpr=gate.max_fpr,
    )
    cal = pipeline.calibration
    threshold = pipeline.threshold.decision_threshold

    test_raw = [float(r["raw_score"]) for r in test_records]
    test_targets = [bool(r["target"]) for r in test_records]
    scored_test = apply_calibration(test_raw, cal)

    overall_cal = compute_calibration_metrics(scored_test, test_targets, n_bins=10)
    overall_bin = compute_binary_metrics([[s >= threshold for s in scored_test]], [test_targets])

    by_region: dict[str, tuple[list[float], list[bool]]] = {}
    by_season: dict[str, tuple[list[float], list[bool]]] = {}
    for record, score in zip(test_records, scored_test, strict=True):
        region = str(record["region"])
        season = str(record["season"])
        tgt = bool(record["target"])
        by_region.setdefault(region, ([], []))
        by_region[region][0].append(score)
        by_region[region][1].append(tgt)
        by_season.setdefault(season, ([], []))
        by_season[season][0].append(score)
        by_season[season][1].append(tgt)

    regional_slices = tuple(
        _evaluate_slice(
            slice_type="region",
            slice_name=name,
            calibrated_or_raw=vals[0],
            targets=vals[1],
            threshold=threshold,
        )
        for name, vals in sorted(by_region.items())
    )
    seasonal_slices = tuple(
        _evaluate_slice(
            slice_type="season",
            slice_name=name,
            calibrated_or_raw=vals[0],
            targets=vals[1],
            threshold=threshold,
        )
        for name, vals in sorted(by_season.items())
    )

    reasons: list[str] = []
    if gate.require_independent_test_pass and not independent_test_passed:
        reasons.append("Independent test verification is required before enabling case confidence.")
    if not cal.confidence_available:
        reasons.append(f"Validation calibration fell back to uncalibrated scores: {cal.reason}")
    if len(regional_slices) < gate.min_unseen_slices:
        reasons.append(f"At least {gate.min_unseen_slices} unseen regions required; got {len(regional_slices)}.")
    for sl in (*regional_slices, *seasonal_slices):
        if sl.ece > gate.max_slice_ece:
            reasons.append(f"{sl.slice_type} '{sl.slice_name}' ECE {sl.ece:.3f} exceeds {gate.max_slice_ece:.3f}.")
        if sl.brier_score > gate.max_slice_brier:
            reasons.append(
                f"{sl.slice_type} '{sl.slice_name}' Brier {sl.brier_score:.3f} exceeds {gate.max_slice_brier:.3f}."
            )
        if sl.false_positive_rate > gate.max_fpr:
            reasons.append(
                f"{sl.slice_type} '{sl.slice_name}' FPR {sl.false_positive_rate:.3f} exceeds {gate.max_fpr:.3f}."
            )

    release_passed = len(reasons) == 0
    confidence_enabled = bool(release_passed and cal.confidence_available and independent_test_passed)
    score_type = "calibrated_probability" if confidence_enabled else "raw_change_score"
    fallback_policy = {
        "rgb_fallback_enabled": gate.require_rgb_fallback,
        "when_blocked": "Expose uncalibrated raw_change_score only; keep calibrated_confidence=None.",
        "never_infer_illegality": True,
    }
    overall_metrics = {
        "brier_score": overall_cal.brier_score,
        "ece": overall_cal.ece,
        "f1": overall_bin.f1,
        "iou": overall_bin.iou,
        "precision": overall_bin.precision,
        "recall": overall_bin.recall,
        "false_positive_rate": overall_bin.false_positive_rate,
    }

    digest_payload = {
        "model_version": model_version,
        "calibration_method": cal.calibration_method if confidence_enabled else "none",
        "threshold": threshold,
        "threshold_selected_on": "validation_only",
        "confidence_available": confidence_enabled,
        "score_type": score_type,
        "independent_test_verified": independent_test_passed,
        "release_passed": release_passed,
        "blocking_reasons": list(reasons),
        "fallback_policy": fallback_policy,
        "regional_slices": [asdict(s) for s in regional_slices],
        "seasonal_slices": [asdict(s) for s in seasonal_slices],
        "overall_test_metrics": overall_metrics,
        "criteria": asdict(gate),
    }
    card_sha = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return LocalCalibrationReleaseCard(
        model_version=model_version,
        calibration_method=cal.calibration_method if confidence_enabled else "none",
        threshold=threshold,
        threshold_selected_on="validation_only",
        confidence_available=confidence_enabled,
        score_type=score_type,
        independent_test_verified=independent_test_passed,
        release_passed=release_passed,
        blocking_reasons=tuple(reasons),
        fallback_policy=fallback_policy,
        regional_slices=regional_slices,
        seasonal_slices=seasonal_slices,
        overall_test_metrics=overall_metrics,
        criteria=gate,
        card_sha256=card_sha,
    )
