"""Confidence-availability gating for uncalibrated vs. calibrated ML runs.

This module implements Phase 3 Task 2 for ML (``[P3-T2]``): exposing an
explicit ``confidence_available`` flag and display contract so uncalibrated
runs always surface a raw change score only and never leak an uncalibrated
number as a calibrated probability.

Downstream consumers in ``backend/`` (triage gating, API responses, exports)
and ``frontend/`` (non-color status labels) can use these helpers directly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, model_validator

from ml.change_map_contract import DEFAULT_UNAVAILABLE_REASON, ChangeMapContract
from ml.config import ThresholdAndCalibrationConfig

if TYPE_CHECKING:
    from ml.compare_change_maps import ChangeMapSummary, SideBySideComparison
    from ml.rgb_diff import RGBDiffResult

DisplayMode = Literal["change_score_only", "change_score_and_confidence"]
CalibrationMethod = Literal["none", "platt", "isotonic", "temperature"]
CalibrationFittedOn = Literal["none", "validation_only"]
CalibrationStatus = Literal[
    "uncalibrated",
    "validation_calibrated",
    "rejected_unvalidated",
]

CHANGE_SCORE_ONLY_LABEL = "Change score only (uncalibrated)"
CALIBRATED_CONFIDENCE_LABEL = "Change score + calibrated confidence"


class ConfidenceDisplayPayload(BaseModel):
    """Canonical display contract distinguishing raw scores from confidence."""

    case_id: str | None = None
    model_name: str = Field(min_length=1)
    decision_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_change_score: float = Field(ge=0.0, le=1.0)
    score_type: Literal["raw_change_score", "calibrated_probability"]
    confidence_available: bool
    display_mode: DisplayMode
    display_label: str = Field(min_length=1)
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_reason: str | None = None
    calibration_status: CalibrationStatus
    calibration_method: CalibrationMethod = "none"
    calibration_fitted_on: CalibrationFittedOn = "none"
    calibration_validated: bool = False

    @model_validator(mode="after")
    def _enforce_display_invariants(self) -> ConfidenceDisplayPayload:
        if not self.confidence_available:
            if self.calibrated_confidence is not None:
                raise ValueError(
                    "calibrated_confidence must be None when confidence_available is False"
                )
            if self.score_type != "raw_change_score":
                raise ValueError(
                    "score_type must be 'raw_change_score' when confidence_available is False"
                )
            if self.display_mode != "change_score_only":
                raise ValueError(
                    "display_mode must be 'change_score_only' when confidence_available is False"
                )
            if not self.confidence_reason or not self.confidence_reason.strip():
                raise ValueError(
                    "confidence_reason is required when confidence_available is False"
                )
            return self

        if self.calibrated_confidence is None:
            raise ValueError(
                "calibrated_confidence is required when confidence_available is True"
            )
        if self.score_type != "calibrated_probability":
            raise ValueError(
                "score_type must be 'calibrated_probability' when confidence_available is True"
            )
        if self.display_mode != "change_score_and_confidence":
            raise ValueError(
                "display_mode must be 'change_score_and_confidence' when confidence_available is True"
            )
        if self.calibration_method == "none":
            raise ValueError(
                "confidence_available=True requires a non-'none' calibration_method"
            )
        if self.calibration_fitted_on != "validation_only":
            raise ValueError(
                "confidence_available=True requires calibration_fitted_on='validation_only'"
            )
        if not self.calibration_validated:
            raise ValueError(
                "confidence_available=True requires calibration_validated=True"
            )
        return self


class ConfidenceAvailabilitySummary(BaseModel):
    """Aggregate report of confidence-availability status across multiple runs."""

    total_runs: int = Field(ge=0)
    change_score_only_count: int = Field(ge=0)
    calibrated_confidence_count: int = Field(ge=0)
    rejected_unvalidated_count: int = Field(ge=0)
    unavailable_reasons: dict[str, int] = Field(default_factory=dict)


def _validate_unit_score(value: float, label: str) -> float:
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{label} must be finite and within [0.0, 1.0], got {value!r}")
    return round(fval, 6)


def _is_valid_probability(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return math.isfinite(fval) and (0.0 <= fval <= 1.0)


def _make_uncalibrated_payload(
    *,
    case_id: str | None,
    model_name: str,
    decision_threshold: float | None,
    raw_change_score: float,
    reason: str,
    calibration_status: CalibrationStatus,
    calibration_method: CalibrationMethod,
    calibration_fitted_on: CalibrationFittedOn,
    calibration_validated: bool,
) -> ConfidenceDisplayPayload:
    return ConfidenceDisplayPayload(
        case_id=case_id,
        model_name=model_name,
        decision_threshold=decision_threshold,
        raw_change_score=raw_change_score,
        score_type="raw_change_score",
        confidence_available=False,
        display_mode="change_score_only",
        display_label=CHANGE_SCORE_ONLY_LABEL,
        calibrated_confidence=None,
        confidence_reason=reason,
        calibration_status=calibration_status,
        calibration_method=calibration_method,
        calibration_fitted_on=calibration_fitted_on,
        calibration_validated=calibration_validated,
    )


def resolve_confidence_availability(
    raw_change_score: float,
    *,
    model_name: str = "rgb_diff_baseline",
    case_id: str | None = None,
    decision_threshold: float | None = None,
    calibration: ThresholdAndCalibrationConfig | None = None,
    candidate_confidence: float | None = None,
    calibration_method: CalibrationMethod | None = None,
    calibration_fitted_on: CalibrationFittedOn | None = None,
    calibration_validated: bool = False,
    confidence_reason: str | None = None,
) -> ConfidenceDisplayPayload:
    """Resolve whether a run may display calibrated confidence or raw score only.

    Uncalibrated, unvalidated, or invalid calibration metadata always fails closed
    to ``confidence_available=False``, ``display_mode="change_score_only"``, and
    ``calibrated_confidence=None``—even if a caller supplies ``candidate_confidence``.
    """
    score = _validate_unit_score(raw_change_score, "raw_change_score")
    if decision_threshold is not None:
        decision_threshold = _validate_unit_score(
            decision_threshold, "decision_threshold"
        )

    eff_method: CalibrationMethod = (
        calibration_method
        if calibration_method is not None
        else (calibration.calibration_method if calibration is not None else "none")
    )
    eff_fitted_on: CalibrationFittedOn = (
        calibration_fitted_on
        if calibration_fitted_on is not None
        else (calibration.calibration_fitted_on if calibration is not None else "none")
    )
    requested_available = (
        calibration.confidence_available
        if calibration is not None
        else (eff_method != "none" and eff_fitted_on == "validation_only")
    )

    if not requested_available:
        status: CalibrationStatus = (
            "rejected_unvalidated"
            if candidate_confidence is not None
            else "uncalibrated"
        )
        reason = confidence_reason or (
            "Candidate confidence suppressed because run is uncalibrated; "
            "displaying raw change score only."
            if candidate_confidence is not None
            else DEFAULT_UNAVAILABLE_REASON
        )
        return _make_uncalibrated_payload(
            case_id=case_id,
            model_name=model_name,
            decision_threshold=decision_threshold,
            raw_change_score=score,
            reason=reason,
            calibration_status=status,
            calibration_method=eff_method,
            calibration_fitted_on=eff_fitted_on,
            calibration_validated=False,
        )

    rejection_reason: str | None = None
    if eff_method == "none":
        rejection_reason = (
            "No probability calibration method configured; "
            "displaying change score only."
        )
    elif eff_fitted_on != "validation_only":
        rejection_reason = (
            "Calibration was not fitted on validation_only data; "
            "displaying change score only."
        )
    elif not calibration_validated:
        rejection_reason = (
            "Calibration fit has not passed validation verification; "
            "displaying change score only."
        )
    elif candidate_confidence is None:
        rejection_reason = (
            "No calibrated probability produced for this run; "
            "displaying change score only."
        )
    elif not _is_valid_probability(candidate_confidence):
        rejection_reason = (
            "Candidate calibrated probability is invalid or outside [0.0, 1.0]; "
            "displaying change score only."
        )

    if rejection_reason is not None:
        return _make_uncalibrated_payload(
            case_id=case_id,
            model_name=model_name,
            decision_threshold=decision_threshold,
            raw_change_score=score,
            reason=confidence_reason or rejection_reason,
            calibration_status="rejected_unvalidated",
            calibration_method=eff_method,
            calibration_fitted_on=eff_fitted_on,
            calibration_validated=False,
        )

    cal_prob = _validate_unit_score(candidate_confidence, "calibrated_confidence")
    return ConfidenceDisplayPayload(
        case_id=case_id,
        model_name=model_name,
        decision_threshold=decision_threshold,
        raw_change_score=score,
        score_type="calibrated_probability",
        confidence_available=True,
        display_mode="change_score_and_confidence",
        display_label=CALIBRATED_CONFIDENCE_LABEL,
        calibrated_confidence=cal_prob,
        confidence_reason=None,
        calibration_status="validation_calibrated",
        calibration_method=eff_method,
        calibration_fitted_on=eff_fitted_on,
        calibration_validated=True,
    )


def confidence_payload_from_change_map(
    result: ChangeMapSummary | RGBDiffResult | SideBySideComparison,
    *,
    case_id: str | None = None,
    calibration: ThresholdAndCalibrationConfig | None = None,
    candidate_confidence: float | None = None,
    calibration_validated: bool = False,
    confidence_reason: str | None = None,
) -> ConfidenceDisplayPayload:
    """Build a gated confidence-display payload from a change-map output object."""
    if hasattr(result, "rgb_diff"):
        # SideBySideComparison: prefer Siamese summary when available, else RGB fallback.
        comparison = result
        summary = (
            comparison.siamese_unet
            if getattr(comparison, "siamese_available", False)
            and comparison.siamese_unet is not None
            else comparison.rgb_diff
        )
        resolved_case_id = case_id if case_id is not None else comparison.case_id
        resolved_reason = confidence_reason or getattr(
            comparison, "confidence_reason", None
        )
    else:
        summary = result
        resolved_case_id = case_id
        resolved_reason = confidence_reason or getattr(
            summary, "confidence_reason", None
        )

    return resolve_confidence_availability(
        summary.raw_change_score,
        model_name=summary.model_name,
        case_id=resolved_case_id,
        decision_threshold=summary.decision_threshold,
        calibration=calibration,
        candidate_confidence=candidate_confidence,
        calibration_validated=calibration_validated,
        confidence_reason=resolved_reason if calibration is None else confidence_reason,
    )


def confidence_payload_from_contract(
    contract: ChangeMapContract,
    *,
    raw_change_score: float,
    candidate_confidence: float | None = None,
    calibration_method: CalibrationMethod = "none",
    calibration_fitted_on: CalibrationFittedOn = "none",
    calibration_validated: bool = False,
) -> ConfidenceDisplayPayload:
    """Build a gated confidence-display payload aligned with a ``ChangeMapContract``."""
    if not contract.confidence_available:
        return resolve_confidence_availability(
            raw_change_score,
            model_name=contract.model_name,
            case_id=contract.case_id,
            decision_threshold=contract.decision_threshold,
            candidate_confidence=candidate_confidence,
            calibration_method="none",
            calibration_fitted_on="none",
            calibration_validated=False,
            confidence_reason=contract.confidence_reason,
        )

    return resolve_confidence_availability(
        raw_change_score,
        model_name=contract.model_name,
        case_id=contract.case_id,
        decision_threshold=contract.decision_threshold,
        candidate_confidence=candidate_confidence,
        calibration_method=calibration_method,
        calibration_fitted_on=calibration_fitted_on,
        calibration_validated=calibration_validated,
    )


def apply_confidence_gate_to_case_dict(
    case_payload: Mapping[str, Any],
    *,
    calibration: ThresholdAndCalibrationConfig | None = None,
    calibration_validated: bool = False,
    model_name: str = "rgb_diff_baseline",
) -> dict[str, Any]:
    """Return a shallow copy of a case payload with confidence display strictly gated.

    Preserves ``model_score`` as the raw change score and strips
    ``calibrated_confidence`` to ``None`` whenever the run is uncalibrated or
    unvalidated.
    """
    gated = dict(case_payload)
    raw_score = gated.get("model_score")
    if raw_score is None:
        gated["confidence_available"] = False
        gated["display_mode"] = "change_score_only"
        gated["display_label"] = CHANGE_SCORE_ONLY_LABEL
        gated["score_type"] = "raw_change_score"
        gated["calibrated_confidence"] = None
        gated["confidence_note"] = (
            gated.get("confidence_note")
            or "No change score available for this case; calibrated confidence unavailable."
        )
        return gated

    candidate = gated.get("calibrated_confidence")
    if calibration is None and not gated.get("confidence_available", False):
        # Honor upstream unavailable flag even if a stale calibrated number exists.
        display = resolve_confidence_availability(
            raw_score,
            model_name=str(gated.get("model_name") or model_name),
            case_id=gated.get("case_id"),
            candidate_confidence=candidate,
            calibration_method="none",
            calibration_fitted_on="none",
            calibration_validated=False,
        )
    else:
        display = resolve_confidence_availability(
            raw_score,
            model_name=str(gated.get("model_name") or model_name),
            case_id=gated.get("case_id"),
            calibration=calibration,
            candidate_confidence=candidate,
            calibration_validated=calibration_validated,
        )

    gated["model_score"] = display.raw_change_score
    gated["score_type"] = display.score_type
    gated["confidence_available"] = display.confidence_available
    gated["display_mode"] = display.display_mode
    gated["display_label"] = display.display_label
    gated["calibrated_confidence"] = display.calibrated_confidence
    gated["confidence_note"] = display.confidence_reason
    return gated


def format_score_display_text(payload: ConfidenceDisplayPayload) -> str:
    """Format a non-color text label suitable for UI, logs, and exported reports."""
    if not payload.confidence_available or payload.calibrated_confidence is None:
        return (
            f"Change score: {payload.raw_change_score:.3f} "
            f"({CHANGE_SCORE_ONLY_LABEL})"
        )
    return (
        f"Change score: {payload.raw_change_score:.3f} | "
        f"Calibrated confidence: {payload.calibrated_confidence:.1%}"
    )


def summarize_confidence_availability(
    payloads: Sequence[ConfidenceDisplayPayload],
) -> ConfidenceAvailabilitySummary:
    """Summarize display modes and unavailability reasons across a batch of runs."""
    score_only = 0
    calibrated = 0
    rejected = 0
    reasons: dict[str, int] = {}

    for item in payloads:
        if item.confidence_available:
            calibrated += 1
        else:
            score_only += 1
            if item.calibration_status == "rejected_unvalidated":
                rejected += 1
            reason = item.confidence_reason or DEFAULT_UNAVAILABLE_REASON
            reasons[reason] = reasons.get(reason, 0) + 1

    return ConfidenceAvailabilitySummary(
        total_runs=len(payloads),
        change_score_only_count=score_only,
        calibrated_confidence_count=calibrated,
        rejected_unvalidated_count=rejected,
        unavailable_reasons=reasons,
    )
