"""Model version, threshold, and calibration provenance tags for inference outputs.

Implements Phase 3 Task 3 (ML & Calibration):
every inference output (RGB difference baseline, Siamese U-Net change maps,
side-by-side comparisons, training/evaluation pipeline summaries, and published
change-map contracts) carries a deterministic, tamper-evident
:class:`InferenceProvenance` record.

Guardrails enforced here:
- ``provenance_id`` is a canonical SHA-256 fingerprint derived from model,
  checkpoint digest, threshold, calibration, and dataset/evidence identifiers
  (never from volatile wall-clock timestamps or local directory paths).
- Uncalibrated runs must declare ``score_type="raw_change_score"``,
  ``confidence_available=False``, and a non-blank ``confidence_reason``.
- Calibrated runs require a calibration method other than ``"none"``,
  ``fitted_on="validation_only"``, and ``score_type="calibrated_probability"``.
- Fallback runs must include a non-blank ``fallback_reason``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from ml.config import MLConfig, ThresholdAndCalibrationConfig

PROVENANCE_SCHEMA_VERSION = "1.0.0"

DEFAULT_UNAVAILABLE_REASON = (
    "Uncalibrated change score only; probability calibration has not been "
    "validated on held-out data."
)

ModelName = Literal["rgb_diff_baseline", "siamese_unet_resnet34"]
CalibrationMethod = Literal["none", "platt", "isotonic", "temperature"]
ThresholdSelectionSource = Literal["validation_only", "baseline_heuristic"]
CalibrationFitSource = Literal["none", "validation_only"]
ScoreType = Literal["raw_change_score", "calibrated_probability"]

MODEL_VERSIONS: dict[str, str] = {
    "rgb_diff_baseline": "rgb-diff-1.0.0",
    "rgb_signed_5x5": "rgb-signed-5x5-1.0.0",
    "siamese_unet_resnet34": "siamese-unet-resnet34-1.0.0",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROVENANCE_ID_RE = re.compile(r"^prov-[0-9a-f]{16}$")


class ThresholdProvenance(BaseModel):
    """Audit record describing the decision threshold applied to a score map."""

    value: float = Field(ge=0.0, le=1.0)
    selected_on: ThresholdSelectionSource = "baseline_heuristic"
    selection_criterion: str | None = None
    reference_split: str | None = None

    @field_validator("selection_criterion", "reference_split")
    @classmethod
    def _strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class CalibrationProvenance(BaseModel):
    """Audit record describing probability calibration state and guardrails."""

    method: CalibrationMethod = "none"
    fitted_on: CalibrationFitSource = "none"
    score_type: ScoreType = "raw_change_score"
    confidence_available: bool = False
    confidence_reason: str | None = DEFAULT_UNAVAILABLE_REASON
    calibration_version: str | None = None

    @field_validator("calibration_version")
    @classmethod
    def _strip_calibration_version(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_guardrails(self) -> CalibrationProvenance:
        if self.confidence_available:
            if self.method == "none":
                raise ValueError(
                    "confidence_available=True requires calibration method != 'none'"
                )
            if self.fitted_on != "validation_only":
                raise ValueError(
                    "Calibrated confidence must be fitted on 'validation_only' data"
                )
            if self.score_type != "calibrated_probability":
                raise ValueError(
                    "confidence_available=True requires score_type='calibrated_probability'"
                )
        else:
            if self.score_type != "raw_change_score":
                raise ValueError(
                    "When confidence_available is False, score_type must be "
                    "'raw_change_score'"
                )
            if not self.confidence_reason or not self.confidence_reason.strip():
                raise ValueError(
                    "confidence_reason is required when confidence_available is False"
                )
        return self


def _canonical_provenance_payload(
    *,
    schema_version: str,
    model_name: str,
    model_version: str,
    encoder: str | None,
    checkpoint_sha256: str | None,
    checkpoint_ref: str | None,
    fallback_used: bool,
    fallback_reason: str | None,
    threshold: ThresholdProvenance,
    calibration: CalibrationProvenance,
    evidence_version: int | None,
    dataset_id: str | None,
    dataset_revision: str | None,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "model_name": model_name,
        "model_version": model_version,
        "encoder": encoder,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_ref": checkpoint_ref,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "threshold": {
            "value": round(float(threshold.value), 8),
            "selected_on": threshold.selected_on,
            "selection_criterion": threshold.selection_criterion,
            "reference_split": threshold.reference_split,
        },
        "calibration": {
            "method": calibration.method,
            "fitted_on": calibration.fitted_on,
            "score_type": calibration.score_type,
            "confidence_available": calibration.confidence_available,
            "confidence_reason": calibration.confidence_reason,
            "calibration_version": calibration.calibration_version,
        },
        "evidence_version": evidence_version,
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
    }


def compute_provenance_id(
    *,
    schema_version: str = PROVENANCE_SCHEMA_VERSION,
    model_name: str,
    model_version: str,
    encoder: str | None = None,
    checkpoint_sha256: str | None = None,
    checkpoint_ref: str | None = None,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    threshold: ThresholdProvenance,
    calibration: CalibrationProvenance,
    evidence_version: int | None = None,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
) -> str:
    """Return a deterministic ``prov-<16 hex>`` SHA-256 tag for provenance fields."""
    payload = _canonical_provenance_payload(
        schema_version=schema_version,
        model_name=model_name,
        model_version=model_version,
        encoder=encoder,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_ref=checkpoint_ref,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        threshold=threshold,
        calibration=calibration,
        evidence_version=evidence_version,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"prov-{digest}"


class InferenceProvenance(BaseModel):
    """Structured provenance tag attached to every ML inference output."""

    schema_version: str = Field(default=PROVENANCE_SCHEMA_VERSION, min_length=1)
    provenance_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    encoder: str | None = None
    checkpoint_sha256: str | None = None
    checkpoint_ref: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    threshold: ThresholdProvenance
    calibration: CalibrationProvenance
    evidence_version: int | None = Field(default=None, ge=1)
    dataset_id: str | None = None
    dataset_revision: str | None = None

    @field_validator("checkpoint_sha256")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not _SHA256_RE.fullmatch(normalized):
            raise ValueError(
                f"checkpoint_sha256 must be a 64-character lowercase hex digest, got {value!r}"
            )
        return normalized

    @field_validator("checkpoint_ref")
    @classmethod
    def _reject_full_paths(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if "/" in cleaned or "\\" in cleaned:
            raise ValueError(
                "checkpoint_ref must be a basename or label without directory separators"
            )
        return cleaned

    @field_validator("provenance_id")
    @classmethod
    def _validate_provenance_id_format(cls, value: str) -> str:
        if not _PROVENANCE_ID_RE.fullmatch(value):
            raise ValueError(
                f"provenance_id must match 'prov-<16 lowercase hex>', got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _validate_integrity(self) -> InferenceProvenance:
        if self.fallback_used and (
            not self.fallback_reason or not self.fallback_reason.strip()
        ):
            raise ValueError("fallback_reason is required when fallback_used is True")
        expected_id = compute_provenance_id(
            schema_version=self.schema_version,
            model_name=self.model_name,
            model_version=self.model_version,
            encoder=self.encoder,
            checkpoint_sha256=self.checkpoint_sha256,
            checkpoint_ref=self.checkpoint_ref,
            fallback_used=self.fallback_used,
            fallback_reason=self.fallback_reason,
            threshold=self.threshold,
            calibration=self.calibration,
            evidence_version=self.evidence_version,
            dataset_id=self.dataset_id,
            dataset_revision=self.dataset_revision,
        )
        if self.provenance_id != expected_id:
            raise ValueError(
                f"provenance_id mismatch: got {self.provenance_id}, expected {expected_id}"
            )
        return self

    def to_tags(self) -> dict[str, Any]:
        """Return a flat, export-friendly dictionary of provenance tags."""
        return {
            "provenance_id": self.provenance_id,
            "provenance_schema_version": self.schema_version,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "encoder": self.encoder,
            "checkpoint_ref": self.checkpoint_ref,
            "checkpoint_sha256": self.checkpoint_sha256,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "decision_threshold": self.threshold.value,
            "threshold_selected_on": self.threshold.selected_on,
            "threshold_selection_criterion": self.threshold.selection_criterion,
            "threshold_reference_split": self.threshold.reference_split,
            "calibration_method": self.calibration.method,
            "calibration_fitted_on": self.calibration.fitted_on,
            "calibration_version": self.calibration.calibration_version,
            "score_type": self.calibration.score_type,
            "confidence_available": self.calibration.confidence_available,
            "confidence_reason": self.calibration.confidence_reason,
            "evidence_version": self.evidence_version,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
        }


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_inference_provenance(
    *,
    model_name: str,
    decision_threshold: float = 0.5,
    model_version: str | None = None,
    encoder: str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_sha256: str | None = None,
    checkpoint_ref: str | None = None,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    threshold_selected_on: ThresholdSelectionSource = "baseline_heuristic",
    threshold_selection_criterion: str | None = None,
    threshold_reference_split: str | None = None,
    calibration_config: ThresholdAndCalibrationConfig | None = None,
    calibration_method: CalibrationMethod = "none",
    calibration_fitted_on: CalibrationFitSource = "none",
    score_type: ScoreType = "raw_change_score",
    confidence_available: bool = False,
    confidence_reason: str | None = DEFAULT_UNAVAILABLE_REASON,
    calibration_version: str | None = None,
    evidence_version: int | None = None,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
) -> InferenceProvenance:
    """Build a validated :class:`InferenceProvenance` tag for an inference output.

    When ``checkpoint_path`` points to an existing local file, its SHA-256 digest
    is computed automatically and only the basename is stored in ``checkpoint_ref``
    so machine-specific paths never leak into API responses or exports.
    """
    resolved_model_version = model_version or MODEL_VERSIONS.get(
        model_name, f"{model_name}-unversioned"
    )
    resolved_encoder = encoder
    if resolved_encoder is None and model_name == "siamese_unet_resnet34":
        resolved_encoder = "resnet34"

    resolved_ckpt_ref = checkpoint_ref
    resolved_ckpt_sha = checkpoint_sha256
    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        if resolved_ckpt_ref is None:
            resolved_ckpt_ref = ckpt.name
        if resolved_ckpt_sha is None and ckpt.is_file():
            resolved_ckpt_sha = compute_file_sha256(ckpt)

    if calibration_config is not None:
        threshold_val = calibration_config.decision_threshold
        sel_on = calibration_config.threshold_selected_on
        cal_method = calibration_config.calibration_method
        cal_fit = calibration_config.calibration_fitted_on
        cal_score_type = calibration_config.score_type
        cal_conf_avail = calibration_config.confidence_available
        cal_reason = None if cal_conf_avail else (confidence_reason or DEFAULT_UNAVAILABLE_REASON)
    else:
        threshold_val = decision_threshold
        sel_on = threshold_selected_on
        cal_method = calibration_method
        cal_fit = calibration_fitted_on
        cal_score_type = score_type
        cal_conf_avail = confidence_available
        cal_reason = None if cal_conf_avail else confidence_reason

    threshold = ThresholdProvenance(
        value=threshold_val,
        selected_on=sel_on,
        selection_criterion=threshold_selection_criterion,
        reference_split=threshold_reference_split,
    )
    calibration = CalibrationProvenance(
        method=cal_method,
        fitted_on=cal_fit,
        score_type=cal_score_type,
        confidence_available=cal_conf_avail,
        confidence_reason=cal_reason,
        calibration_version=calibration_version,
    )
    prov_id = compute_provenance_id(
        schema_version=PROVENANCE_SCHEMA_VERSION,
        model_name=model_name,
        model_version=resolved_model_version,
        encoder=resolved_encoder,
        checkpoint_sha256=resolved_ckpt_sha,
        checkpoint_ref=resolved_ckpt_ref,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        threshold=threshold,
        calibration=calibration,
        evidence_version=evidence_version,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
    )
    return InferenceProvenance(
        schema_version=PROVENANCE_SCHEMA_VERSION,
        provenance_id=prov_id,
        model_name=model_name,
        model_version=resolved_model_version,
        encoder=resolved_encoder,
        checkpoint_sha256=resolved_ckpt_sha,
        checkpoint_ref=resolved_ckpt_ref,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        threshold=threshold,
        calibration=calibration,
        evidence_version=evidence_version,
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
    )


def build_provenance_from_config(
    ml_config: MLConfig,
    *,
    model_name: str | None = None,
    model_version: str | None = None,
    decision_threshold: float | None = None,
    threshold_selected_on: ThresholdSelectionSource | None = None,
    threshold_selection_criterion: str | None = None,
    threshold_reference_split: str | None = None,
    checkpoint_path: str | Path | None = None,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    calibration_version: str | None = None,
    confidence_reason: str | None = DEFAULT_UNAVAILABLE_REASON,
    evidence_version: int | None = None,
) -> InferenceProvenance:
    """Create an :class:`InferenceProvenance` from an :class:`ml.config.MLConfig`."""
    resolved_model = model_name or ml_config.model.primary_model
    resolved_encoder = (
        ml_config.model.encoder if resolved_model == "siamese_unet_resnet34" else None
    )
    primary_id = ml_config.primary_split.dataset_id
    primary_record = next(
        (r for r in ml_config.dataset_permissions if r.dataset_id == primary_id),
        None,
    )
    cal = ml_config.calibration
    effective_threshold = (
        cal.decision_threshold if decision_threshold is None else decision_threshold
    )
    effective_selected_on = (
        cal.threshold_selected_on
        if threshold_selected_on is None
        else threshold_selected_on
    )
    return build_inference_provenance(
        model_name=resolved_model,
        model_version=model_version,
        encoder=resolved_encoder,
        decision_threshold=effective_threshold,
        threshold_selected_on=effective_selected_on,
        threshold_selection_criterion=threshold_selection_criterion,
        threshold_reference_split=threshold_reference_split,
        calibration_method=cal.calibration_method,
        calibration_fitted_on=cal.calibration_fitted_on,
        score_type=cal.score_type,
        confidence_available=cal.confidence_available,
        confidence_reason=confidence_reason,
        calibration_version=calibration_version,
        checkpoint_path=checkpoint_path,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        evidence_version=evidence_version,
        dataset_id=primary_id,
        dataset_revision=primary_record.pinned_revision if primary_record else None,
    )


def attach_provenance_to_output(
    output: BaseModel | Mapping[str, Any],
    provenance: InferenceProvenance,
) -> dict[str, Any]:
    """Attach a validated provenance block and check output field consistency.

    Raises :class:`ValueError` when ``output`` carries conflicting model name,
    decision threshold, score type, or confidence-availability fields.
    """
    payload = (
        output.model_dump()
        if isinstance(output, BaseModel)
        else dict(output)
    )
    if "model_name" in payload and payload["model_name"] != provenance.model_name:
        raise ValueError(
            f"Output model_name '{payload['model_name']}' does not match "
            f"provenance model_name '{provenance.model_name}'"
        )
    if (
        "decision_threshold" in payload
        and abs(float(payload["decision_threshold"]) - provenance.threshold.value) > 1e-9
    ):
        raise ValueError(
            f"Output decision_threshold {payload['decision_threshold']} does not match "
            f"provenance threshold {provenance.threshold.value}"
        )
    if (
        "score_type" in payload
        and payload["score_type"] != provenance.calibration.score_type
    ):
        raise ValueError(
            f"Output score_type '{payload['score_type']}' does not match "
            f"provenance score_type '{provenance.calibration.score_type}'"
        )
    if (
        "confidence_available" in payload
        and bool(payload["confidence_available"])
        != provenance.calibration.confidence_available
    ):
        raise ValueError(
            f"Output confidence_available={payload['confidence_available']} does not "
            f"match provenance confidence_available={provenance.calibration.confidence_available}"
        )

    payload["provenance"] = provenance.model_dump()
    return payload


def verify_output_provenance(payload: Mapping[str, Any]) -> InferenceProvenance:
    """Validate embedded provenance in an inference output dict and check consistency."""
    raw = payload.get("provenance")
    if not isinstance(raw, Mapping):
        raise ValueError("Inference payload is missing a valid 'provenance' mapping")
    provenance = InferenceProvenance.model_validate(raw)
    attach_provenance_to_output(payload, provenance)
    return provenance
