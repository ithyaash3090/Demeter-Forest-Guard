"""Blinded second-review schema, confounder adjudication, and small-clearing audit hooks.

Supports issue #158 by validating external licensed reference metadata without
committing private data or model weights, enforcing blinded second-review
isolation across seasonal crops, burns, regrowth, and low-cloud visibility,
tracking adjudication/disagreement/uncertainty, and auditing small clearings
(< 500 px) alongside #148 (``ml.patch_recall.patch_counts``).

All outputs preserve the mandatory RGB fallback, avoid uncalibrated confidence
claims, and enforce a strict no-inference-of-illegality guardrail.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, deque
from datetime import date, datetime
from importlib.util import find_spec
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

_HAS_SCIPY = find_spec("scipy") is not None

StratumType = Literal[
    "seasonal_crop",
    "burn",
    "regrowth",
    "low_cloud_visibility",
    "confirmed_forest_loss",
    "other",
]

REQUIRED_SPECIFICITY_STRATA: tuple[StratumType, ...] = (
    "seasonal_crop",
    "burn",
    "regrowth",
    "low_cloud_visibility",
)

InterpretationLabel = Literal[
    "forest_loss",
    "seasonal_crop",
    "fire_burn",
    "secondary_regrowth",
    "low_cloud_visibility",
    "no_change",
    "uncertain",
]

ALL_INTERPRETATION_LABELS: tuple[InterpretationLabel, ...] = (
    "forest_loss",
    "seasonal_crop",
    "fire_burn",
    "secondary_regrowth",
    "low_cloud_visibility",
    "no_change",
    "uncertain",
)

ConfounderTag = Literal[
    "seasonal_crop",
    "burn",
    "regrowth",
    "low_cloud_visibility",
    "shadow",
    "sensor_artifact",
]

ResolutionStatus = Literal[
    "agreed_without_adjudication",
    "resolved_by_adjudication",
    "unresolved_uncertain",
    "held_low_cloud_visibility",
]

SMALL_CLEARING_PIXEL_LIMIT = 500
DEFAULT_PATCH_IOU = 0.25
MIN_USABLE_VISIBILITY_FRACTION = 0.70

STRIPPED_BLINDING_FIELDS: tuple[str, ...] = (
    "primary_prediction",
    "primary_reviewer_verdict",
    "model_scores",
    "priority_rank",
    "legal_conclusion",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ILLEGALITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\billegal\s+(?:logging|clearing|deforestation|cutting)\b", re.IGNORECASE),
    re.compile(r"\bunlawful\b", re.IGNORECASE),
    re.compile(r"\bcriminal\b", re.IGNORECASE),
    re.compile(r"\bprosecut(?:e|ion)\b", re.IGNORECASE),
    re.compile(r"\bviolation\s+of\s+law\b", re.IGNORECASE),
)

SCOPE_LIMITATION_NOTICE = (
    "Blinded site interpretations and external reference overlays evaluate visual and "
    "spectral specificity only; satellite detections and adjudication records never "
    "establish illegal logging or legal conclusions, do not claim calibrated accuracy "
    "without validation-only calibration, and preserve the RGB baseline fallback."
)


def _reject_illegality_inference(text: str | None, field_name: str) -> str | None:
    if text is None:
        return None
    cleaned = text.strip()
    if not cleaned:
        return ""
    for pattern in _ILLEGALITY_PATTERNS:
        if pattern.search(cleaned):
            raise ValueError(
                f"{field_name} must avoid any inference of illegality (matched {pattern.pattern!r})"
            )
    return cleaned


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _clean_string_list(values: list[str]) -> list[str]:
    return [item.strip() for item in values if item.strip()]


def make_blinded_token(case_id: str, review_round: str, salt: str = "") -> str:
    """Create a deterministic opaque token so second reviewers do not see site IDs or ranks."""
    clean_case = _require_non_blank(case_id, "case_id")
    clean_round = _require_non_blank(review_round, "review_round")
    digest = hashlib.sha256(f"{clean_round}:{clean_case}:{salt}".encode()).hexdigest()
    return f"bv-{digest[:16]}"


class ExternalReferenceInput(BaseModel):
    """Audited external licensed reference sample metadata (data/weights stay out of Git)."""

    reference_id: str = Field(min_length=1)
    source_provider: str = Field(min_length=1)
    license_name: str = Field(min_length=1)
    license_reference: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    permitted_for_validation: bool
    private_data_excluded_from_git: bool = True
    source_dates: list[date] = Field(min_length=1)
    acquisition_window_start: date | None = None
    acquisition_window_end: date | None = None
    spatial_resolution_m: float | None = Field(default=None, gt=0.0)
    archive_sha256: str | None = None
    missing_inputs: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    no_illegality_inference: Literal[True] = True

    @field_validator("reference_id", "source_provider", "license_name", "license_reference", "attribution")
    @classmethod
    def _validate_text_fields(cls, value: str, info) -> str:
        cleaned = _require_non_blank(value, info.field_name)
        _reject_illegality_inference(cleaned, info.field_name)
        return cleaned

    @field_validator("archive_sha256")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        lowered = value.strip().lower()
        if not _SHA256_RE.fullmatch(lowered):
            raise ValueError("archive_sha256 must be a 64-character lowercase hex digest")
        return lowered

    @field_validator("spatial_resolution_m")
    @classmethod
    def _validate_resolution(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("spatial_resolution_m must be finite and positive")
        return value

    @field_validator("missing_inputs", "limitations")
    @classmethod
    def _validate_notes_lists(cls, values: list[str], info) -> list[str]:
        cleaned = _clean_string_list(values)
        for item in cleaned:
            _reject_illegality_inference(item, info.field_name)
        return cleaned

    @model_validator(mode="after")
    def _enforce_license_and_dates(self) -> ExternalReferenceInput:
        if not self.permitted_for_validation:
            raise ValueError(
                f"Reference {self.reference_id} is not permitted_for_validation"
            )
        if not self.private_data_excluded_from_git:
            raise ValueError(
                "Private licensed reference imagery and weights must remain excluded from Git"
            )
        self.source_dates = sorted(self.source_dates)
        if (
            self.acquisition_window_start is not None
            and self.acquisition_window_end is not None
            and self.acquisition_window_start > self.acquisition_window_end
        ):
            raise ValueError("acquisition_window_start must not follow acquisition_window_end")
        if self.acquisition_window_start is not None and any(
            d < self.acquisition_window_start for d in self.source_dates
        ):
            raise ValueError("source_dates precede acquisition_window_start")
        if self.acquisition_window_end is not None and any(
            d > self.acquisition_window_end for d in self.source_dates
        ):
            raise ValueError("source_dates follow acquisition_window_end")
        if not self.limitations:
            self.limitations = [
                "External reference dates and spatial scale differ from Sentinel-2 10 m tiles."
            ]
        return self


class BlindedReviewPacket(BaseModel):
    """Sanitized review packet presented to a blinded second reviewer."""

    blinded_token: str = Field(min_length=1)
    review_round: str = Field(min_length=1)
    site_region: str = Field(min_length=1)
    stratum: StratumType
    source_dates: list[date] = Field(min_length=1)
    reference_ids: list[str] = Field(min_length=1)
    usable_coverage_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    rgb_fallback_available: Literal[True] = True
    rgb_fallback_preview_id: str | None = None
    primary_prediction_exposed: Literal[False] = False
    primary_reviewer_verdict_exposed: Literal[False] = False
    model_scores_exposed: Literal[False] = False
    priority_rank_exposed: Literal[False] = False
    blinded_fields_stripped: tuple[str, ...] = STRIPPED_BLINDING_FIELDS
    missing_inputs: list[str] = Field(default_factory=list)
    notes_for_reviewer: str = ""

    @field_validator("blinded_token", "review_round", "site_region")
    @classmethod
    def _validate_identifiers(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("notes_for_reviewer")
    @classmethod
    def _validate_reviewer_note(cls, value: str) -> str:
        return _reject_illegality_inference(value, "notes_for_reviewer") or ""

    @model_validator(mode="after")
    def _enforce_blinding_contract(self) -> BlindedReviewPacket:
        missing_stripped = set(STRIPPED_BLINDING_FIELDS) - set(self.blinded_fields_stripped)
        if missing_stripped:
            raise ValueError(
                f"Blinded packet must strip required fields: {sorted(missing_stripped)}"
            )
        self.source_dates = sorted(self.source_dates)
        return self


class BlindedProtocolMapping(BaseModel):
    """Internal mapping linking an opaque blinded token back to case_id for adjudication."""

    blinded_token: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    review_round: str = Field(min_length=1)
    stripped_payload_keys: tuple[str, ...] = ()


def build_blinded_review_packet(
    *,
    case_id: str,
    review_round: str,
    site_region: str,
    stratum: StratumType,
    source_dates: list[date],
    references: list[ExternalReferenceInput],
    case_payload: dict[str, Any] | None = None,
    usable_coverage_fraction: float | None = None,
    rgb_fallback_preview_id: str | None = None,
    missing_inputs: list[str] | None = None,
    notes_for_reviewer: str = "",
    salt: str = "",
) -> tuple[BlindedReviewPacket, BlindedProtocolMapping]:
    """Strip primary predictions, verdicts, scores, ranks, and legal claims before second review."""
    if not references:
        raise ValueError("At least one validated ExternalReferenceInput is required")
    token = make_blinded_token(case_id, review_round, salt=salt)
    payload = case_payload or {}
    stripped = tuple(sorted(key for key in payload if key in set(STRIPPED_BLINDING_FIELDS)))
    packet = BlindedReviewPacket(
        blinded_token=token,
        review_round=review_round,
        site_region=site_region,
        stratum=stratum,
        source_dates=source_dates,
        reference_ids=[ref.reference_id for ref in references],
        usable_coverage_fraction=usable_coverage_fraction,
        rgb_fallback_preview_id=rgb_fallback_preview_id,
        missing_inputs=_clean_string_list(list(missing_inputs or [])),
        notes_for_reviewer=notes_for_reviewer,
    )
    mapping = BlindedProtocolMapping(
        blinded_token=token,
        case_id=_require_non_blank(case_id, "case_id"),
        review_round=_require_non_blank(review_round, "review_round"),
        stripped_payload_keys=stripped,
    )
    return packet, mapping


class ReviewerInterpretation(BaseModel):
    """Single primary or blinded second-review site interpretation."""

    blinded_token: str = Field(min_length=1)
    reviewer_id: str = Field(min_length=1)
    role: Literal["primary", "blinded_second"]
    blinded_to_primary: bool
    interpretation_label: InterpretationLabel
    confounder_tags: tuple[ConfounderTag, ...] = ()
    visibility_ok: bool = True
    usable_coverage_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertain: bool = False
    uncertainty_reason: str | None = None
    rgb_fallback_reviewed: bool = True
    reviewed_at: datetime
    source_dates_seen: list[date] = Field(min_length=1)
    notes: str = ""

    @field_validator("blinded_token", "reviewer_id")
    @classmethod
    def _validate_ids(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("notes", "uncertainty_reason")
    @classmethod
    def _validate_safe_text(cls, value: str | None, info) -> str | None:
        return _reject_illegality_inference(value, info.field_name)

    @model_validator(mode="after")
    def _validate_review_invariants(self) -> ReviewerInterpretation:
        if self.role == "blinded_second" and not self.blinded_to_primary:
            raise ValueError("Second review must preserve blinded_to_primary=True")
        if (
            self.usable_coverage_fraction is not None
            and not math.isfinite(self.usable_coverage_fraction)
        ):
            raise ValueError("usable_coverage_fraction must be finite")
        needs_reason = (
            self.uncertain
            or self.interpretation_label == "uncertain"
            or not self.visibility_ok
        )
        if needs_reason and (not self.uncertainty_reason or not self.uncertainty_reason.strip()):
            raise ValueError(
                "uncertainty_reason is required for uncertain or low-visibility interpretations"
            )
        self.source_dates_seen = sorted(self.source_dates_seen)
        self.notes = (self.notes or "").strip()
        return self


class BlindedReviewPair(BaseModel):
    """Paired primary and blinded second review for a single case and specificity stratum."""

    case_id: str = Field(min_length=1)
    blinded_token: str = Field(min_length=1)
    stratum: StratumType
    reference_ids: list[str] = Field(min_length=1)
    primary: ReviewerInterpretation
    second: ReviewerInterpretation

    @model_validator(mode="after")
    def _validate_pair_isolation(self) -> BlindedReviewPair:
        if self.primary.role != "primary" or self.second.role != "blinded_second":
            raise ValueError("BlindedReviewPair requires one primary and one blinded_second review")
        if self.primary.reviewer_id == self.second.reviewer_id:
            raise ValueError("Primary and blinded second reviewers must be distinct")
        if (
            self.primary.blinded_token != self.blinded_token
            or self.second.blinded_token != self.blinded_token
        ):
            raise ValueError("Reviewer tokens must match pair blinded_token")
        return self

    @property
    def is_disagreement(self) -> bool:
        return self.primary.interpretation_label != self.second.interpretation_label

    @property
    def is_uncertain(self) -> bool:
        return (
            self.primary.uncertain
            or self.second.uncertain
            or self.primary.interpretation_label == "uncertain"
            or self.second.interpretation_label == "uncertain"
        )

    @property
    def is_low_cloud(self) -> bool:
        low_cov = any(
            frac is not None and frac < MIN_USABLE_VISIBILITY_FRACTION
            for frac in (
                self.primary.usable_coverage_fraction,
                self.second.usable_coverage_fraction,
            )
        )
        return (
            self.stratum == "low_cloud_visibility"
            or not self.primary.visibility_ok
            or not self.second.visibility_ok
            or low_cov
            or "low_cloud_visibility" in (
                self.primary.interpretation_label,
                self.second.interpretation_label,
            )
            or "low_cloud_visibility" in self.primary.confounder_tags
            or "low_cloud_visibility" in self.second.confounder_tags
        )


class AdjudicationRecord(BaseModel):
    """Adjudication outcome recording agreement, disagreement, uncertainty, or cloud hold."""

    case_id: str = Field(min_length=1)
    blinded_token: str = Field(min_length=1)
    adjudicator_id: str | None = None
    final_label: InterpretationLabel
    resolution_status: ResolutionStatus
    adjudication_reason: str = Field(min_length=1)
    preserved_rgb_fallback: Literal[True] = True
    confidence_available: Literal[False] = False
    score_type: Literal["raw_change_score"] = "raw_change_score"
    inference_of_illegality: Literal[False] = False
    missing_inputs: list[str] = Field(default_factory=list)
    adjudicated_at: datetime

    @field_validator("case_id", "blinded_token", "adjudication_reason")
    @classmethod
    def _validate_required_text(cls, value: str, info) -> str:
        cleaned = _require_non_blank(value, info.field_name)
        _reject_illegality_inference(cleaned, info.field_name)
        return cleaned

    @field_validator("missing_inputs")
    @classmethod
    def _validate_missing_inputs(cls, values: list[str]) -> list[str]:
        return _clean_string_list(values)


class PatchCountsSummary(BaseModel):
    """Validated #148 one-to-one 8-connected component counts (small < 500 px)."""

    small_detected: int = Field(ge=0)
    small_missed: int = Field(ge=0)
    large_detected: int = Field(ge=0)
    large_missed: int = Field(ge=0)
    unmatched_predictions: int = Field(ge=0)
    split_labels: int = Field(ge=0)
    merged_predictions: int = Field(ge=0)

    @property
    def small_total(self) -> int:
        return self.small_detected + self.small_missed

    @property
    def small_recall(self) -> float | None:
        return self.small_detected / self.small_total if self.small_total else None


class SmallClearingAuditRecord(BaseModel):
    """Per-case small-clearing (#148) audit coupled with blinded specificity stratum."""

    case_id: str = Field(min_length=1)
    blinded_token: str = Field(min_length=1)
    stratum: StratumType
    resolution_status: ResolutionStatus
    model_name: str = Field(min_length=1)
    min_iou: float = Field(default=DEFAULT_PATCH_IOU, gt=0.0, le=1.0)
    small_threshold_pixels: int = Field(default=SMALL_CLEARING_PIXEL_LIMIT, gt=0)
    primary_patch_counts: PatchCountsSummary
    rgb_fallback_patch_counts: PatchCountsSummary | None = None
    small_clearing_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    rgb_fallback_small_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    confounder_unmatched_predictions: int = Field(ge=0)
    audit_flags: tuple[str, ...] = ()
    rgb_fallback_preserved: Literal[True] = True
    confidence_available: Literal[False] = False


def compute_cohens_kappa(pairs: list[BlindedReviewPair]) -> float | None:
    """Compute unweighted Cohen's kappa across primary vs. blinded second reviews."""
    total = len(pairs)
    if total == 0:
        return None
    primary_counts = Counter(p.primary.interpretation_label for p in pairs)
    second_counts = Counter(p.second.interpretation_label for p in pairs)
    agree = sum(
        1 for p in pairs if p.primary.interpretation_label == p.second.interpretation_label
    )
    p_o = agree / total
    p_e = sum(
        (primary_counts[lbl] / total) * (second_counts[lbl] / total)
        for lbl in ALL_INTERPRETATION_LABELS
    )
    denom = 1.0 - p_e
    if denom <= 0.0:
        return None
    return round((p_o - p_e) / denom, 6)


def _validate_adjudication_against_pair(
    pair: BlindedReviewPair,
    record: AdjudicationRecord,
    *,
    require_independent_adjudicator: bool = True,
) -> None:
    if record.case_id != pair.case_id or record.blinded_token != pair.blinded_token:
        raise ValueError("AdjudicationRecord case_id/blinded_token mismatch with review pair")
    if pair.is_low_cloud and record.final_label not in ("low_cloud_visibility", "uncertain"):
        raise ValueError(
            "Low-cloud visibility cases cannot resolve to forest_loss or no_change without clear imagery"
        )
    if pair.is_low_cloud and record.resolution_status not in (
        "held_low_cloud_visibility",
        "unresolved_uncertain",
    ):
        raise ValueError(
            "Low-cloud visibility cases must retain held_low_cloud_visibility or unresolved_uncertain status"
        )
    if pair.is_disagreement and record.resolution_status == "agreed_without_adjudication":
        raise ValueError("Disagreement pairs cannot use agreed_without_adjudication")
    if record.resolution_status == "resolved_by_adjudication":
        if not record.adjudicator_id or not record.adjudicator_id.strip():
            raise ValueError("resolved_by_adjudication requires an adjudicator_id")
        if require_independent_adjudicator and record.adjudicator_id in (
            pair.primary.reviewer_id,
            pair.second.reviewer_id,
        ):
            raise ValueError(
                "Independent adjudicator_id must differ from primary and second reviewers"
            )


def _label_8_connected(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected True components in a 2D boolean mask without SciPy."""
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    count = 0
    for r0 in range(height):
        for c0 in range(width):
            if not mask[r0, c0] or labels[r0, c0] != 0:
                continue
            count += 1
            labels[r0, c0] = count
            queue: deque[tuple[int, int]] = deque([(r0, c0)])
            while queue:
                r, c = queue.popleft()
                for dr in (-1, 0, 1):
                    nr = r + dr
                    if not (0 <= nr < height):
                        continue
                    for dc in (-1, 0, 1):
                        nc = c + dc
                        if (dr or dc) and 0 <= nc < width and mask[nr, nc] and labels[nr, nc] == 0:
                            labels[nr, nc] = count
                            queue.append((nr, nc))
    return labels, count


def _patch_counts_numpy(
    prediction: np.ndarray,
    truth: np.ndarray,
    *,
    min_iou: float = DEFAULT_PATCH_IOU,
) -> dict[str, int]:
    """Pure-NumPy fallback matching ml.patch_recall.patch_counts semantics for SciPy-free CI."""
    if prediction.shape != truth.shape or truth.ndim != 2 or not truth.size:
        raise ValueError("Expected two aligned nonempty 2D masks")
    if not 0 < min_iou <= 1:
        raise ValueError("Expected an IoU in (0, 1]")

    actual, n = _label_8_connected(truth)
    predicted, m = _label_8_connected(prediction)
    sizes = np.bincount(actual.ravel(), minlength=n + 1)[1:]
    areas = np.bincount(predicted.ravel(), minlength=m + 1)[1:]

    overlaps: Counter[tuple[int, int]] = Counter()
    both_r, both_c = np.nonzero((actual > 0) & (predicted > 0))
    for r, c in zip(both_r.tolist(), both_c.tolist()):
        overlaps[(int(actual[r, c]) - 1, int(predicted[r, c]) - 1)] += 1

    truth_hits: Counter[int] = Counter()
    pred_hits: Counter[int] = Counter()
    adj: list[list[int]] = [[] for _ in range(n)]
    for (ti, pj), ov in overlaps.items():
        truth_hits[ti] += 1
        pred_hits[pj] += 1
        union = int(sizes[ti]) + int(areas[pj]) - ov
        if ov >= min_iou * union:
            adj[ti].append(pj)

    # Maximum bipartite matching via Kuhn's augmenting paths.
    match_pred = [-1] * m

    def dfs(ti: int, seen: list[bool]) -> bool:
        for pj in adj[ti]:
            if seen[pj]:
                continue
            seen[pj] = True
            if match_pred[pj] == -1 or dfs(match_pred[pj], seen):
                match_pred[pj] = ti
                return True
        return False

    matched_truth = [False] * n
    for ti in range(n):
        if dfs(ti, [False] * m):
            matched_truth[ti] = True

    detected = np.asarray(matched_truth, dtype=bool)
    small = sizes < SMALL_CLEARING_PIXEL_LIMIT
    return {
        "small_detected": int((detected & small).sum()) if n else 0,
        "small_missed": int((~detected & small).sum()) if n else 0,
        "large_detected": int((detected & ~small).sum()) if n else 0,
        "large_missed": int((~detected & ~small).sum()) if n else 0,
        "unmatched_predictions": int(m - int(detected.sum())),
        "split_labels": sum(1 for cnt in truth_hits.values() if cnt > 1),
        "merged_predictions": sum(1 for cnt in pred_hits.values() if cnt > 1),
    }


def _run_patch_audit(
    prediction_mask: np.ndarray,
    reference_mask: np.ndarray,
    *,
    min_iou: float,
) -> PatchCountsSummary:
    pred = np.asarray(prediction_mask, dtype=bool)
    ref = np.asarray(reference_mask, dtype=bool)
    if _HAS_SCIPY:
        from ml.patch_recall import patch_counts

        counts = patch_counts(pred, ref, min_iou=min_iou)
    else:
        counts = _patch_counts_numpy(pred, ref, min_iou=min_iou)
    return PatchCountsSummary(**counts)


class AdjudicationTracker:
    """Tracks external references, blinded review pairs, adjudications, and #148 small-clearing audits."""

    def __init__(self, *, require_independent_adjudicator: bool = True) -> None:
        self.require_independent_adjudicator = require_independent_adjudicator
        self.references: dict[str, ExternalReferenceInput] = {}
        self.pairs: dict[str, BlindedReviewPair] = {}
        self.adjudications: dict[str, AdjudicationRecord] = {}
        self.small_clearing_audits: dict[str, SmallClearingAuditRecord] = {}

    def register_reference(self, reference: ExternalReferenceInput) -> None:
        """Register validated external licensed reference metadata."""
        if reference.reference_id in self.references:
            raise ValueError(f"Duplicate reference_id: {reference.reference_id}")
        self.references[reference.reference_id] = reference

    def record_pair(self, pair: BlindedReviewPair) -> None:
        """Record a primary + blinded second review pair after verifying reference IDs."""
        if pair.case_id in self.pairs:
            raise ValueError(f"Duplicate case_id in tracker: {pair.case_id}")
        unknown_refs = [ref for ref in pair.reference_ids if ref not in self.references]
        if unknown_refs:
            raise ValueError(f"Unregistered external reference IDs: {unknown_refs}")
        self.pairs[pair.case_id] = pair

    def record_adjudication(self, record: AdjudicationRecord) -> None:
        """Record an adjudication outcome validated against its BlindedReviewPair."""
        pair = self.pairs.get(record.case_id)
        if pair is None:
            raise ValueError(f"Unknown case_id for adjudication: {record.case_id}")
        if record.case_id in self.adjudications:
            raise ValueError(f"Adjudication already recorded for {record.case_id}")
        _validate_adjudication_against_pair(
            pair,
            record,
            require_independent_adjudicator=self.require_independent_adjudicator,
        )
        self.adjudications[record.case_id] = record

    def auto_adjudicate_agreed_or_hold(
        self,
        *,
        case_id: str,
        adjudicated_at: datetime,
        missing_inputs: list[str] | None = None,
    ) -> AdjudicationRecord:
        """Create an automatic record only for unambiguous agreements or mandatory low-cloud holds."""
        pair = self.pairs.get(case_id)
        if pair is None:
            raise ValueError(f"Unknown case_id: {case_id}")
        if pair.is_low_cloud:
            record = AdjudicationRecord(
                case_id=pair.case_id,
                blinded_token=pair.blinded_token,
                final_label="low_cloud_visibility",
                resolution_status="held_low_cloud_visibility",
                adjudication_reason=(
                    "Held pending clearer optical or same-orbit radar follow-up (<70% visibility)."
                ),
                missing_inputs=list(missing_inputs or ["clear_followup_imagery"]),
                adjudicated_at=adjudicated_at,
            )
        elif pair.is_disagreement:
            raise ValueError(
                f"Case {case_id} has primary/second disagreement and requires explicit adjudication"
            )
        elif pair.is_uncertain:
            record = AdjudicationRecord(
                case_id=pair.case_id,
                blinded_token=pair.blinded_token,
                final_label="uncertain",
                resolution_status="unresolved_uncertain",
                adjudication_reason="Both reviewers or flags marked case uncertain; kept open.",
                missing_inputs=list(missing_inputs or []),
                adjudicated_at=adjudicated_at,
            )
        else:
            record = AdjudicationRecord(
                case_id=pair.case_id,
                blinded_token=pair.blinded_token,
                final_label=pair.primary.interpretation_label,
                resolution_status="agreed_without_adjudication",
                adjudication_reason="Primary and blinded second reviewer agreed without confounder hold.",
                missing_inputs=list(missing_inputs or []),
                adjudicated_at=adjudicated_at,
            )
        self.record_adjudication(record)
        return record

    def audit_small_clearing(
        self,
        *,
        case_id: str,
        model_name: str,
        prediction_mask: np.ndarray | None = None,
        reference_mask: np.ndarray | None = None,
        rgb_fallback_mask: np.ndarray | None = None,
        precomputed_patch_counts: dict[str, int] | PatchCountsSummary | None = None,
        precomputed_rgb_patch_counts: dict[str, int] | PatchCountsSummary | None = None,
        min_iou: float = DEFAULT_PATCH_IOU,
    ) -> SmallClearingAuditRecord:
        """Audit #148 small clearings (< 500 px) for a reviewed case, preserving RGB fallback."""
        pair = self.pairs.get(case_id)
        if pair is None:
            raise ValueError(f"Unknown case_id for small-clearing audit: {case_id}")
        adj = self.adjudications.get(case_id)
        if adj is None:
            raise ValueError(f"Case {case_id} must be adjudicated or held before small-clearing audit")

        if prediction_mask is not None and reference_mask is not None:
            primary_counts = _run_patch_audit(prediction_mask, reference_mask, min_iou=min_iou)
        elif precomputed_patch_counts is not None:
            primary_counts = (
                precomputed_patch_counts
                if isinstance(precomputed_patch_counts, PatchCountsSummary)
                else PatchCountsSummary(**precomputed_patch_counts)
            )
        else:
            raise ValueError(
                "Supply either (prediction_mask, reference_mask) or precomputed_patch_counts"
            )

        rgb_counts: PatchCountsSummary | None = None
        if rgb_fallback_mask is not None:
            if reference_mask is None:
                raise ValueError("rgb_fallback_mask requires reference_mask for #148 matching")
            rgb_counts = _run_patch_audit(rgb_fallback_mask, reference_mask, min_iou=min_iou)
        elif precomputed_rgb_patch_counts is not None:
            rgb_counts = (
                precomputed_rgb_patch_counts
                if isinstance(precomputed_rgb_patch_counts, PatchCountsSummary)
                else PatchCountsSummary(**precomputed_rgb_patch_counts)
            )

        flags: list[str] = []
        if primary_counts.small_missed > 0:
            flags.append("missed_small_clearing")
        if primary_counts.split_labels > 0:
            flags.append("split_small_clearing")
        if primary_counts.merged_predictions > 0:
            flags.append("merged_predictions")
        is_confounder = pair.stratum in ("seasonal_crop", "burn", "regrowth")
        confounder_fp = (
            primary_counts.unmatched_predictions
            if is_confounder and primary_counts.small_total == 0
            else 0
        )
        if is_confounder and primary_counts.unmatched_predictions > 0:
            flags.append("confounder_unmatched_prediction")
        if pair.is_low_cloud:
            flags.append("low_cloud_obscured")
        if (
            rgb_counts is not None
            and (
                rgb_counts.small_detected != primary_counts.small_detected
                or rgb_counts.unmatched_predictions != primary_counts.unmatched_predictions
            )
        ):
            flags.append("rgb_fallback_differs_on_small_clearings")

        record = SmallClearingAuditRecord(
            case_id=case_id,
            blinded_token=pair.blinded_token,
            stratum=pair.stratum,
            resolution_status=adj.resolution_status,
            model_name=_require_non_blank(model_name, "model_name"),
            min_iou=min_iou,
            primary_patch_counts=primary_counts,
            rgb_fallback_patch_counts=rgb_counts,
            small_clearing_recall=primary_counts.small_recall,
            rgb_fallback_small_recall=rgb_counts.small_recall if rgb_counts else None,
            confounder_unmatched_predictions=confounder_fp,
            audit_flags=tuple(flags),
        )
        self.small_clearing_audits[case_id] = record
        return record

    def _summarize_stratum(self, pairs: list[BlindedReviewPair]) -> dict[str, Any]:
        adjs = [self.adjudications[p.case_id] for p in pairs if p.case_id in self.adjudications]
        agreed = sum(1 for p in pairs if not p.is_disagreement)
        disagreed = sum(1 for p in pairs if p.is_disagreement)
        uncertain = sum(1 for p in pairs if p.is_uncertain)
        low_cloud_held = sum(
            1 for a in adjs if a.resolution_status == "held_low_cloud_visibility"
        )
        resolved = sum(1 for a in adjs if a.resolution_status == "resolved_by_adjudication")
        unresolved = sum(1 for a in adjs if a.resolution_status == "unresolved_uncertain")
        return {
            "cases": len(pairs),
            "agreed_cases": agreed,
            "disagreement_cases": disagreed,
            "uncertain_cases": uncertain,
            "resolved_by_adjudication_cases": resolved,
            "held_low_cloud_cases": low_cloud_held,
            "unresolved_uncertain_cases": unresolved,
            "raw_agreement_rate": round(agreed / len(pairs), 6) if pairs else None,
            "cohens_kappa": compute_cohens_kappa(pairs),
        }

    def summarize_adjudication(self) -> dict[str, Any]:
        """Compute pooled, per-stratum, and confusion-matrix adjudication metrics."""
        all_pairs = [self.pairs[k] for k in sorted(self.pairs)]
        by_stratum: dict[str, dict[str, Any]] = {}
        present_strata = sorted({p.stratum for p in all_pairs})
        for stratum in present_strata:
            subset = [p for p in all_pairs if p.stratum == stratum]
            by_stratum[stratum] = self._summarize_stratum(subset)

        covered_required = [s for s in REQUIRED_SPECIFICITY_STRATA if s in by_stratum]
        missing_required = [s for s in REQUIRED_SPECIFICITY_STRATA if s not in by_stratum]

        confusion: dict[str, dict[str, int]] = {}
        for p in all_pairs:
            row = confusion.setdefault(p.primary.interpretation_label, {})
            lbl = p.second.interpretation_label
            row[lbl] = row.get(lbl, 0) + 1

        rgb_reviewed = sum(
            1
            for p in all_pairs
            if p.primary.rgb_fallback_reviewed and p.second.rgb_fallback_reviewed
        )

        return {
            "pooled": self._summarize_stratum(all_pairs),
            "by_stratum": by_stratum,
            "covered_required_strata": covered_required,
            "missing_required_strata": missing_required,
            "all_required_strata_covered": len(missing_required) == 0,
            "confusion_matrix": confusion,
            "rgb_fallback_reviewed_cases": rgb_reviewed,
            "rgb_fallback_preserved": True,
        }

    def summarize_small_clearings(self) -> dict[str, Any]:
        """Aggregate #148 small-clearing diagnostics by stratum and resolution status."""
        audits = [self.small_clearing_audits[k] for k in sorted(self.small_clearing_audits)]
        if not audits:
            return {
                "audited_cases": 0,
                "small_threshold_pixels": SMALL_CLEARING_PIXEL_LIMIT,
                "min_iou": DEFAULT_PATCH_IOU,
                "pooled": {},
                "by_stratum": {},
                "rgb_fallback_audited_cases": 0,
                "rgb_fallback_preserved": True,
            }

        def pool_counts(items: list[SmallClearingAuditRecord]) -> dict[str, Any]:
            totals = {
                "cases": len(items),
                "small_detected": sum(i.primary_patch_counts.small_detected for i in items),
                "small_missed": sum(i.primary_patch_counts.small_missed for i in items),
                "large_detected": sum(i.primary_patch_counts.large_detected for i in items),
                "large_missed": sum(i.primary_patch_counts.large_missed for i in items),
                "unmatched_predictions": sum(
                    i.primary_patch_counts.unmatched_predictions for i in items
                ),
                "split_labels": sum(i.primary_patch_counts.split_labels for i in items),
                "merged_predictions": sum(i.primary_patch_counts.merged_predictions for i in items),
                "confounder_unmatched_predictions": sum(
                    i.confounder_unmatched_predictions for i in items
                ),
            }
            small_den = totals["small_detected"] + totals["small_missed"]
            totals["small_clearing_recall"] = (
                round(totals["small_detected"] / small_den, 6) if small_den else None
            )
            return totals

        by_stratum = {
            stratum: pool_counts([a for a in audits if a.stratum == stratum])
            for stratum in sorted({a.stratum for a in audits})
        }
        return {
            "audited_cases": len(audits),
            "small_threshold_pixels": SMALL_CLEARING_PIXEL_LIMIT,
            "min_iou": audits[0].min_iou,
            "pooled": pool_counts(audits),
            "by_stratum": by_stratum,
            "rgb_fallback_audited_cases": sum(
                1 for a in audits if a.rgb_fallback_patch_counts is not None
            ),
            "rgb_fallback_preserved": True,
        }

    def build_report(self) -> dict[str, Any]:
        """Build a complete JSON-safe report documenting inputs, adjudication, and #148 audits."""
        missing_inputs = sorted(
            {
                *(item for ref in self.references.values() for item in ref.missing_inputs),
                *(item for adj in self.adjudications.values() for item in adj.missing_inputs),
            }
        )
        all_dates = sorted(
            {d.isoformat() for ref in self.references.values() for d in ref.source_dates}
        )
        return {
            "schema_version": "blinded-validation-v1",
            "confidence_available": False,
            "score_type": "raw_change_score",
            "rgb_fallback_preserved": True,
            "inference_of_illegality": False,
            "private_data_excluded_from_git": True,
            "scope_limitation": SCOPE_LIMITATION_NOTICE,
            "source_dates": all_dates,
            "missing_inputs": missing_inputs,
            "references": [
                self.references[k].model_dump(mode="json") for k in sorted(self.references)
            ],
            "adjudication_summary": self.summarize_adjudication(),
            "small_clearing_audit": self.summarize_small_clearings(),
            "cases": [
                {
                    "case_id": k,
                    "blinded_token": self.pairs[k].blinded_token,
                    "stratum": self.pairs[k].stratum,
                    "primary_label": self.pairs[k].primary.interpretation_label,
                    "second_label": self.pairs[k].second.interpretation_label,
                    "disagreement": self.pairs[k].is_disagreement,
                    "uncertain": self.pairs[k].is_uncertain,
                    "low_cloud": self.pairs[k].is_low_cloud,
                    "adjudication": (
                        self.adjudications[k].model_dump(mode="json")
                        if k in self.adjudications
                        else None
                    ),
                    "small_clearing": (
                        self.small_clearing_audits[k].model_dump(mode="json")
                        if k in self.small_clearing_audits
                        else None
                    ),
                }
                for k in sorted(self.pairs)
            ],
        }


def export_blinded_validation_report(tracker: AdjudicationTracker) -> str:
    """Serialize the validation report to strict JSON (allow_nan=False)."""
    return json.dumps(tracker.build_report(), indent=2, allow_nan=False) + "\n"


def render_blinded_validation_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary of blinded validation, strata, and #148 small clearings."""
    adj = report["adjudication_summary"]
    pooled = adj["pooled"]
    kappa = "n/a" if pooled["cohens_kappa"] is None else f"{pooled['cohens_kappa']:.4f}"
    lines = [
        "# Blinded Forest-Specificity Validation Report",
        "",
        f"- **Schema:** `{report['schema_version']}` · **Confidence available:** `{report['confidence_available']}` · **RGB fallback preserved:** `{report['rgb_fallback_preserved']}`",
        f"- **Cases:** {pooled['cases']} · **Agreements:** {pooled['agreed_cases']} · **Disagreements:** {pooled['disagreement_cases']} · **Uncertain:** {pooled['uncertain_cases']} · **Cohen's kappa:** {kappa}",
        f"- **Missing required strata:** {', '.join(adj['missing_required_strata']) or 'none'}",
        "",
        "## Strata Breakdown",
        "",
        "| Stratum | Cases | Agreed | Disagreed | Uncertain | Held (Low Cloud) | Kappa |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stratum, stats in adj["by_stratum"].items():
        k_val = "n/a" if stats["cohens_kappa"] is None else f"{stats['cohens_kappa']:.4f}"
        lines.append(
            f"| {stratum} | {stats['cases']} | {stats['agreed_cases']} | "
            f"{stats['disagreement_cases']} | {stats['uncertain_cases']} | "
            f"{stats['held_low_cloud_cases']} | {k_val} |"
        )
    sc = report["small_clearing_audit"]
    if sc["audited_cases"] > 0:
        p = sc["pooled"]
        rec = "n/a" if p["small_clearing_recall"] is None else f"{p['small_clearing_recall']:.4f}"
        lines.extend([
            "",
            "## Small-Clearing Audit (#148, < 500 px)",
            "",
            f"- **Audited cases:** {sc['audited_cases']} · **Small detected:** {p['small_detected']} · **Small missed:** {p['small_missed']} · **Small recall:** {rec} · **Confounder unmatched predictions:** {p['confounder_unmatched_predictions']}",
        ])
    lines.extend(["", f"> {report['scope_limitation']}"])
    return "\n".join(lines) + "\n"


def validate_blinded_bundle(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a JSON-compatible bundle of licensed references, reviews, and #148 patch counts."""
    require_independent = bool(payload.get("require_independent_adjudicator", True))
    tracker = AdjudicationTracker(require_independent_adjudicator=require_independent)
    for raw_ref in payload.get("references", []):
        tracker.register_reference(ExternalReferenceInput(**raw_ref))
    for raw_pair in payload.get("pairs", []):
        tracker.record_pair(BlindedReviewPair(**raw_pair))
    for raw_adj in payload.get("adjudications", []):
        tracker.record_adjudication(AdjudicationRecord(**raw_adj))
    for raw_audit in payload.get("small_clearing_audits", []):
        tracker.audit_small_clearing(
            case_id=raw_audit["case_id"],
            model_name=raw_audit["model_name"],
            precomputed_patch_counts=raw_audit["primary_patch_counts"],
            precomputed_rgb_patch_counts=raw_audit.get("rgb_fallback_patch_counts"),
            min_iou=raw_audit.get("min_iou", DEFAULT_PATCH_IOU),
        )
    return tracker.build_report()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to validate a blinded validation JSON bundle and emit JSON/Markdown."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to blinded validation JSON bundle")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = json.loads(args.bundle.read_text(encoding="utf-8"))
    report = validate_blinded_bundle(payload)
    if args.output_json is not None:
        args.output_json.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    md = render_blinded_validation_markdown(report)
    if args.output_markdown is not None:
        args.output_markdown.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
