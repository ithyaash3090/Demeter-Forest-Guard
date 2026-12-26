"""Strict triage queue gating and confidence-display invariants."""

from __future__ import annotations

from dataclasses import dataclass

from ml.change_map_contract import DEFAULT_UNAVAILABLE_REASON

from .evidence import EvidenceEvaluation
from .models import ImageryState, QueueState


@dataclass(frozen=True)
class TriageRoutingResult:
    """Enforced queue routing, priority eligibility, and confidence guardrails."""

    queue_state: QueueState
    imagery_state: ImageryState
    priority_allowed: bool
    calibrated_confidence: float | None
    confidence_available: bool
    confidence_note: str | None
    reasons: tuple[str, ...]


def route_case_queue(
    evaluation: EvidenceEvaluation,
    *,
    calibrated_confidence: float | None = None,
    confidence_available: bool = False,
    confidence_note: str | None = None,
) -> TriageRoutingResult:
    """Enforce queue gating and confidence rules regardless of upstream hints.

    - Missing follow-up C or coverage below 70% always forces ``needs_clearer_imagery``
      and disables ranking priority.
    - An empty initial mask (``flagged == 0``) on usable imagery stays in ``open_review``
      without ranking and is never auto-dismissed.
    - Uncalibrated scores never surface as ``calibrated_confidence``.
    """
    reasons = list(evaluation.hold_reasons)

    if evaluation.queue_state == "needs_clearer_imagery":
        priority_allowed = False
    elif evaluation.queue_state == "open_review":
        priority_allowed = False
        if not reasons:
            reasons.append("Empty initial A/B change mask retained in open_review")
    else:
        priority_allowed = True

    if confidence_available and calibrated_confidence is not None:
        resolved_conf: float | None = calibrated_confidence
        resolved_available = True
        resolved_note = confidence_note
    else:
        resolved_conf = None
        resolved_available = False
        resolved_note = confidence_note or DEFAULT_UNAVAILABLE_REASON

    return TriageRoutingResult(
        queue_state=evaluation.queue_state,
        imagery_state=evaluation.imagery_state,
        priority_allowed=priority_allowed,
        calibrated_confidence=resolved_conf,
        confidence_available=resolved_available,
        confidence_note=resolved_note,
        reasons=tuple(reasons),
    )
