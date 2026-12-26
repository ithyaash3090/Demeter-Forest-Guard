"""Temporal coverage (A∩B, A∩C), persistence, and <70% hold gate calculations."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageChops

from .models import ImageryState, QueueState

COVERAGE_THRESHOLD = 0.70


@dataclass(frozen=True)
class EvidenceEvaluation:
    """Verified raw pixel counts, ratios, imagery state, and queue routing."""

    coverage_ab: float | None
    coverage_followup: float | None
    persistence: float | None
    flagged: int | None
    visible: int | None
    persistent: int | None
    imagery_state: ImageryState
    queue_state: QueueState
    hold_reasons: tuple[str, ...]
    raw_counts_verified: bool


def evaluate_raw_counts(
    *,
    total_pixels: int | None = None,
    usable_ab_pixels: int | None = None,
    flagged: int | None = None,
    visible: int | None = None,
    persistent: int | None = None,
    coverage_ab: float | None = None,
    coverage_followup: float | None = None,
    persistence: float | None = None,
    has_followup: bool = True,
    coverage_threshold: float = COVERAGE_THRESHOLD,
) -> EvidenceEvaluation:
    """Evaluate A∩B coverage, A∩C follow-up coverage, persistence, and <70% queue gating."""
    raw_verified = False

    if total_pixels is not None and usable_ab_pixels is not None:
        if total_pixels <= 0 or usable_ab_pixels < 0 or usable_ab_pixels > total_pixels:
            raise ValueError("Invalid A∩B pixel counts")
        coverage_ab = usable_ab_pixels / total_pixels
        raw_verified = True

    if flagged is not None and flagged < 0:
        raise ValueError("flagged pixels cannot be negative")
    if visible is not None and (visible < 0 or (flagged is not None and visible > flagged)):
        raise ValueError("visible pixels must satisfy 0 <= visible <= flagged")
    if persistent is not None and (persistent < 0 or (visible is not None and persistent > visible)):
        raise ValueError("persistent pixels must satisfy 0 <= persistent <= visible")

    if not has_followup:
        visible = None
        persistent = None
        coverage_followup = None
        persistence = None
    else:
        if flagged is not None and flagged > 0 and visible is not None:
            coverage_followup = visible / flagged
            raw_verified = True
        if visible is not None and visible > 0 and persistent is not None:
            persistence = persistent / visible
            raw_verified = True

    hold_reasons: list[str] = []
    if coverage_ab is None:
        hold_reasons.append("Unknown A∩B usable tile coverage")
    elif coverage_ab < coverage_threshold:
        hold_reasons.append(
            f"A∩B usable coverage ({coverage_ab:.1%}) is below {coverage_threshold:.0%}"
        )

    if flagged is None:
        hold_reasons.append("Initial A/B change pixel count is unavailable")
    elif flagged == 0 and not hold_reasons:
        return EvidenceEvaluation(
            coverage_ab=coverage_ab,
            coverage_followup=None,
            persistence=None,
            flagged=0,
            visible=visible,
            persistent=None,
            imagery_state="open_review",
            queue_state="open_review",
            hold_reasons=(),
            raw_counts_verified=raw_verified,
        )

    if not has_followup:
        hold_reasons.append("Missing follow-up observation C")
    elif flagged is not None and flagged > 0:
        if coverage_followup is None:
            hold_reasons.append("Unknown follow-up coverage over initially flagged pixels")
        elif coverage_followup < coverage_threshold:
            hold_reasons.append(
                f"Follow-up coverage on flagged pixels ({coverage_followup:.1%}) is below {coverage_threshold:.0%}"
            )

    if hold_reasons:
        return EvidenceEvaluation(
            coverage_ab=coverage_ab,
            coverage_followup=coverage_followup,
            persistence=persistence,
            flagged=flagged,
            visible=visible,
            persistent=persistent,
            imagery_state="needs_clearer_imagery",
            queue_state="needs_clearer_imagery",
            hold_reasons=tuple(hold_reasons),
            raw_counts_verified=raw_verified,
        )

    return EvidenceEvaluation(
        coverage_ab=coverage_ab,
        coverage_followup=coverage_followup,
        persistence=persistence,
        flagged=flagged,
        visible=visible,
        persistent=persistent,
        imagery_state="eligible",
        queue_state="ranked",
        hold_reasons=(),
        raw_counts_verified=raw_verified,
    )


def evaluate_mask_images(
    valid_a: Image.Image | None,
    valid_b: Image.Image | None,
    valid_c: Image.Image | None,
    changed_ab: Image.Image | None,
    changed_ac: Image.Image | None,
    coverage_threshold: float = COVERAGE_THRESHOLD,
) -> EvidenceEvaluation:
    """Compute raw counts directly from aligned mode-'1' masks and evaluate queue gating."""
    masks = [m for m in (valid_a, valid_b, valid_c, changed_ab, changed_ac) if m is not None]
    if not masks:
        return evaluate_raw_counts(has_followup=False, coverage_threshold=coverage_threshold)
    if any(m.mode != "1" or m.size != masks[0].size for m in masks):
        raise ValueError("All masks must be mode-'1' binary images with identical dimensions")

    if valid_a is None or valid_b is None:
        return evaluate_raw_counts(has_followup=valid_c is not None, coverage_threshold=coverage_threshold)

    usable_ab = ImageChops.logical_and(valid_a, valid_b)
    total_pixels = usable_ab.width * usable_ab.height
    usable_ab_pixels = usable_ab.histogram()[255]

    if changed_ab is None:
        return evaluate_raw_counts(
            total_pixels=total_pixels,
            usable_ab_pixels=usable_ab_pixels,
            has_followup=valid_c is not None,
            coverage_threshold=coverage_threshold,
        )

    initial = ImageChops.logical_and(usable_ab, changed_ab)
    flagged = initial.histogram()[255]
    if valid_c is None:
        return evaluate_raw_counts(
            total_pixels=total_pixels,
            usable_ab_pixels=usable_ab_pixels,
            flagged=flagged,
            has_followup=False,
            coverage_threshold=coverage_threshold,
        )

    visible_mask = ImageChops.logical_and(initial, valid_c)
    visible = visible_mask.histogram()[255]
    persistent = (
        ImageChops.logical_and(visible_mask, changed_ac).histogram()[255]
        if changed_ac is not None
        else None
    )

    return evaluate_raw_counts(
        total_pixels=total_pixels,
        usable_ab_pixels=usable_ab_pixels,
        flagged=flagged,
        visible=visible,
        persistent=persistent,
        has_followup=True,
        coverage_threshold=coverage_threshold,
    )
