"""100-point investigation priority scoring with missing-input normalization."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ml.change_map_contract import DEFAULT_UNAVAILABLE_REASON

from .models import PriorityBreakdownItem

MAX_CHANGE_STRENGTH = 30.0
MAX_PERSISTENCE = 30.0
MAX_VISIBLE_AREA = 20.0
MAX_REPEAT_DATES = 10.0
MAX_PROTECTED_AREA = 10.0


@dataclass(frozen=True)
class PriorityResult:
    """Computed priority score, raw/max denominator, and missing-input flags."""

    raw_points: float | None
    available_max_points: float
    normalized_score: float | None
    normalized_max: float
    missing_inputs: tuple[str, ...]
    breakdown: tuple[PriorityBreakdownItem, ...]
    confidence_available: bool
    confidence_note: str | None


def _score_factor(
    *,
    factor: str,
    max_points: float,
    value: float | None,
    missing_key: str,
    missing_inputs: list[str],
    detail: str,
    missing_detail: str,
) -> tuple[PriorityBreakdownItem, float, float]:
    if value is None:
        missing_inputs.append(missing_key)
        return (
            PriorityBreakdownItem(
                factor=factor,
                awarded=None,
                max_points=max_points,
                available=False,
                detail=missing_detail,
            ),
            0.0,
            0.0,
        )
    clamped = round(max(0.0, min(max_points, value)), 2)
    return (
        PriorityBreakdownItem(
            factor=factor,
            awarded=clamped,
            max_points=max_points,
            available=True,
            detail=detail,
        ),
        clamped,
        max_points,
    )


def _validate_scoring_inputs(
    *,
    change_strength: float | None,
    persistence: float | None,
    visible_pixels: int | None,
    distinct_alert_dates: int | None,
) -> None:
    for label, value in (("change_strength", change_strength), ("persistence", persistence)):
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
    if visible_pixels is not None and visible_pixels < 0:
        raise ValueError("visible_pixels cannot be negative")
    if distinct_alert_dates is not None and distinct_alert_dates < 0:
        raise ValueError("distinct_alert_dates cannot be negative")


def compute_priority(
    *,
    queue_state: str,
    change_strength: float | None,
    persistence: float | None,
    visible_pixels: int | None,
    distinct_alert_dates: int | None,
    protected_area_overlap: bool | None,
    confidence_available: bool = False,
    confidence_note: str | None = None,
) -> PriorityResult:
    """Compute the 100-point priority score (30/30/20/10/10) with missing-input normalization.

    Unknown context inputs are excluded from the available denominator and normalized
    to a 100-point scale (e.g., 71/90 -> 78.9/100) while flagging every missing input.
    Cases outside the ``ranked`` queue remain unranked (``normalized_score=None``).
    """
    _validate_scoring_inputs(
        change_strength=change_strength,
        persistence=persistence,
        visible_pixels=visible_pixels,
        distinct_alert_dates=distinct_alert_dates,
    )

    missing_inputs: list[str] = []
    breakdown: list[PriorityBreakdownItem] = []
    raw_total = 0.0
    available_max = 0.0

    factors = [
        (
            "change_strength",
            MAX_CHANGE_STRENGTH,
            (change_strength * MAX_CHANGE_STRENGTH) if change_strength is not None else None,
            "change_strength",
            f"Normalized change strength ({change_strength:.2f})" if change_strength is not None else "",
            "Change score unavailable",
        ),
        (
            "persistence",
            MAX_PERSISTENCE,
            (persistence * MAX_PERSISTENCE) if persistence is not None else None,
            "persistence",
            f"Follow-up persistence ({persistence:.1%})" if persistence is not None else "",
            "Follow-up persistence unavailable",
        ),
        (
            "visible_area",
            MAX_VISIBLE_AREA,
            (min(1.0, visible_pixels / 500.0) * MAX_VISIBLE_AREA)
            if visible_pixels is not None
            else None,
            "visible_area",
            f"{visible_pixels} visible flagged pixels" if visible_pixels is not None else "",
            "Visible pixel count unavailable",
        ),
        (
            "repeat_alert_dates",
            MAX_REPEAT_DATES,
            (min(1.0, distinct_alert_dates / 3.0) * MAX_REPEAT_DATES)
            if distinct_alert_dates is not None
            else None,
            "repeat_alert_dates",
            f"{distinct_alert_dates} distinct report date(s)"
            if distinct_alert_dates is not None
            else "",
            "Distinct report date count unavailable",
        ),
        (
            "protected_area",
            MAX_PROTECTED_AREA,
            (MAX_PROTECTED_AREA if protected_area_overlap else 0.0)
            if protected_area_overlap is not None
            else None,
            "protected_area",
            "Inside protected area" if protected_area_overlap else "Outside protected area",
            "Protected-area overlap status unknown",
        ),
    ]

    for factor, max_pts, pts, missing_key, detail, missing_detail in factors:
        item, gained, avail = _score_factor(
            factor=factor,
            max_points=max_pts,
            value=pts,
            missing_key=missing_key,
            missing_inputs=missing_inputs,
            detail=detail,
            missing_detail=missing_detail,
        )
        breakdown.append(item)
        raw_total += gained
        available_max += avail

    if queue_state != "ranked" or available_max <= 0:
        resolved_note = confidence_note or DEFAULT_UNAVAILABLE_REASON
        return PriorityResult(
            raw_points=None,
            available_max_points=round(available_max, 1),
            normalized_score=None,
            normalized_max=100.0,
            missing_inputs=tuple(missing_inputs),
            breakdown=tuple(breakdown),
            confidence_available=False,
            confidence_note=resolved_note,
        )

    resolved_note = confidence_note if confidence_available else (confidence_note or DEFAULT_UNAVAILABLE_REASON)
    raw_rounded = round(min(available_max, max(0.0, raw_total)), 1)
    normalized = round(min(100.0, max(0.0, (raw_total / available_max) * 100.0)), 1)
    return PriorityResult(
        raw_points=raw_rounded,
        available_max_points=round(available_max, 1),
        normalized_score=normalized,
        normalized_max=100.0,
        missing_inputs=tuple(missing_inputs),
        breakdown=tuple(breakdown),
        confidence_available=confidence_available,
        confidence_note=resolved_note,
    )
