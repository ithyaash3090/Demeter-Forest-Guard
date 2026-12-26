"""End-to-end five-case ingestion, scoring, decision, and export pipeline."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .clustering import AlertPoint, group_alerts_dbscan
from .db import get_case_detail, list_cases, record_decision, upsert_case
from .evidence import evaluate_raw_counts
from .exports import build_case_export, render_case_handover_html
from .models import (
    CaseDetailResponse,
    CaseExportResponse,
    DecisionCreateRequest,
    ImageryMetrics,
    QueueState,
)
from .scoring import compute_priority
from .triage import route_case_queue
from .validation import validate_frame_sequence_and_grid

FIVE_CASE_EXPECTED_QUEUES: dict[str, QueueState] = {
    "BR051": "ranked",
    "BR012": "ranked",
    "para_hotspot_xingu": "needs_clearer_imagery",
    "BR021": "ranked",
    "tumucumaque_pa": "open_review",
}

SITES_INDEX_PATH = Path(__file__).resolve().parents[1] / "frontend" / "src" / "sites.json"


@dataclass(frozen=True)
class FiveCaseStatus:
    """Readiness summary for a single priority demo case."""

    case_id: str
    expected_queue: QueueState
    actual_queue: QueueState
    queue_matches: bool
    frame_count: int
    alert_count: int
    distinct_alert_dates: int
    priority_score: float | None
    confidence_available: bool
    export_ready: bool


def ingest_case_payload(conn: sqlite3.Connection, payload: dict) -> CaseDetailResponse:
    """Validate, cluster alerts, evaluate evidence, score, and persist a case."""
    frames = payload.get("frames", [])
    validate_frame_sequence_and_grid(frames)

    metrics = payload["metrics"]
    has_followup = not frames or any(frame.get("role") == "C" for frame in frames)
    evaluation = evaluate_raw_counts(
        flagged=metrics.get("flagged"),
        visible=metrics.get("visible"),
        persistent=metrics.get("persistent"),
        coverage_ab=metrics.get("coverage_ab"),
        coverage_followup=metrics.get("coverage_followup"),
        persistence=metrics.get("persistence"),
        has_followup=has_followup,
    )
    routing = route_case_queue(
        evaluation,
        calibrated_confidence=payload.get("calibrated_confidence"),
        confidence_available=bool(
            payload.get("confidence_available", payload.get("calibrated_confidence") is not None)
        ),
        confidence_note=payload.get("confidence_note"),
    )

    raw_alerts = payload.get("alerts")
    clustered_alerts = raw_alerts
    if raw_alerts and all(
        a.get("latitude") is not None and a.get("longitude") is not None for a in raw_alerts
    ):
        points = [
            AlertPoint(
                source_alert_id=str(a["source_alert_id"]),
                source=str(a["source"]),
                alert_date=str(a["alert_date"]),
                latitude=float(a["latitude"]),
                longitude=float(a["longitude"]),
                changed_pixels=a.get("changed_pixels"),
                ndvi_drop=a.get("ndvi_drop"),
                site_id=payload.get("site_id"),
            )
            for a in raw_alerts
        ]
        clusters = group_alerts_dbscan(points)
        if len(clusters) == 1:
            clustered_alerts = [
                {
                    "source_alert_id": item.source_alert_id,
                    "source": item.source,
                    "alert_date": item.alert_date,
                    "latitude": item.latitude,
                    "longitude": item.longitude,
                    "changed_pixels": item.changed_pixels,
                    "ndvi_drop": item.ndvi_drop,
                }
                for item in clusters[0].alerts
            ]

    enriched = {
        **payload,
        "alerts": clustered_alerts,
        "queue_state": routing.queue_state,
        "calibrated_confidence": routing.calibrated_confidence,
        "confidence_available": routing.confidence_available,
        "confidence_note": routing.confidence_note,
    }
    upsert_case(conn, enriched)
    detail = get_case_detail(conn, str(payload["case_id"]))
    if detail is None:
        raise RuntimeError(f"Failed to reload ingested case '{payload['case_id']}'")
    return detail


def ingest_packaged_imagery_bundle(
    conn: sqlite3.Connection,
    bundle_dir: Path | str,
    *,
    source_id: str | None = None,
    alert_date: str | None = None,
    title: str | None = None,
    model_score: float | None = None,
    calibrated_confidence: float | None = None,
    protected_area: str | None = None,
    nearby_fire_count: int = 0,
) -> CaseDetailResponse:
    """Ingest a packaged imagery directory (containing case.json) into SQLite."""
    manifest_path = Path(bundle_dir) / "case.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing imagery manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    case_id = str(manifest["case_id"])
    resolved_alert_date = alert_date or manifest.get("alert_date")
    if not resolved_alert_date:
        raise ValueError(f"Case '{case_id}' requires an alert_date distinct from acquisition dates")

    resolved_source_id = source_id or manifest.get("source_id") or f"BUNDLE-{case_id}-01"
    metrics = manifest["metrics"]
    if "state" not in metrics:
        raise ValueError(f"Case '{case_id}' manifest metrics missing 'state'")

    payload = {
        "case_id": case_id,
        "site_id": case_id,
        "title": title or f"{case_id} · Packaged Sentinel-2 triage case",
        "source": manifest.get("source", "Sentinel-2 L2A"),
        "source_id": resolved_source_id,
        "version": int(manifest.get("version", 1)),
        "alert_date": resolved_alert_date,
        "latitude": manifest.get("latitude"),
        "longitude": manifest.get("longitude"),
        "hectares": manifest.get("hectares"),
        "model_score": model_score,
        "calibrated_confidence": calibrated_confidence,
        "confidence_available": calibrated_confidence is not None,
        "protected_area": protected_area,
        "nearby_fire_count": nearby_fire_count,
        "overlays": manifest.get("overlays", {}),
        "metrics": metrics,
        "frames": manifest.get("frames", []),
    }
    return ingest_case_payload(conn, payload)


def evaluate_five_case_readiness(conn: sqlite3.Connection) -> list[FiveCaseStatus]:
    """Check that all five demo cases exist, match expected queues, and export cleanly."""
    statuses: list[FiveCaseStatus] = []
    for case_id, expected_queue in FIVE_CASE_EXPECTED_QUEUES.items():
        detail = get_case_detail(conn, case_id)
        if detail is None:
            statuses.append(
                FiveCaseStatus(
                    case_id=case_id,
                    expected_queue=expected_queue,
                    actual_queue="needs_clearer_imagery",
                    queue_matches=False,
                    frame_count=0,
                    alert_count=0,
                    distinct_alert_dates=0,
                    priority_score=None,
                    confidence_available=False,
                    export_ready=False,
                )
            )
            continue

        export_obj = build_case_export(detail)
        html_doc = render_case_handover_html(export_obj)
        export_ok = (
            export_obj.case.case_id == case_id
            and bool(export_obj.disclaimer.strip())
            and f"Case {case_id}" in html_doc
        )
        statuses.append(
            FiveCaseStatus(
                case_id=case_id,
                expected_queue=expected_queue,
                actual_queue=detail.queue_state,
                queue_matches=(detail.queue_state == expected_queue),
                frame_count=len(detail.frames),
                alert_count=detail.alert_count,
                distinct_alert_dates=detail.distinct_alert_dates,
                priority_score=detail.priority_score,
                confidence_available=detail.confidence_available,
                export_ready=export_ok,
            )
        )
    return statuses


def run_five_case_smoke_roundtrip(
    conn: sqlite3.Connection,
    *,
    reviewer: str = "Verification Officer",
) -> dict[str, CaseExportResponse]:
    """Exercise detail, scoring, decision persistence, and export across all 5 cases."""
    exports: dict[str, CaseExportResponse] = {}
    listing = list_cases(conn)
    listed_ids = {
        c.case_id
        for c in (*listing.ranked, *listing.needs_clearer_imagery, *listing.open_review)
    }
    missing = [cid for cid in FIVE_CASE_EXPECTED_QUEUES if cid not in listed_ids]
    if missing:
        raise RuntimeError(f"Missing seeded priority demo cases: {missing}")

    action_plan = {
        "BR051": ("monitor", "Seasonal field clearing vs. intact forest edge verified"),
        "BR012": ("escalate", "Persistent boundary clearing confirmed for field inspection"),
        "para_hotspot_xingu": ("request_imagery", "Follow-up tile obscured by clouds (<70% visible)"),
        "BR021": ("dismiss", "Change outside the grove"),
        "tumucumaque_pa": ("monitor", "No initial A/B mask change; retain open baseline record"),
    }

    for case_id, (action, reason) in action_plan.items():
        saved = record_decision(
            conn,
            case_id,
            DecisionCreateRequest(
                action=action,
                reviewer=reviewer,
                reason=reason,
                notes="Phase 4 five-case integration check",
            ),
        )
        if saved is None:
            raise RuntimeError(f"Could not save decision for {case_id}")
        detail = get_case_detail(conn, case_id)
        if detail is None:
            raise RuntimeError(f"Could not reload {case_id}")
        exports[case_id] = build_case_export(detail)

    return exports


def preview_priority_from_case(case: CaseDetailResponse) -> float | None:
    """Recompute priority score directly from CaseDetailResponse to verify consistency."""
    m: ImageryMetrics = case.metrics
    protected_overlap = (
        bool(case.protected_area.strip()) if case.protected_area is not None else None
    )
    strength = (
        case.model_score
        if case.model_score is not None
        else (min(1.0, max(0.25, m.flagged / 500.0)) if m.flagged else None)
    )
    res = compute_priority(
        queue_state=case.queue_state,
        change_strength=strength,
        persistence=m.persistence,
        visible_pixels=m.visible,
        distinct_alert_dates=case.distinct_alert_dates,
        protected_area_overlap=protected_overlap,
        confidence_available=case.confidence_available,
    )
    return res.normalized_score
