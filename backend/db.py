"""SQLite initialization, seed loading, and case query helpers for Demeter."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from imagery.demo import build as build_demo_case
from ml.change_map_contract import DEFAULT_UNAVAILABLE_REASON

from .clustering import AlertPoint, group_alerts_dbscan
from .evidence import COVERAGE_THRESHOLD, evaluate_raw_counts
from .models import (
    CaseDetailResponse,
    CasePredictionCreateRequest,
    CasePredictionRecord,
    CasesListResponse,
    CaseSummary,
    CoverageBreakdown,
    DateTimelineSummary,
    DecisionAuditHistoryResponse,
    DecisionCreateRequest,
    DecisionRecord,
    EvidenceSnapshotRecord,
    FrameRecord,
    GridSpec,
    ImageryMetrics,
    OverlaySet,
    PriorityBreakdownItem,
    QueueState,
    ReviewerFeedbackRecord,
    ReviewerFeedbackRequest,
    SourceAlertRecord,
)
from .receipts import issue_decision_receipt
from .scoring import compute_priority
from .triage import route_case_queue
from .validation import validate_frame_sequence_and_grid

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
SITES_JSON_PATH = Path(__file__).resolve().parents[1] / "frontend" / "src" / "sites.json"


class DecisionConflictError(ValueError):
    """Raised when a decision submission conflicts with the current case state."""


def _record_evidence_snapshot(conn: sqlite3.Connection, case_id: str, captured_at: str) -> None:
    """Capture an immutable evidence snapshot for (case_id, evidence_version) if absent."""
    conn.execute(
        """
        INSERT OR IGNORE INTO evidence_snapshots (
            case_id, evidence_version, source, source_id, alert_date, queue_state,
            priority_score, coverage_ab, coverage_followup, persistence,
            flagged_pixels, visible_pixels, persistent_pixels, captured_at
        )
        SELECT
            case_id, evidence_version, source, source_id, alert_date, queue_state,
            priority_score, coverage_ab, coverage_followup, persistence,
            flagged_pixels, visible_pixels, persistent_pixels, ?
        FROM cases
        WHERE case_id = ?
        """,
        (captured_at, case_id),
    )


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str) -> Path:
    """Initialize the SQLite database schema at db_path."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(target) as conn:
        conn.executescript(schema_sql)
    return target


def derive_queue_state(metrics: dict, has_followup: bool = True) -> QueueState:
    """Determine queue placement directly from raw counts and coverage ratios."""
    evaluation = evaluate_raw_counts(
        flagged=metrics.get("flagged"),
        visible=metrics.get("visible"),
        persistent=metrics.get("persistent"),
        coverage_ab=metrics.get("coverage_ab"),
        coverage_followup=metrics.get("coverage_followup"),
        persistence=metrics.get("persistence"),
        has_followup=has_followup,
        coverage_threshold=COVERAGE_THRESHOLD,
    )
    return evaluation.queue_state


def upsert_case(conn: sqlite3.Connection, payload: dict) -> None:
    """Insert or update a case, its frames, and its source alerts without dropping decisions."""
    now = utc_now_iso()
    metrics = payload["metrics"]
    frames = payload.get("frames", [])
    validate_frame_sequence_and_grid(frames)
    has_followup = not frames or any(f.get("role") == "C" for f in frames)
    evaluation = evaluate_raw_counts(
        flagged=metrics.get("flagged"),
        visible=metrics.get("visible"),
        persistent=metrics.get("persistent"),
        coverage_ab=metrics.get("coverage_ab"),
        coverage_followup=metrics.get("coverage_followup"),
        persistence=metrics.get("persistence"),
        has_followup=has_followup,
        coverage_threshold=COVERAGE_THRESHOLD,
    )
    routing = route_case_queue(
        evaluation,
        calibrated_confidence=payload.get("calibrated_confidence"),
        confidence_available=bool(
            payload.get("confidence_available", payload.get("calibrated_confidence") is not None)
        ),
        confidence_note=payload.get("confidence_note"),
    )
    queue_state = routing.queue_state
    imagery_state = routing.imagery_state if evaluation.raw_counts_verified else metrics["state"]
    alerts = payload.get("alerts") or [
        {
            "source_alert_id": payload["source_id"],
            "source": payload["source"],
            "alert_date": payload["alert_date"],
            "latitude": payload.get("latitude"),
            "longitude": payload.get("longitude"),
            "changed_pixels": metrics.get("flagged"),
            "ndvi_drop": None,
        }
    ]
    distinct_dates = len({str(a["alert_date"]) for a in alerts})
    protected_area_val = payload.get("protected_area")
    protected_overlap = payload.get("protected_area_overlap")
    if protected_overlap is None and protected_area_val is not None:
        protected_overlap = bool(str(protected_area_val).strip())

    change_strength = payload.get("change_strength")
    if change_strength is None and payload.get("model_score") is not None:
        change_strength = float(payload["model_score"])
    if change_strength is None and evaluation.flagged:
        change_strength = min(1.0, max(0.25, evaluation.flagged / 500.0))

    priority_res = compute_priority(
        queue_state=queue_state,
        change_strength=change_strength,
        persistence=evaluation.persistence,
        visible_pixels=evaluation.visible,
        distinct_alert_dates=distinct_dates,
        protected_area_overlap=protected_overlap,
        confidence_available=routing.confidence_available,
        confidence_note=routing.confidence_note,
    )
    resolved_priority = (
        payload.get("priority_score")
        if payload.get("priority_score") is not None and routing.priority_allowed
        else priority_res.normalized_score
    )
    merged_missing = list(
        dict.fromkeys([*payload.get("missing_inputs", []), *priority_res.missing_inputs])
    )
    breakdown_dicts = payload.get("priority_breakdown") or [
        item.model_dump() for item in priority_res.breakdown
    ]

    conn.execute(
        """
        INSERT INTO cases (
            case_id, site_id, title, source, source_id, evidence_version, alert_date,
            latitude, longitude, queue_state, imagery_state, priority_score, priority_max,
            hectares, coverage_ab, coverage_followup, persistence,
            flagged_pixels, visible_pixels, persistent_pixels,
            model_score, calibrated_confidence, protected_area, nearby_fire_count,
            overlays_json, missing_inputs_json, priority_breakdown_json,
            created_at, updated_at
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?
        )
        ON CONFLICT(case_id) DO UPDATE SET
            site_id = excluded.site_id,
            title = excluded.title,
            source = excluded.source,
            source_id = excluded.source_id,
            evidence_version = excluded.evidence_version,
            alert_date = excluded.alert_date,
            latitude = excluded.latitude,
            longitude = excluded.longitude,
            queue_state = excluded.queue_state,
            imagery_state = excluded.imagery_state,
            priority_score = excluded.priority_score,
            priority_max = excluded.priority_max,
            hectares = excluded.hectares,
            coverage_ab = excluded.coverage_ab,
            coverage_followup = excluded.coverage_followup,
            persistence = excluded.persistence,
            flagged_pixels = excluded.flagged_pixels,
            visible_pixels = excluded.visible_pixels,
            persistent_pixels = excluded.persistent_pixels,
            model_score = excluded.model_score,
            calibrated_confidence = excluded.calibrated_confidence,
            protected_area = excluded.protected_area,
            nearby_fire_count = excluded.nearby_fire_count,
            overlays_json = excluded.overlays_json,
            missing_inputs_json = excluded.missing_inputs_json,
            priority_breakdown_json = excluded.priority_breakdown_json,
            updated_at = excluded.updated_at
        """,
        (
            payload["case_id"],
            payload.get("site_id"),
            payload["title"],
            payload["source"],
            payload["source_id"],
            payload.get("version", 1),
            payload["alert_date"],
            payload.get("latitude"),
            payload.get("longitude"),
            queue_state,
            imagery_state,
            resolved_priority if routing.priority_allowed else None,
            payload.get("priority_max", 100.0),
            payload.get("hectares"),
            metrics.get("coverage_ab"),
            evaluation.coverage_followup,
            evaluation.persistence,
            evaluation.flagged,
            evaluation.visible,
            evaluation.persistent,
            payload.get("model_score"),
            routing.calibrated_confidence,
            protected_area_val,
            payload.get("nearby_fire_count", 0),
            json.dumps(payload.get("overlays", {})),
            json.dumps(merged_missing),
            json.dumps(breakdown_dicts),
            now,
            now,
        ),
    )

    conn.execute("DELETE FROM case_frames WHERE case_id = ?", (payload["case_id"],))
    _record_evidence_snapshot(conn, payload["case_id"], now)
    for frame in payload.get("frames", []):
        grid = frame["grid"]
        conn.execute(
            """
            INSERT INTO case_frames (
                case_id, role, acquired, stac_id, crs, size_json, transform_json,
                pixel_size_m, image_path, valid_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["case_id"],
                frame["role"],
                frame["acquired"],
                frame.get("stac_id"),
                grid["crs"],
                json.dumps(grid["size"]),
                json.dumps(grid["transform"]),
                grid.get("pixel_size_m"),
                frame["image"],
                frame["valid"],
            ),
        )

    for alert in alerts:
        conn.execute(
            """
            INSERT INTO case_alerts (
                case_id, source_alert_id, source, alert_date,
                latitude, longitude, changed_pixels, ndvi_drop
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(case_id, source_alert_id) DO UPDATE SET
                source = excluded.source,
                alert_date = excluded.alert_date,
                latitude = excluded.latitude,
                longitude = excluded.longitude,
                changed_pixels = excluded.changed_pixels,
                ndvi_drop = excluded.ndvi_drop
            """,
            (
                payload["case_id"],
                alert["source_alert_id"],
                alert["source"],
                alert["alert_date"],
                alert.get("latitude"),
                alert.get("longitude"),
                alert.get("changed_pixels"),
                alert.get("ndvi_drop"),
            ),
        )


def _site_frames_from_index(site_meta: dict) -> list[dict]:
    """Build placeholder frame metadata aligned with frontend/src/sites.json."""
    grid = {
        "crs": "EPSG:4326",
        "size": [512, 512],
        "transform": [10.0, 0.0, 0.0, 0.0, -10.0, 5120.0],
        "pixel_size_m": 10.0,
    }
    return [
        {
            "role": frame["role"],
            "acquired": frame["acquired"],
            "stac_id": frame.get("stac_id"),
            "grid": grid,
            "image": f"{frame['role']}.png",
            "valid": f"{frame['role']}-valid.png",
        }
        for frame in site_meta["frames"]
    ]


def seed_default_cases(conn: sqlite3.Connection, imagery_dir: Path | None = None) -> None:
    """Seed simulated imagery fixtures and Phase 1 demo site stubs if the DB is empty."""
    existing = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    if existing > 0:
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        build_root = imagery_dir if imagery_dir is not None else Path(tmpdir)
        for cloudy in (False, True):
            manifest = build_demo_case(build_root, cloudy=cloudy)
            cid = manifest["case_id"]
            is_clear = not cloudy
            manifest_payload = {
                **manifest,
                "site_id": cid,
                "title": (
                    "Simulated clear persistent change (90% coverage, 90% persistence)"
                    if is_clear
                    else "Simulated cloudy follow-up (60% coverage — held)"
                ),
                "source_id": f"{cid}-ALERT-01",
                "priority_score": 76.0 if is_clear else None,
                "priority_max": 90.0 if is_clear else 100.0,
                "missing_inputs": ["protected_area"] if is_clear else ["clear_followup_imagery"],
            }
            upsert_case(conn, manifest_payload)

    sites_index: dict = {}
    if SITES_JSON_PATH.is_file():
        sites_index = json.loads(SITES_JSON_PATH.read_text(encoding="utf-8"))

    stub_configs = {
        "BR051": {
            "title": "BR051 · Vegetation drop vs. intact forest edge (Phase 1 seed)",
            "source_id": "SEED-BR051-01",
            "alert_date": "2024-07-24",
            "priority_score": 84.0,
            "priority_max": 100.0,
            "hectares": None,
            "nearby_fire_count": 1,
            "metrics": {
                "coverage_ab": 0.98,
                "coverage_followup": 0.92,
                "persistence": 0.88,
                "flagged": 420,
                "visible": 386,
                "persistent": 340,
                "state": "eligible",
            },
        },
        "BR012": {
            "title": "BR012 · Forest boundary clearing cluster (Phase 1 seed)",
            "source_id": "SEED-BR012-01",
            "alert_date": "2024-07-25",
            "priority_score": 81.5,
            "priority_max": 100.0,
            "hectares": None,
            "nearby_fire_count": 2,
            "metrics": {
                "coverage_ab": 0.96,
                "coverage_followup": 0.89,
                "persistence": 0.85,
                "flagged": 310,
                "visible": 276,
                "persistent": 235,
                "state": "eligible",
            },
        },
        "BR021": {
            "title": "BR021 / FG-02 · Paired alerts outside grove (Phase 1 seed)",
            "source_id": "SEED-BR021-01",
            "alert_date": "2024-07-22",
            "priority_score": 68.0,
            "priority_max": 100.0,
            "hectares": None,
            "nearby_fire_count": 0,
            "alerts": [
                {
                    "source_alert_id": "SEED-BR021-01",
                    "source": "simulated-seed",
                    "alert_date": "2024-07-22",
                    "latitude": -9.4273945,
                    "longitude": -50.2190203,
                    "changed_pixels": 110,
                    "ndvi_drop": 0.28,
                },
                {
                    "source_alert_id": "SEED-BR021-02",
                    "source": "simulated-seed",
                    "alert_date": "2024-07-28",
                    "latitude": -9.4252360,
                    "longitude": -50.2190203,
                    "changed_pixels": 70,
                    "ndvi_drop": 0.24,
                },
            ],
            "metrics": {
                "coverage_ab": 0.95,
                "coverage_followup": 0.91,
                "persistence": 0.72,
                "flagged": 180,
                "visible": 164,
                "persistent": 118,
                "state": "eligible",
            },
        },
        "para_hotspot_xingu": {
            "title": "Xingu · Cloudy follow-up held for clearer imagery",
            "source_id": "SEED-XINGU-01",
            "alert_date": "2026-09-16",
            "priority_score": None,
            "priority_max": 100.0,
            "hectares": None,
            "nearby_fire_count": 3,
            "missing_inputs": ["clear_followup_imagery"],
            "metrics": {
                "coverage_ab": 0.9999,
                "coverage_followup": 0.0,
                "persistence": None,
                "flagged": 240,
                "visible": 0,
                "persistent": None,
                "state": "needs_clearer_imagery",
            },
        },
        "tumucumaque_pa": {
            "title": "Tumucumaque · Protected area baseline check",
            "source_id": "SEED-TUMUCUMAQUE-01",
            "alert_date": "2026-10-21",
            "priority_score": None,
            "priority_max": 100.0,
            "hectares": None,
            "protected_area": "Parque Nacional Montanhas do Tumucumaque",
            "nearby_fire_count": 0,
            "metrics": {
                "coverage_ab": 0.9879,
                "coverage_followup": None,
                "persistence": None,
                "flagged": 0,
                "visible": None,
                "persistent": None,
                "state": "open_review",
            },
        },
    }

    for site_id, cfg in stub_configs.items():
        if site_id not in sites_index:
            continue
        site_meta = sites_index[site_id]
        raw_alerts = cfg.get("alerts")
        grouped_alerts = raw_alerts
        if raw_alerts:
            clusters = group_alerts_dbscan(
                [
                    AlertPoint(
                        source_alert_id=a["source_alert_id"],
                        source=a["source"],
                        alert_date=a["alert_date"],
                        latitude=a["latitude"],
                        longitude=a["longitude"],
                        changed_pixels=a.get("changed_pixels"),
                        ndvi_drop=a.get("ndvi_drop"),
                        site_id=site_id,
                    )
                    for a in raw_alerts
                ]
            )
            if clusters:
                grouped_alerts = [
                    {
                        "source_alert_id": m.source_alert_id,
                        "source": m.source,
                        "alert_date": m.alert_date,
                        "latitude": m.latitude,
                        "longitude": m.longitude,
                        "changed_pixels": m.changed_pixels,
                        "ndvi_drop": m.ndvi_drop,
                    }
                    for m in clusters[0].alerts
                ]

        upsert_case(
            conn,
            {
                "case_id": site_id,
                "site_id": site_id,
                "title": cfg["title"],
                "source": "simulated-seed",
                "source_id": cfg["source_id"],
                "version": site_meta.get("version", 1),
                "alert_date": cfg["alert_date"],
                "latitude": site_meta["latitude"],
                "longitude": site_meta["longitude"],
                "priority_score": cfg["priority_score"],
                "priority_max": cfg["priority_max"],
                "hectares": cfg["hectares"],
                "protected_area": cfg.get("protected_area"),
                "nearby_fire_count": cfg["nearby_fire_count"],
                "missing_inputs": cfg.get("missing_inputs", []),
                "alerts": grouped_alerts,
                "metrics": cfg["metrics"],
                "frames": _site_frames_from_index(site_meta),
            },
        )


def _row_to_decision(row: sqlite3.Row | None) -> DecisionRecord | None:
    if row is None:
        return None
    return DecisionRecord(
        decision_id=row["decision_id"],
        case_id=row["case_id"],
        action=row["action"],
        reviewer=row["reviewer"],
        reason=row["reason"],
        notes=row["notes"],
        evidence_version=row["evidence_version"],
        created_at=row["created_at"],
    )


def _row_to_summary(conn: sqlite3.Connection, row: sqlite3.Row) -> CaseSummary:
    alert_stats = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT alert_date) FROM case_alerts WHERE case_id = ?",
        (row["case_id"],),
    ).fetchone()
    alert_count = alert_stats[0]
    distinct_alert_dates = alert_stats[1] or (1 if row["alert_date"] else 0)
    latest_row = conn.execute(
        """
        SELECT decision_id, case_id, action, reviewer, reason, notes, evidence_version, created_at
        FROM decisions
        WHERE case_id = ?
        ORDER BY decision_id DESC
        LIMIT 1
        """,
        (row["case_id"],),
    ).fetchone()

    breakdown_raw = json.loads(row["priority_breakdown_json"])
    avail_max = sum(
        float(item["max_points"]) for item in breakdown_raw if item.get("available", False)
    )
    raw_pts = (
        round(
            sum(
                float(item["awarded"])
                for item in breakdown_raw
                if item.get("available", False) and item.get("awarded") is not None
            ),
            1,
        )
        if row["queue_state"] == "ranked" and breakdown_raw
        else None
    )
    conf_available = row["calibrated_confidence"] is not None

    return CaseSummary(
        case_id=row["case_id"],
        site_id=row["site_id"],
        title=row["title"],
        source=row["source"],
        source_id=row["source_id"],
        version=row["evidence_version"],
        alert_date=row["alert_date"],
        latitude=row["latitude"],
        longitude=row["longitude"],
        queue_state=row["queue_state"],
        priority_score=row["priority_score"],
        priority_max=row["priority_max"],
        raw_priority_points=raw_pts,
        available_priority_max=round(avail_max, 1) if breakdown_raw else 100.0,
        hectares=row["hectares"],
        metrics=ImageryMetrics(
            coverage_ab=row["coverage_ab"],
            coverage_followup=row["coverage_followup"],
            persistence=row["persistence"],
            flagged=row["flagged_pixels"],
            visible=row["visible_pixels"],
            persistent=row["persistent_pixels"],
            state=row["imagery_state"],
        ),
        model_score=row["model_score"],
        calibrated_confidence=row["calibrated_confidence"],
        confidence_available=conf_available,
        confidence_note=None if conf_available else DEFAULT_UNAVAILABLE_REASON,
        protected_area=row["protected_area"],
        nearby_fire_count=row["nearby_fire_count"],
        alert_count=alert_count,
        distinct_alert_dates=distinct_alert_dates,
        latest_decision=_row_to_decision(latest_row),
    )


def list_cases(conn: sqlite3.Connection, queue: str | None = None) -> CasesListResponse:
    """Return cases grouped into ranked, needs_clearer_imagery, and open_review queues."""
    valid_queues = {"ranked", "needs_clearer_imagery", "open_review"}
    if queue is not None and queue not in valid_queues:
        raise ValueError(f"Unsupported queue filter: {queue}")

    rows = conn.execute(
        """
        SELECT *
        FROM cases
        ORDER BY
            CASE WHEN queue_state = 'ranked' THEN 0 WHEN queue_state = 'open_review' THEN 1 ELSE 2 END,
            COALESCE(priority_score, -1.0) DESC,
            case_id ASC
        """
    ).fetchall()

    ranked: list[CaseSummary] = []
    held: list[CaseSummary] = []
    open_review: list[CaseSummary] = []

    for row in rows:
        if queue is not None and row["queue_state"] != queue:
            continue
        summary = _row_to_summary(conn, row)
        if summary.queue_state == "ranked":
            ranked.append(summary)
        elif summary.queue_state == "needs_clearer_imagery":
            held.append(summary)
        else:
            open_review.append(summary)

    total = len(ranked) + len(held) + len(open_review)
    return CasesListResponse(
        ranked=ranked,
        needs_clearer_imagery=held,
        open_review=open_review,
        total_cases=total,
    )


def get_case_detail(conn: sqlite3.Connection, case_id: str) -> CaseDetailResponse | None:
    """Return full case metadata, dated frames, grouped alerts, and decisions."""
    row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        return None

    summary = _row_to_summary(conn, row)
    frame_rows = conn.execute(
        """
        SELECT role, acquired, stac_id, crs, size_json, transform_json,
               pixel_size_m, image_path, valid_path
        FROM case_frames
        WHERE case_id = ?
        ORDER BY CASE role WHEN 'A' THEN 0 WHEN 'B' THEN 1 ELSE 2 END
        """,
        (case_id,),
    ).fetchall()

    frames = [
        FrameRecord(
            role=f_row["role"],
            acquired=f_row["acquired"],
            stac_id=f_row["stac_id"],
            grid=GridSpec(
                crs=f_row["crs"],
                size=json.loads(f_row["size_json"]),
                transform=json.loads(f_row["transform_json"]),
                pixel_size_m=f_row["pixel_size_m"],
            ),
            image=f_row["image_path"],
            valid=f_row["valid_path"],
        )
        for f_row in frame_rows
    ]

    alert_rows = conn.execute(
        """
        SELECT source_alert_id, source, alert_date, latitude, longitude, changed_pixels, ndvi_drop
        FROM case_alerts
        WHERE case_id = ?
        ORDER BY alert_date ASC, id ASC
        """,
        (case_id,),
    ).fetchall()
    alerts = [
        SourceAlertRecord(
            source_alert_id=a_row["source_alert_id"],
            source=a_row["source"],
            alert_date=a_row["alert_date"],
            latitude=a_row["latitude"],
            longitude=a_row["longitude"],
            changed_pixels=a_row["changed_pixels"],
            ndvi_drop=a_row["ndvi_drop"],
        )
        for a_row in alert_rows
    ]

    decision_rows = conn.execute(
        """
        SELECT decision_id, case_id, action, reviewer, reason, notes, evidence_version, created_at
        FROM decisions
        WHERE case_id = ?
        ORDER BY decision_id ASC
        """,
        (case_id,),
    ).fetchall()
    decisions = [_row_to_decision(d_row) for d_row in decision_rows if d_row is not None]

    overlays = OverlaySet(**json.loads(row["overlays_json"]))
    missing_inputs = json.loads(row["missing_inputs_json"])
    priority_breakdown = [
        PriorityBreakdownItem(**item) for item in json.loads(row["priority_breakdown_json"])
    ]

    return CaseDetailResponse(
        **summary.model_dump(),
        frames=frames,
        overlays=overlays,
        alerts=alerts,
        decisions=decisions,
        missing_inputs=missing_inputs,
        priority_breakdown=priority_breakdown,
        dates_summary=build_dates_summary(summary, frames, alerts),
        coverage_breakdown=build_coverage_breakdown(summary.metrics, frames),
    )


def build_dates_summary(
    summary: CaseSummary,
    frames: list[FrameRecord],
    alerts: list[SourceAlertRecord],
) -> DateTimelineSummary:
    distinct_alerts = sorted({a.alert_date for a in alerts}) or [summary.alert_date]
    acq_map = {frame.role: frame.acquired for frame in frames}
    first_alert = distinct_alerts[0]
    last_alert = distinct_alerts[-1]
    baseline_days = (first_alert - acq_map["A"]).days if "A" in acq_map else None
    followup_days = (acq_map["C"] - last_alert).days if "C" in acq_map else None

    return DateTimelineSummary(
        alert_dates=distinct_alerts,
        distinct_alert_date_count=len(distinct_alerts),
        first_alert_date=first_alert,
        last_alert_date=last_alert,
        acquisition_dates=acq_map,
        baseline_to_alert_days=baseline_days,
        alert_to_followup_days=followup_days,
    )


def build_coverage_breakdown(
    metrics: ImageryMetrics,
    frames: list[FrameRecord],
) -> CoverageBreakdown:
    has_followup = not frames or any(frame.role == "C" for frame in frames)
    evaluation = evaluate_raw_counts(
        flagged=metrics.flagged,
        visible=metrics.visible,
        persistent=metrics.persistent,
        coverage_ab=metrics.coverage_ab,
        coverage_followup=metrics.coverage_followup,
        persistence=metrics.persistence,
        has_followup=has_followup,
        coverage_threshold=COVERAGE_THRESHOLD,
    )
    cov_ab_pct = round(evaluation.coverage_ab * 100.0, 2) if evaluation.coverage_ab is not None else None
    cov_c_pct = (
        round(evaluation.coverage_followup * 100.0, 2)
        if evaluation.coverage_followup is not None
        else None
    )
    pers_pct = round(evaluation.persistence * 100.0, 2) if evaluation.persistence is not None else None
    passes_ab = evaluation.coverage_ab is not None and evaluation.coverage_ab >= COVERAGE_THRESHOLD
    passes_c = (
        evaluation.queue_state == "open_review"
        or (
            has_followup
            and evaluation.coverage_followup is not None
            and evaluation.coverage_followup >= COVERAGE_THRESHOLD
        )
    )

    if evaluation.queue_state == "open_review":
        explanation = "No initial A/B change flagged on usable imagery; kept open for officer review."
    elif evaluation.hold_reasons:
        explanation = "; ".join(evaluation.hold_reasons) + "."
    elif evaluation.flagged and evaluation.visible is not None and evaluation.persistent is not None:
        explanation = (
            f"{evaluation.visible}/{evaluation.flagged} flagged pixels visible at follow-up "
            f"({cov_c_pct:.1f}%); {evaluation.persistent}/{evaluation.visible} remain changed "
            f"({pers_pct:.1f}% persistence)."
        )
    else:
        explanation = "Coverage meets the 70% review gate."

    return CoverageBreakdown(
        coverage_ab_pct=cov_ab_pct,
        coverage_followup_pct=cov_c_pct,
        persistence_pct=pers_pct,
        threshold_pct=round(COVERAGE_THRESHOLD * 100.0, 1),
        passes_ab_gate=passes_ab,
        passes_followup_gate=passes_c,
        hold_reasons=list(evaluation.hold_reasons),
        explanation=explanation,
    )


def record_decision(
    conn: sqlite3.Connection,
    case_id: str,
    payload: DecisionCreateRequest,
) -> DecisionRecord | None:
    """Append a reviewer decision to SQLite without overwriting earlier history or alerts."""
    reviewer = payload.reviewer.strip()
    reason = payload.reason.strip()
    notes = payload.notes.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not reviewer:
        raise ValueError("Decision reviewer must not be blank.")
    if not reason:
        raise ValueError("Decision reason must not be blank.")
    if payload.expected_version is not None and payload.expected_version < 1:
        raise ValueError("expected_version must be >= 1.")
    if payload.expected_last_decision_id is not None and payload.expected_last_decision_id < 0:
        raise ValueError("expected_last_decision_id must be >= 0.")

    row = conn.execute(
        "SELECT evidence_version FROM cases WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    if row is None:
        return None

    evidence_version = int(row["evidence_version"])
    if payload.expected_version is not None and payload.expected_version != evidence_version:
        raise DecisionConflictError(
            f"Evidence version conflict for '{case_id}': expected v{payload.expected_version}, "
            f"current is v{evidence_version}."
        )

    if payload.expected_last_decision_id is not None:
        latest_row = conn.execute(
            "SELECT COALESCE(MAX(decision_id), 0) FROM decisions WHERE case_id = ?",
            (case_id,),
        ).fetchone()
        latest_id = int(latest_row[0]) if latest_row is not None else 0
        if payload.expected_last_decision_id != latest_id:
            raise DecisionConflictError(
                f"Decision history conflict for '{case_id}': expected latest decision_id="
                f"{payload.expected_last_decision_id}, current is {latest_id}."
            )

    created_at = utc_now_iso()
    _record_evidence_snapshot(conn, case_id, created_at)
    cursor = conn.execute(
        """
        INSERT INTO decisions (
            case_id, action, reviewer, reason, notes, evidence_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            case_id,
            payload.action,
            reviewer,
            reason,
            notes,
            evidence_version,
            created_at,
        ),
    )
    conn.execute(
        "UPDATE cases SET updated_at = ? WHERE case_id = ?",
        (created_at, case_id),
    )
    record = DecisionRecord(
        decision_id=int(cursor.lastrowid),
        case_id=case_id,
        action=payload.action,
        reviewer=reviewer,
        reason=reason,
        notes=notes,
        evidence_version=evidence_version,
        created_at=created_at,
    )
    issue_decision_receipt(conn, record)
    return record


def get_decision_audit_history(
    conn: sqlite3.Connection,
    case_id: str,
) -> DecisionAuditHistoryResponse | None:
    """Return all append-only decisions and captured evidence revisions for a case."""
    case_row = conn.execute(
        "SELECT evidence_version FROM cases WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    if case_row is None:
        return None

    decision_rows = conn.execute(
        """
        SELECT decision_id, case_id, action, reviewer, reason, notes, evidence_version, created_at
        FROM decisions
        WHERE case_id = ?
        ORDER BY decision_id ASC
        """,
        (case_id,),
    ).fetchall()
    decisions = [_row_to_decision(row) for row in decision_rows if row is not None]

    snapshot_rows = conn.execute(
        """
        SELECT case_id, evidence_version, source, source_id, alert_date, queue_state,
               priority_score, coverage_ab, coverage_followup, persistence,
               flagged_pixels, visible_pixels, persistent_pixels, captured_at
        FROM evidence_snapshots
        WHERE case_id = ?
        ORDER BY evidence_version ASC
        """,
        (case_id,),
    ).fetchall()
    snapshots = [
        EvidenceSnapshotRecord(
            case_id=s["case_id"],
            evidence_version=s["evidence_version"],
            source=s["source"],
            source_id=s["source_id"],
            alert_date=s["alert_date"],
            queue_state=s["queue_state"],
            priority_score=s["priority_score"],
            coverage_ab=s["coverage_ab"],
            coverage_followup=s["coverage_followup"],
            persistence=s["persistence"],
            flagged_pixels=s["flagged_pixels"],
            visible_pixels=s["visible_pixels"],
            persistent_pixels=s["persistent_pixels"],
            captured_at=s["captured_at"],
        )
        for s in snapshot_rows
    ]

    return DecisionAuditHistoryResponse(
        case_id=case_id,
        current_evidence_version=int(case_row["evidence_version"]),
        decision_count=len(decisions),
        decisions=decisions,
        evidence_snapshots=snapshots,
    )


def ingest_observation_idempotently(
    conn: sqlite3.Connection,
    payload: dict,
) -> tuple[CaseDetailResponse, bool]:
    """Ingest a versioned observation safely without touching decisions.

    Returns (detail, idempotent_replay). Re-importing an identical payload at the same
    version returns cleanly with idempotent_replay=True; changing evidence at an equal
    or older version raises DecisionConflictError.
    """
    case_id = str(payload["case_id"])
    incoming_version = int(payload.get("version", 1))
    existing = conn.execute(
        "SELECT evidence_version, source_id, alert_date, flagged_pixels, visible_pixels, persistent_pixels FROM cases WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    if existing is not None:
        current_version = int(existing["evidence_version"])
        if incoming_version < current_version:
            raise DecisionConflictError(
                f"Stale observation version {incoming_version} for '{case_id}'; current version is {current_version}."
            )
        if incoming_version == current_version:
            metrics = payload.get("metrics", {})
            same_identity = (
                existing["source_id"] == payload.get("source_id")
                and str(existing["alert_date"]) == str(payload.get("alert_date"))
                and existing["flagged_pixels"] == metrics.get("flagged")
                and existing["visible_pixels"] == metrics.get("visible")
                and existing["persistent_pixels"] == metrics.get("persistent")
            )
            if same_identity:
                detail = get_case_detail(conn, case_id)
                assert detail is not None
                return detail, True
            raise DecisionConflictError(
                f"Evidence version {incoming_version} already exists for '{case_id}' with different observation data."
            )

    upsert_case(conn, payload)
    detail = get_case_detail(conn, case_id)
    if detail is None:
        raise RuntimeError(f"Failed to reload ingested case '{case_id}'")
    return detail, False


def record_case_prediction(
    conn: sqlite3.Connection,
    case_id: str,
    payload: CasePredictionCreateRequest,
) -> CasePredictionRecord | None:
    """Append a model prediction record separately from case observation snapshots."""
    case_row = conn.execute(
        "SELECT evidence_version FROM cases WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    if case_row is None:
        return None
    current_version = int(case_row["evidence_version"])
    if payload.evidence_version != current_version:
        raise DecisionConflictError(
            f"Prediction evidence_version {payload.evidence_version} does not match current case version {current_version}."
        )
    conf_available = bool(payload.confidence_available and payload.calibrated_confidence is not None)
    calibrated = payload.calibrated_confidence if conf_available else None
    recorded_at = utc_now_iso()
    cursor = conn.execute(
        """
        INSERT INTO model_predictions (
            case_id, evidence_version, model_name, model_version, raw_score,
            calibrated_confidence, confidence_available, provenance_id, recorded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            case_id,
            payload.evidence_version,
            payload.model_name.strip(),
            payload.model_version.strip(),
            payload.raw_score,
            calibrated,
            1 if conf_available else 0,
            payload.provenance_id.strip(),
            recorded_at,
        ),
    )
    return CasePredictionRecord(
        prediction_id=int(cursor.lastrowid),
        case_id=case_id,
        evidence_version=payload.evidence_version,
        model_name=payload.model_name.strip(),
        model_version=payload.model_version.strip(),
        raw_score=payload.raw_score,
        calibrated_confidence=calibrated,
        confidence_available=conf_available,
        provenance_id=payload.provenance_id.strip(),
        recorded_at=recorded_at,
    )


def list_case_predictions(conn: sqlite3.Connection, case_id: str) -> list[CasePredictionRecord]:
    """List append-only model predictions linked to a case."""
    rows = conn.execute(
        """
        SELECT prediction_id, case_id, evidence_version, model_name, model_version,
               raw_score, calibrated_confidence, confidence_available, provenance_id, recorded_at
        FROM model_predictions
        WHERE case_id = ?
        ORDER BY prediction_id ASC
        """,
        (case_id,),
    ).fetchall()
    return [
        CasePredictionRecord(
            prediction_id=int(r["prediction_id"]),
            case_id=r["case_id"],
            evidence_version=int(r["evidence_version"]),
            model_name=r["model_name"],
            model_version=r["model_version"],
            raw_score=float(r["raw_score"]),
            calibrated_confidence=r["calibrated_confidence"],
            confidence_available=bool(r["confidence_available"]),
            provenance_id=r["provenance_id"],
            recorded_at=r["recorded_at"],
        )
        for r in rows
    ]


def record_reviewer_feedback(
    conn: sqlite3.Connection,
    case_id: str,
    payload: ReviewerFeedbackRequest,
) -> ReviewerFeedbackRecord | None:
    """Persist human impression feedback strictly marked not_training_label=True."""
    case_row = conn.execute(
        "SELECT evidence_version FROM cases WHERE case_id = ?",
        (case_id,),
    ).fetchone()
    if case_row is None:
        return None
    version = payload.evidence_version or int(case_row["evidence_version"])
    reviewer = payload.reviewer.strip()
    if not reviewer:
        raise ValueError("Reviewer name must not be blank.")
    notes = payload.notes.strip()
    created_at = utc_now_iso()
    cursor = conn.execute(
        """
        INSERT INTO reviewer_feedback (
            case_id, evidence_version, reviewer, classification, notes, not_training_label, created_at
        ) VALUES (?, ?, ?, ?, ?, 1, ?)
        """,
        (case_id, version, reviewer, payload.classification, notes, created_at),
    )
    return ReviewerFeedbackRecord(
        feedback_id=int(cursor.lastrowid),
        case_id=case_id,
        evidence_version=version,
        reviewer=reviewer,
        classification=payload.classification,
        notes=notes,
        not_training_label=True,
        created_at=created_at,
    )


def list_reviewer_feedback(conn: sqlite3.Connection, case_id: str) -> list[ReviewerFeedbackRecord]:
    """Return reviewer corrections recorded separately from training labels."""
    rows = conn.execute(
        """
        SELECT feedback_id, case_id, evidence_version, reviewer, classification, notes, not_training_label, created_at
        FROM reviewer_feedback
        WHERE case_id = ?
        ORDER BY feedback_id ASC
        """,
        (case_id,),
    ).fetchall()
    return [
        ReviewerFeedbackRecord(
            feedback_id=int(r["feedback_id"]),
            case_id=r["case_id"],
            evidence_version=int(r["evidence_version"]),
            reviewer=r["reviewer"],
            classification=r["classification"],
            notes=r["notes"],
            not_training_label=bool(r["not_training_label"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]
