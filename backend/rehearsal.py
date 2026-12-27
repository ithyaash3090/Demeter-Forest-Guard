"""Deterministic demo database reset engine and live rehearsal stability verifier."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from .db import get_connection, init_db, seed_default_cases
from .models import RehearsalCaseCheck, RehearsalStabilityReport
from .pipeline import FIVE_CASE_EXPECTED_QUEUES, evaluate_five_case_readiness
from .schema_freeze import API_CONTRACT_VERSION, verify_frozen_api_contract

FRONTEND_DIST_DIR = Path(__file__).resolve().parents[1] / "frontend" / "dist"


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_canonical_seed_digest(conn: sqlite3.Connection) -> str:
    """Compute a timestamp-independent SHA-256 digest of seeded cases, frames, and alerts."""
    cases_rows = [
        dict(row)
        for row in conn.execute(
            """
            SELECT case_id, site_id, title, source, source_id, evidence_version,
                   alert_date, latitude, longitude, queue_state, imagery_state,
                   priority_score, priority_max, hectares, coverage_ab,
                   coverage_followup, persistence, flagged_pixels, visible_pixels,
                   persistent_pixels, model_score, calibrated_confidence,
                   protected_area, nearby_fire_count, missing_inputs_json,
                   priority_breakdown_json
            FROM cases
            ORDER BY case_id ASC
            """
        ).fetchall()
    ]
    frames_rows = [
        dict(row)
        for row in conn.execute(
            """
            SELECT case_id, role, acquired, stac_id, crs, size_json, transform_json,
                   pixel_size_m, image_path, valid_path
            FROM case_frames
            ORDER BY case_id ASC, role ASC
            """
        ).fetchall()
    ]
    alerts_rows = [
        dict(row)
        for row in conn.execute(
            """
            SELECT case_id, source_alert_id, source, alert_date,
                   latitude, longitude, changed_pixels, ndvi_drop
            FROM case_alerts
            ORDER BY case_id ASC, source_alert_id ASC
            """
        ).fetchall()
    ]
    canonical = json.dumps(
        {
            "cases": cases_rows,
            "frames": frames_rows,
            "alerts": alerts_rows,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _validate_safe_db_path(
    db_path: Path | str,
    dist_dir: Path | str | None = None,
) -> Path:
    resolved_db = Path(db_path).resolve()
    if dist_dir is not None:
        resolved_dist = Path(dist_dir).resolve()
        if resolved_db == resolved_dist or resolved_dist in resolved_db.parents:
            raise ValueError("SQLite database cannot live inside the static build directory")
    resolved_db.parent.mkdir(parents=True, exist_ok=True)
    return resolved_db


def reset_demo_database(
    db_path: Path | str,
    *,
    imagery_dir: Path | str | None = None,
    dist_dir: Path | str = FRONTEND_DIST_DIR,
    remove_existing: bool = True,
) -> dict[str, object]:
    """Deterministically rebuild a clean SQLite database for live demo rehearsal."""
    safe_db = _validate_safe_db_path(db_path, dist_dir=dist_dir)
    if remove_existing:
        for suffix in ("", "-wal", "-shm"):
            target = Path(f"{safe_db}{suffix}")
            if target.exists():
                target.unlink()

    init_db(safe_db)
    resolved_imagery = Path(imagery_dir) if imagery_dir is not None else safe_db.parent / "imagery"
    with get_connection(safe_db) as conn:
        seed_default_cases(conn, imagery_dir=resolved_imagery)
        digest = compute_canonical_seed_digest(conn)
        statuses = evaluate_five_case_readiness(conn)
        five_ready = all(item.queue_matches and item.export_ready for item in statuses)
        total_cases = int(conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0])
        decision_count = int(conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])
        conn.execute(
            """
            INSERT INTO rehearsal_resets (
                db_path, seed_digest_sha256, case_count, five_case_ready, recorded_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(safe_db),
                digest,
                total_cases,
                1 if five_ready else 0,
                _now_iso(),
            ),
        )

    return {
        "db_path": str(safe_db),
        "seed_digest_sha256": digest,
        "total_cases": total_cases,
        "decision_count": decision_count,
        "five_case_ready": five_ready,
    }


def run_rehearsal_stability_probe(*, rounds: int = 3) -> RehearsalStabilityReport:
    """Verify deterministic DB reset parity and multi-round 5-case live walkthrough stability."""
    from .app import create_app

    if rounds < 1:
        raise ValueError("rounds must be >= 1")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_one = tmp_path / "rehearsal_a.sqlite3"
        db_two = tmp_path / "rehearsal_b.sqlite3"
        img_dir = tmp_path / "imagery"

        reset_one = reset_demo_database(db_one, imagery_dir=img_dir)
        reset_two = reset_demo_database(db_two, imagery_dir=img_dir)
        deterministic_ok = reset_one["seed_digest_sha256"] == reset_two["seed_digest_sha256"]

        app = create_app(db_path=db_one, imagery_dir=img_dir, seed_on_startup=False)
        verify_frozen_api_contract(app)

        requests_sent = 0
        failed_requests = 0
        latencies_ms: list[float] = []
        case_checks: list[RehearsalCaseCheck] = []

        with TestClient(app) as client:
            for round_idx in range(rounds):
                for cid in FIVE_CASE_EXPECTED_QUEUES:
                    t0 = time.perf_counter()
                    detail_resp = client.get(f"/api/cases/{cid}")
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    requests_sent += 1
                    if detail_resp.status_code != 200:
                        failed_requests += 1
                        continue

                    t1 = time.perf_counter()
                    export_resp = client.get(f"/api/cases/{cid}/export")
                    latencies_ms.append((time.perf_counter() - t1) * 1000.0)
                    requests_sent += 1
                    if export_resp.status_code != 200:
                        failed_requests += 1

                    if round_idx == 0:
                        detail = detail_resp.json()
                        expected_q = FIVE_CASE_EXPECTED_QUEUES[cid]
                        passed = (
                            detail_resp.status_code == 200
                            and export_resp.status_code == 200
                            and detail["queue_state"] == expected_q
                            and len(detail["frames"]) == 3
                        )
                        case_checks.append(
                            RehearsalCaseCheck(
                                case_id=cid,
                                queue_state=detail["queue_state"],
                                frame_count=len(detail["frames"]),
                                alert_count=len(detail["alerts"]),
                                export_status_code=export_resp.status_code,
                                passed=passed,
                            )
                        )

            # Simulate live rehearsal mutation on BR021 and verify clean reset recovery
            post_resp = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Rehearsal Lead",
                    "reason": "Change outside the grove",
                },
            )
            requests_sent += 1
            if post_resp.status_code != 201:
                failed_requests += 1

        clean_restore = reset_demo_database(db_one, imagery_dir=img_dir, remove_existing=True)
        reset_after_clean = (
            clean_restore["decision_count"] == 0
            and clean_restore["seed_digest_sha256"] == reset_one["seed_digest_sha256"]
        )

    max_ms = round(max(latencies_ms) if latencies_ms else 0.0, 2)
    all_passed = (
        deterministic_ok
        and reset_after_clean
        and failed_requests == 0
        and len(case_checks) == 5
        and all(item.passed for item in case_checks)
    )
    return RehearsalStabilityReport(
        contract_version=API_CONTRACT_VERSION,
        seed_digest_sha256=str(reset_one["seed_digest_sha256"]),
        deterministic_reset_verified=deterministic_ok,
        reset_after_rehearsal_clean=reset_after_clean,
        total_seeded_cases=int(reset_one["total_cases"]),
        rehearsal_requests_sent=requests_sent,
        failed_requests=failed_requests,
        max_latency_ms=max_ms,
        walkthrough_cases=case_checks,
        all_passed=all_passed,
    )
