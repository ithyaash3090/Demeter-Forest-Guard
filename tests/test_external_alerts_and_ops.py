"""Tests covering INPE DETER, GLAD/RADD, prediction separation, idempotency, and operations."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import (
    DecisionConflictError,
    get_connection,
    ingest_observation_idempotently,
    init_db,
    seed_default_cases,
)
from backend.external_alerts import (
    fetch_with_retry_and_credentials,
    normalize_deter_record,
    normalize_glad_radd_record,
    reconcile_external_alerts,
)
from backend.operations import (
    backup_and_verify_rollback,
    compare_manifest_checksums,
    evaluate_feed_freshness,
    redact_secrets,
    run_resumable_refresh,
)


class ExternalAlertsAndOpsTests(unittest.TestCase):
    def test_deter_revisions_dedup_and_glad_radd_credentials_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = init_db(Path(tmp) / "test.sqlite3")
            with get_connection(db) as conn:
                seed_default_cases(conn)
                a1 = normalize_deter_record(
                    {
                        "gid": "DETER-9901",
                        "classname": "DEGRADACAO",
                        "view_date": "2024-07-19",
                        "geometry": {"type": "Point", "coordinates": [-64.06, -9.56]},
                    },
                    case_id="BR051",
                    fetched_at="2024-07-20T01:00:00Z",
                )
                res1 = reconcile_external_alerts(conn, [a1, a1])
                self.assertEqual(res1["inserted"], 1)
                self.assertEqual(res1["unchanged"], 1)

                a1_revised = normalize_deter_record(
                    {
                        "gid": "DETER-9901",
                        "classname": "DESMATAMENTO_CR",
                        "view_date": "2024-07-19",
                        "geometry": {"type": "Point", "coordinates": [-64.061, -9.561]},
                    },
                    case_id="BR051",
                    fetched_at="2024-07-21T02:00:00Z",
                )
                res2 = reconcile_external_alerts(conn, [a1_revised])
                self.assertEqual(res2["revised"], 1)
                revs = conn.execute(
                    "SELECT COUNT(*) FROM external_alert_revisions WHERE external_id = 'DETER-9901'"
                ).fetchone()[0]
                self.assertEqual(revs, 2)

                # GLAD missing credentials leaves store untouched
                missing_creds = fetch_with_retry_and_credentials(
                    feed_name="GLAD",
                    api_key=None,
                    fetcher=lambda: [{"id": "X"}],
                )
                self.assertEqual(missing_creds["status"], "credentials_unavailable")

                # RADD transient outage recovers within retries without inflating BR051 priority
                attempts = {"n": 0}

                def flaky_radd():
                    attempts["n"] += 1
                    if attempts["n"] < 2:
                        raise ConnectionError("Temporary 503")
                    return [
                        {
                            "alert_id": "RADD-1",
                            "sensor_date": "2024-07-20",
                            "confidence": 4,
                            "geometry": {"type": "Point", "coordinates": [-64.06, -9.56]},
                        }
                    ]

                recovered = fetch_with_retry_and_credentials(
                    feed_name="RADD",
                    api_key="test-token-123",
                    fetcher=flaky_radd,
                )
                self.assertEqual(recovered["status"], "ok")
                self.assertEqual(recovered["attempts"], 2)
                radd_norm = normalize_glad_radd_record("RADD", recovered["records"][0], case_id="BR051")
                self.assertEqual(radd_norm.confidence_class, "highest")
                reconcile_external_alerts(conn, [radd_norm])

                before_dates = conn.execute(
                    "SELECT COUNT(DISTINCT alert_date) FROM case_alerts WHERE case_id = 'BR051'"
                ).fetchone()[0]
                reconcile_external_alerts(conn, [radd_norm])
                after_dates = conn.execute(
                    "SELECT COUNT(DISTINCT alert_date) FROM case_alerts WHERE case_id = 'BR051'"
                ).fetchone()[0]
                self.assertEqual(before_dates, after_dates)

    def test_separate_prediction_and_idempotent_observation_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(db_path=Path(tmp) / "api.sqlite3")
            client = TestClient(app)

            pred = client.post(
                "/api/cases/BR051/predictions",
                json={
                    "evidence_version": 1,
                    "model_name": "siamese_unet_resnet34",
                    "model_version": "siamese-unet-resnet34-1.0.0",
                    "raw_score": 0.64,
                    "calibrated_confidence": None,
                    "confidence_available": False,
                    "provenance_id": "prov-test-1",
                },
            )
            self.assertEqual(pred.status_code, 201)
            self.assertFalse(pred.json()["confidence_available"])

            stale_pred = client.post(
                "/api/cases/BR051/predictions",
                json={
                    "evidence_version": 99,
                    "model_name": "siamese_unet_resnet34",
                    "model_version": "siamese-unet-resnet34-1.0.0",
                    "raw_score": 0.5,
                    "provenance_id": "prov-stale",
                },
            )
            self.assertEqual(stale_pred.status_code, 409)

            fb = client.post(
                "/api/cases/BR051/feedback",
                json={
                    "reviewer": "Officer A",
                    "classification": "seasonal_crops",
                    "notes": "Confirmed crop harvest cycle",
                },
            )
            self.assertEqual(fb.status_code, 201)
            self.assertTrue(fb.json()["not_training_label"])

            with get_connection(app.state.db_path) as conn:
                detail = client.get("/api/cases/BR051").json()
                base_payload = {
                    "case_id": detail["case_id"],
                    "site_id": detail["site_id"],
                    "title": detail["title"],
                    "source": detail["source"],
                    "source_id": detail["source_id"],
                    "version": detail["version"],
                    "alert_date": str(detail["alert_date"]),
                    "metrics": detail["metrics"],
                    "frames": detail["frames"],
                }
                _, replayed = ingest_observation_idempotently(conn, base_payload)
                self.assertTrue(replayed)

                conflicting = {
                    **base_payload,
                    "metrics": {**detail["metrics"], "flagged": (detail["metrics"]["flagged"] or 0) + 5},
                }
                with self.assertRaises(DecisionConflictError):
                    ingest_observation_idempotently(conn, conflicting)

    def test_resumable_refresh_secret_redaction_backup_and_checksum_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ops.sqlite3"
            init_db(db_path)
            with get_connection(db_path) as conn:
                seed_default_cases(conn)
                seen: list[str] = []

                def process(item: str) -> None:
                    if item == "s2" and len(seen) < 2:
                        raise RuntimeError("Upstream error for Bearer super-secret-jwt-123&api_key=abc")
                    seen.append(item)

                interrupted = run_resumable_refresh(
                    conn, feed_name="GLAD", items=["s1", "s2", "s3"], processor=process
                )
                self.assertEqual(interrupted.status, "interrupted")
                self.assertEqual(interrupted.cursor, "s1")
                self.assertNotIn("super-secret-jwt-123", interrupted.last_error or "")
                self.assertNotIn("abc", interrupted.last_error or "")

                resumed = run_resumable_refresh(
                    conn, feed_name="GLAD", items=["s1", "s2", "s3"], processor=lambda x: seen.append(x)
                )
                self.assertEqual(resumed.status, "completed")
                self.assertEqual(seen, ["s1", "s2", "s3"])

                fresh = evaluate_feed_freshness(
                    conn, expected_feeds=("GLAD",), stale_after_hours=24, now_utc=datetime.now(UTC) + timedelta(hours=48)
                )
                self.assertTrue(fresh["has_stale_or_blocked"])

                expected_cases = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]

            backup = backup_and_verify_rollback(db_path, Path(tmp) / "backup.sqlite3")
            self.assertTrue(backup.integrity_ok)
            self.assertTrue(backup.rollback_verified)
            self.assertEqual(backup.case_count, expected_cases)
            self.assertGreaterEqual(backup.case_count, 5)

            parity = compare_manifest_checksums(
                {"a.png": "aaa", "b.png": "bbb"},
                {"a.png": "aaa", "b.png": "different"},
            )
            self.assertFalse(parity["parity_ok"])
            self.assertEqual(parity["mismatched_checksums"], ["b.png"])
            self.assertIn("[REDACTED]", redact_secrets("Bearer xyz123"))


if __name__ == "__main__":
    unittest.main()
