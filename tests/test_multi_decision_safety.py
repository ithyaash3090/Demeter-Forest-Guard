"""Unit tests for Phase 4 Task 3 append-only multi-decision safety and snapshot preservation."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import get_connection


class MultiDecisionSafetyTests(unittest.TestCase):
    def test_sqlite_triggers_block_updating_or_deleting_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demeter.sqlite3"
            client = TestClient(
                create_app(db_path=db_path, imagery_dir=Path(tmpdir) / "imagery")
            )
            created = client.post(
                "/api/cases/BR051/decision",
                json={
                    "action": "monitor",
                    "reviewer": "Officer A",
                    "reason": "Initial observation",
                    "notes": "Keep watch",
                },
            )
            self.assertEqual(created.status_code, 201)
            decision_id = created.json()["decision_id"]

            with get_connection(db_path) as conn:
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "UPDATE decisions SET reason = 'tampered' WHERE decision_id = ?",
                        (decision_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "DELETE FROM decisions WHERE decision_id = ?",
                        (decision_id,),
                    )

    def test_evidence_revision_bump_preserves_prior_decisions_and_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            imagery_dir = tmp_path / "imagery"
            client = TestClient(create_app(db_path=db_path, imagery_dir=imagery_dir))

            d1 = client.post(
                "/api/cases/BR012/decision",
                json={
                    "action": "request_imagery",
                    "reviewer": "Officer One",
                    "reason": "Confirm southern edge",
                    "notes": "v1 review",
                    "expected_version": 1,
                    "expected_last_decision_id": 0,
                },
            )
            self.assertEqual(d1.status_code, 201)
            id1 = d1.json()["decision_id"]

            # Re-ingest BR012 at evidence version 2 (simulating updated follow-up evidence)
            v1_case = client.get("/api/cases/BR012").json()
            reingest = client.post(
                "/api/cases/ingest",
                json={
                    "case_id": "BR012",
                    "site_id": "BR012",
                    "title": "BR012 · Updated follow-up evidence",
                    "source": v1_case["source"],
                    "source_id": v1_case["source_id"],
                    "version": 2,
                    "alert_date": v1_case["alert_date"],
                    "latitude": v1_case["latitude"],
                    "longitude": v1_case["longitude"],
                    "metrics": {
                        "coverage_ab": 0.98,
                        "coverage_followup": 0.95,
                        "persistence": 0.91,
                        "flagged": 340,
                        "visible": 323,
                        "persistent": 294,
                        "state": "eligible",
                    },
                    "frames": v1_case["frames"],
                    "alerts": v1_case["alerts"],
                },
            )
            self.assertEqual(reingest.status_code, 201)
            self.assertEqual(reingest.json()["version"], 2)

            # Stale client expecting v1 gets 409 Conflict
            stale = client.post(
                "/api/cases/BR012/decision",
                json={
                    "action": "escalate",
                    "reviewer": "Officer Two",
                    "reason": "Stale v1 submission",
                    "expected_version": 1,
                },
            )
            self.assertEqual(stale.status_code, 409)

            # Fresh v2 decision succeeds and appends after v1 decision
            d2 = client.post(
                "/api/cases/BR012/decision",
                json={
                    "action": "escalate",
                    "reviewer": "Officer Two",
                    "reason": "Confirmed persistent clearing in v2",
                    "notes": "Dispatching field team",
                    "expected_version": 2,
                    "expected_last_decision_id": id1,
                },
            )
            self.assertEqual(d2.status_code, 201)
            self.assertEqual(d2.json()["evidence_version"], 2)

            # Reload app from disk and inspect audit history + exports
            reloaded = TestClient(create_app(db_path=db_path, imagery_dir=imagery_dir))
            audit = reloaded.get("/api/cases/BR012/decisions")
            self.assertEqual(audit.status_code, 200)
            abody = audit.json()
            self.assertEqual(abody["current_evidence_version"], 2)
            self.assertEqual(abody["decision_count"], 2)
            self.assertEqual(
                [(d["evidence_version"], d["reviewer"], d["action"]) for d in abody["decisions"]],
                [(1, "Officer One", "request_imagery"), (2, "Officer Two", "escalate")],
            )
            self.assertEqual(
                [s["evidence_version"] for s in abody["evidence_snapshots"]],
                [1, 2],
            )
            self.assertEqual(abody["evidence_snapshots"][0]["flagged_pixels"], 310)
            self.assertEqual(abody["evidence_snapshots"][1]["flagged_pixels"], 340)

            exported = reloaded.get("/api/cases/BR012/export").json()
            self.assertEqual(exported["decision_history"], abody["decisions"])


if __name__ == "__main__":
    unittest.main()
