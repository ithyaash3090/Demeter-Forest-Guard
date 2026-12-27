"""Phase 6 Task 1 edge-case bugfix regression tests (decision persistence, scoring, exports)."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import DecisionConflictError, get_connection, record_decision
from backend.exports import safe_export_stem, write_handover_files
from backend.models import CaseDetailResponse, DecisionCreateRequest
from backend.reconcile import audit_and_repair_case, reconcile_database
from backend.scoring import compute_priority

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase6EdgeBugfixesTests(unittest.TestCase):
    def test_scoring_rejects_nonfinite_and_negative_inputs_and_clamps_bounds(self) -> None:
        for bad_kwargs in (
            {"change_strength": math.nan, "persistence": 0.5, "visible_pixels": 100, "distinct_alert_dates": 1},
            {"change_strength": 0.5, "persistence": math.inf, "visible_pixels": 100, "distinct_alert_dates": 1},
            {"change_strength": 0.5, "persistence": 0.5, "visible_pixels": -1, "distinct_alert_dates": 1},
            {"change_strength": 0.5, "persistence": 0.5, "visible_pixels": 100, "distinct_alert_dates": -2},
        ):
            with self.assertRaises(ValueError):
                compute_priority(
                    queue_state="ranked",
                    protected_area_overlap=True,
                    **bad_kwargs,
                )

        zero_dates = compute_priority(
            queue_state="ranked",
            change_strength=1.0,
            persistence=1.0,
            visible_pixels=500,
            distinct_alert_dates=0,
            protected_area_overlap=True,
        )
        self.assertEqual(zero_dates.raw_points, 90.0)
        self.assertEqual(zero_dates.available_max_points, 100.0)
        self.assertEqual(zero_dates.normalized_score, 90.0)
        self.assertEqual(zero_dates.missing_inputs, ())

        held_with_flag = compute_priority(
            queue_state="needs_clearer_imagery",
            change_strength=0.9,
            persistence=0.9,
            visible_pixels=300,
            distinct_alert_dates=2,
            protected_area_overlap=True,
            confidence_available=True,
        )
        self.assertIsNone(held_with_flag.normalized_score)
        self.assertFalse(held_with_flag.confidence_available)

        all_missing = compute_priority(
            queue_state="ranked",
            change_strength=None,
            persistence=None,
            visible_pixels=None,
            distinct_alert_dates=None,
            protected_area_overlap=None,
            confidence_available=True,
        )
        self.assertIsNone(all_missing.normalized_score)
        self.assertEqual(all_missing.available_max_points, 0.0)
        self.assertFalse(all_missing.confidence_available)
        self.assertEqual(len(all_missing.missing_inputs), 5)

    def test_decision_persistence_crlf_notes_blank_guards_and_optimistic_locks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            client = TestClient(app)

            created = client.post(
                "/api/cases/BR051/decision",
                json={
                    "action": "monitor",
                    "reviewer": "  Field Lead  ",
                    "reason": "  Verify border clearing  ",
                    "notes": "line one\r\nline two\r  ",
                    "expected_version": 1,
                    "expected_last_decision_id": 0,
                },
            )
            self.assertEqual(created.status_code, 201)
            body = created.json()
            self.assertEqual(body["reviewer"], "Field Lead")
            self.assertEqual(body["reason"], "Verify border clearing")
            self.assertEqual(body["notes"], "line one\nline two")

            stale_decision = client.post(
                "/api/cases/BR051/decision",
                json={
                    "action": "escalate",
                    "reviewer": "Inspector 2",
                    "reason": "Stale lock retry",
                    "expected_last_decision_id": 0,
                },
            )
            self.assertEqual(stale_decision.status_code, 409)

            stale_version = client.post(
                "/api/cases/BR051/decision",
                json={
                    "action": "escalate",
                    "reviewer": "Inspector 2",
                    "reason": "Wrong version",
                    "expected_version": 99,
                },
            )
            self.assertEqual(stale_version.status_code, 409)

            with get_connection(db_path) as conn:
                blank_internal = DecisionCreateRequest.model_construct(
                    action="monitor",
                    reviewer="   ",
                    reason="Valid",
                    notes="",
                )
                with self.assertRaises(ValueError):
                    record_decision(conn, "BR051", blank_internal)

                bad_lock = DecisionCreateRequest.model_construct(
                    action="monitor",
                    reviewer="QA",
                    reason="Valid",
                    notes="",
                    expected_version=0,
                )
                with self.assertRaises(ValueError):
                    record_decision(conn, "BR051", bad_lock)

                with self.assertRaises(DecisionConflictError):
                    record_decision(
                        conn,
                        "BR051",
                        DecisionCreateRequest(
                            action="monitor",
                            reviewer="QA",
                            reason="Conflict check",
                            expected_last_decision_id=999,
                        ),
                    )

    def test_ingest_id_and_export_filename_safety_plus_byte_parity(self) -> None:
        self.assertEqual(safe_export_stem("BR051"), "BR051")
        for unsafe in ("", "   ", "..", "../escape", "dir/file"):
            if unsafe in ("", "   ", ".."):
                with self.assertRaises(ValueError):
                    safe_export_stem(unsafe)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "export.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            client = TestClient(app)

            bad_grid_payload = {
                "case_id": "../bad_id",
                "title": "Bad ID probe",
                "source": "Sentinel-2 L2A",
                "source_id": "S2-1",
                "alert_date": "2025-07-01",
                "metrics": {"state": "open_review", "coverage_ab": 0.9, "coverage_followup": 0.9, "flagged": 0, "visible": 0, "persistent": 0},
            }
            self.assertEqual(client.post("/api/cases/ingest", json=bad_grid_payload).status_code, 422)

            nan_grid = {
                "case_id": "SAFE-ID-01",
                "title": "Infinite pixel size probe",
                "source": "Sentinel-2 L2A",
                "source_id": "S2-2",
                "alert_date": "2025-07-01",
                "metrics": {"state": "open_review", "coverage_ab": 0.9, "coverage_followup": 0.9, "flagged": 0, "visible": 0, "persistent": 0},
                "frames": [
                    {
                        "role": "A",
                        "acquired": "2024-07-01",
                        "grid": {"crs": "EPSG:32721", "size": [64, 64], "transform": [10, 0, 0, 0, -10, 0], "pixel_size_m": -5},
                        "image": "A.png",
                        "valid": "A-v.png",
                    }
                ],
            }
            self.assertEqual(client.post("/api/cases/ingest", json=nan_grid).status_code, 422)

            case_detail = CaseDetailResponse.model_validate(client.get("/api/cases/BR021").json())
            case_detail.case_id = "../escape"
            with self.assertRaises(ValueError):
                write_handover_files(case_detail, tmp_path / "exports")

            valid_detail = CaseDetailResponse.model_validate(client.get("/api/cases/BR021").json())
            written = write_handover_files(valid_detail, tmp_path / "exports", exported_at="2026-12-27T10:00:00Z")
            json_bytes = written["json"].read_bytes()
            html_bytes = written["html"].read_bytes()
            self.assertNotIn(b"\r\n", json_bytes)
            self.assertIn(b"BR021", html_bytes)

    def test_reconciliation_detects_and_repairs_priority_drift_and_missing_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "reconcile.sqlite3"
            client = TestClient(create_app(db_path=db_path, imagery_dir=tmp_path / "imagery"))
            client.post(
                "/api/cases/BR021/decision",
                json={"action": "monitor", "reviewer": "QA Drift", "reason": "Before drift check"},
            )

            # Simulate out-of-range drifted score in cases and a legacy decision referencing v2 without snapshot
            with get_connection(db_path) as conn:
                conn.execute("UPDATE cases SET priority_score = 142.5 WHERE case_id = 'SIM-CLEAR'")
                conn.execute(
                    """
                    INSERT INTO decisions (
                        case_id, action, reviewer, reason, notes, evidence_version, created_at
                    ) VALUES ('BR021', 'escalate', 'Legacy QA', 'Legacy review', '', 2, '2026-12-27T09:00:00Z')
                    """
                )
                pre_sim = audit_and_repair_case(conn, "SIM-CLEAR", apply_repairs=False)
                pre_br021 = audit_and_repair_case(conn, "BR021", apply_repairs=False)
                self.assertIsNotNone(pre_sim)
                self.assertIn("priority.normalization_drift", pre_sim.anomalies_found)
                self.assertFalse(pre_sim.healthy)
                self.assertIsNotNone(pre_br021)
                self.assertIn("snapshots.missing_for_decision_version", pre_br021.anomalies_found)

            repaired = reconcile_database(db_path, apply_repairs=True)
            self.assertTrue(repaired.all_healthy, repaired)
            self.assertEqual(repaired.repaired_cases, 2)

            verified = reconcile_database(db_path, apply_repairs=False)
            self.assertTrue(verified.all_healthy)
            self.assertEqual(verified.repaired_cases, 0)

            proc = subprocess.run(
                [sys.executable, "-m", "backend.reconcile"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cli_data = json.loads(proc.stdout)
            self.assertTrue(cli_data["all_healthy"])
            self.assertGreaterEqual(cli_data["total_cases"], 7)


if __name__ == "__main__":
    unittest.main()
