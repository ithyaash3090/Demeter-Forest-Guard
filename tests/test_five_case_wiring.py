"""Unit tests for Phase 4 Task 2 end-to-end five-case wiring and bundle ingestion."""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import get_connection, init_db
from backend.pipeline import (
    FIVE_CASE_EXPECTED_QUEUES,
    ingest_packaged_imagery_bundle,
    run_five_case_smoke_roundtrip,
)
from imagery.demo import build as build_demo_case


class FiveCaseWiringTests(unittest.TestCase):
    def test_five_demo_cases_ready_and_roundtrip_across_all_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            client = TestClient(
                create_app(
                    db_path=tmp_path / "demeter.sqlite3",
                    imagery_dir=tmp_path / "imagery",
                )
            )

            readiness = client.get("/api/pipeline/five-cases")
            self.assertEqual(readiness.status_code, 200)
            rbody = readiness.json()
            self.assertTrue(rbody["ready"])
            self.assertEqual(len(rbody["cases"]), 5)
            for row in rbody["cases"]:
                self.assertTrue(row["queue_matches"], row)
                self.assertTrue(row["export_ready"], row)
                self.assertEqual(row["frame_count"], 3)
                self.assertFalse(row["confidence_available"])

            # Verify BR021 clusters 2 reports and exports cleanly after a decision
            dec_resp = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Officer Priya",
                    "reason": "Change outside the grove",
                    "notes": "Verified across A/B/C dates",
                },
            )
            self.assertEqual(dec_resp.status_code, 201)

            export_json = client.get("/api/cases/BR021/export").json()
            self.assertEqual(len(export_json["decision_history"]), 1)
            self.assertEqual(export_json["case"]["alert_count"], 2)
            self.assertEqual(export_json["case"]["distinct_alert_dates"], 2)

            export_html = client.get("/api/cases/BR021/export", params={"format": "html"})
            self.assertEqual(export_html.status_code, 200)
            self.assertIn("Change outside the grove", export_html.text)

    def test_ingest_endpoint_and_packaged_bundle_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            bundle_root = tmp_path / "bundles"
            manifest = build_demo_case(bundle_root, cloudy=False)
            case_dir = bundle_root / manifest["case_id"]
            # Ensure case.json includes model score metadata without calibrated confidence
            data = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
            (case_dir / "case.json").write_text(json.dumps(data), encoding="utf-8")

            init_db(db_path)
            with get_connection(db_path) as conn:
                detail = ingest_packaged_imagery_bundle(
                    conn,
                    case_dir,
                    source_id="PKG-SIM-01",
                    alert_date="2024-07-04",
                    model_score=0.82,
                    nearby_fire_count=2,
                )
                self.assertEqual(detail.case_id, "SIM-CLEAR")
                self.assertEqual(detail.queue_state, "ranked")
                self.assertFalse(detail.confidence_available)
                self.assertIsNone(detail.calibrated_confidence)
                self.assertEqual(detail.nearby_fire_count, 2)

            client = TestClient(create_app(db_path=db_path, imagery_dir=tmp_path / "imagery"))
            ingest_resp = client.post(
                "/api/cases/ingest",
                json={
                    "case_id": "CUSTOM-PA-01",
                    "site_id": "CUSTOM-PA-01",
                    "title": "Custom ingested Para site",
                    "source": "Sentinel-2 L2A",
                    "source_id": "GFW-PA-900",
                    "version": 1,
                    "alert_date": "2025-07-10",
                    "model_score": 0.77,
                    "metrics": {
                        "coverage_ab": 0.94,
                        "coverage_followup": 0.85,
                        "persistence": 0.80,
                        "flagged": 250,
                        "visible": 212,
                        "persistent": 170,
                        "state": "eligible",
                    },
                    "frames": manifest["frames"],
                    "alerts": [
                        {
                            "source_alert_id": "GFW-PA-900",
                            "source": "GFW",
                            "alert_date": "2025-07-10",
                            "latitude": -3.1000,
                            "longitude": -52.2000,
                            "changed_pixels": 150,
                        },
                        {
                            "source_alert_id": "GFW-PA-901",
                            "source": "GFW",
                            "alert_date": "2025-07-15",
                            "latitude": -3.1012,
                            "longitude": -52.2000,
                            "changed_pixels": 100,
                        },
                    ],
                },
            )
            self.assertEqual(ingest_resp.status_code, 201)
            ingested = ingest_resp.json()
            self.assertEqual(ingested["queue_state"], "ranked")
            self.assertEqual(ingested["alert_count"], 2)
            self.assertEqual(ingested["distinct_alert_dates"], 2)

    def test_run_five_case_smoke_roundtrip_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            client = TestClient(create_app(db_path=db_path, imagery_dir=tmp_path / "imagery"))
            self.assertEqual(client.get("/api/cases").status_code, 200)

            with get_connection(db_path) as conn:
                exports = run_five_case_smoke_roundtrip(conn)
                self.assertEqual(set(exports), set(FIVE_CASE_EXPECTED_QUEUES))
                for cid, exp in exports.items():
                    self.assertEqual(len(exp.decision_history), 1)
                    self.assertEqual(exp.case.case_id, cid)


if __name__ == "__main__":
    unittest.main()
