"""Unit tests for Phase 1 Task 3 GET /api/cases/{id} endpoint."""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app

SITES_JSON_PATH = Path(__file__).resolve().parents[1] / "frontend" / "src" / "sites.json"


class BackendCaseDetailTests(unittest.TestCase):
    def test_get_case_detail_returns_distinct_dates_and_source_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            resp = client.get("/api/cases/SIM-CLEAR")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()

            self.assertEqual(body["case_id"], "SIM-CLEAR")
            self.assertEqual(body["source"], "simulated")
            self.assertEqual(body["version"], 1)
            self.assertEqual(body["alert_date"], "2024-07-03")
            self.assertEqual([f["role"] for f in body["frames"]], ["A", "B", "C"])
            self.assertEqual(
                [f["acquired"] for f in body["frames"]],
                ["2023-07-01", "2024-07-01", "2025-07-01"],
            )
            self.assertNotEqual(body["alert_date"], body["frames"][1]["acquired"])
            self.assertEqual(len(body["alerts"]), 1)
            self.assertEqual(body["alerts"][0]["source_alert_id"], "SIM-CLEAR-ALERT-01")
            self.assertEqual(body["metrics"]["flagged"], 100)
            self.assertEqual(body["metrics"]["visible"], 90)
            self.assertEqual(body["metrics"]["persistent"], 81)
            self.assertEqual(body["overlays"]["outline"], "outline.png")
            self.assertEqual(body["overlays"]["change"], "change.png")

    def test_get_case_detail_aligns_with_frontend_sites_index(self) -> None:
        sites = json.loads(SITES_JSON_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            resp = client.get("/api/cases/BR051")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()

            self.assertEqual(body["case_id"], "BR051")
            self.assertEqual(
                [(f["role"], f["acquired"], f["stac_id"]) for f in body["frames"]],
                [(f["role"], f["acquired"], f["stac_id"]) for f in sites["BR051"]["frames"]],
            )

    def test_get_case_detail_returns_404_for_missing_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            resp = client.get("/api/cases/DOES-NOT-EXIST")
            self.assertEqual(resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
