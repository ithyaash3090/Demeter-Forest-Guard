"""Phase 5 Task 1 API error hardening tests (400/404/409/422, reasons, date orders, grids)."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app


def _sample_grid() -> dict:
    return {
        "crs": "EPSG:32721",
        "size": [256, 256],
        "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
        "pixel_size_m": 10.0,
    }


def _valid_ingest_payload() -> dict:
    grid = _sample_grid()
    return {
        "case_id": "ERR-TEST-01",
        "site_id": "ERR-TEST-01",
        "title": "Error hardening test case",
        "source": "Sentinel-2 L2A",
        "source_id": "ERR-SRC-01",
        "version": 1,
        "alert_date": "2025-07-10",
        "latitude": -3.1,
        "longitude": -55.2,
        "metrics": {
            "coverage_ab": 0.95,
            "coverage_followup": 0.90,
            "persistence": 0.85,
            "flagged": 100,
            "visible": 90,
            "persistent": 76,
            "state": "eligible",
        },
        "frames": [
            {"role": "A", "acquired": "2024-07-01", "grid": dict(grid), "image": "A.png", "valid": "A-valid.png"},
            {"role": "B", "acquired": "2025-07-01", "grid": dict(grid), "image": "B.png", "valid": "B-valid.png"},
            {"role": "C", "acquired": "2026-07-01", "grid": dict(grid), "image": "C.png", "valid": "C-valid.png"},
        ],
    }


class Phase5ErrorHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp_path = Path(self._tmp.name)
        self.client = TestClient(
            create_app(db_path=tmp_path / "demeter.sqlite3", imagery_dir=tmp_path / "imagery")
        )

    def test_400_and_404_structured_error_envelopes(self) -> None:
        bad_queue = self.client.get("/api/cases", params={"queue": "unknown_state"})
        self.assertEqual(bad_queue.status_code, 400)
        q_body = bad_queue.json()
        self.assertEqual(q_body["error_code"], "BAD_REQUEST")
        self.assertEqual(q_body["status"], 400)
        self.assertEqual(q_body["path"], "/api/cases")

        for method, path, kwargs in (
            ("GET", "/api/cases/DOES-NOT-EXIST", {}),
            ("GET", "/api/cases/DOES-NOT-EXIST/decisions", {}),
            ("GET", "/api/cases/DOES-NOT-EXIST/export", {}),
            (
                "POST",
                "/api/cases/DOES-NOT-EXIST/decision",
                {"json": {"action": "escalate", "reviewer": "Officer A", "reason": "Check site"}},
            ),
        ):
            resp = self.client.request(method, path, **kwargs)
            self.assertEqual(resp.status_code, 404, path)
            ebody = resp.json()
            self.assertEqual(ebody["error_code"], "NOT_FOUND")
            self.assertEqual(ebody["status"], 404)
            self.assertEqual(ebody["path"], path)
            self.assertIn("DOES-NOT-EXIST", ebody["detail"])

    def test_422_missing_reasons_invalid_actions_and_malformed_json(self) -> None:
        cases = [
            {"action": "dismiss", "reviewer": "Officer A", "reason": ""},
            {"action": "dismiss", "reviewer": "Officer A", "reason": "   \t\n  "},
            {"action": "dismiss", "reviewer": "   ", "reason": "Valid reason"},
            {"action": "delete_alert", "reviewer": "Officer A", "reason": "Valid reason"},
            {"action": "escalate", "reviewer": "Officer A"},
        ]
        for payload in cases:
            resp = self.client.post("/api/cases/BR051/decision", json=payload)
            self.assertEqual(resp.status_code, 422, payload)
            body = resp.json()
            self.assertEqual(body["error_code"], "VALIDATION_ERROR")
            self.assertTrue(body["errors"])

        raw_bad = self.client.post(
            "/api/cases/BR051/decision",
            content="{bad-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(raw_bad.status_code, 422)
        self.assertEqual(raw_bad.json()["error_code"], "VALIDATION_ERROR")

    def test_422_malformed_date_orders_misaligned_grids_and_bad_coords(self) -> None:
        # Inverted B < A date order
        inverted = _valid_ingest_payload()
        inverted["frames"][1]["acquired"] = "2024-06-15"
        resp_inv = self.client.post("/api/cases/ingest", json=inverted)
        self.assertEqual(resp_inv.status_code, 422)
        self.assertEqual(resp_inv.json()["error_code"], "VALIDATION_ERROR")

        # Equal C == B date order
        equal_bc = _valid_ingest_payload()
        equal_bc["frames"][2]["acquired"] = "2025-07-01"
        resp_eq = self.client.post("/api/cases/ingest", json=equal_bc)
        self.assertEqual(resp_eq.status_code, 422)

        # Swapped frame roles A, C, B
        swapped = _valid_ingest_payload()
        swapped["frames"][1]["role"], swapped["frames"][2]["role"] = "C", "B"
        resp_swap = self.client.post("/api/cases/ingest", json=swapped)
        self.assertEqual(resp_swap.status_code, 422)

        # Misaligned CRS across frames
        bad_crs = _valid_ingest_payload()
        bad_crs["frames"][2]["grid"]["crs"] = "EPSG:32722"
        resp_crs = self.client.post("/api/cases/ingest", json=bad_crs)
        self.assertEqual(resp_crs.status_code, 422)
        self.assertIn("Misaligned CRS", resp_crs.json()["detail"])

        # Misaligned dimensions
        bad_dim = _valid_ingest_payload()
        bad_dim["frames"][1]["grid"]["size"] = [512, 512]
        self.assertEqual(self.client.post("/api/cases/ingest", json=bad_dim).status_code, 422)

        # Out-of-range WGS84 latitude & blank source_id
        bad_lat = _valid_ingest_payload()
        bad_lat["latitude"] = 95.0
        self.assertEqual(self.client.post("/api/cases/ingest", json=bad_lat).status_code, 422)

        blank_src = _valid_ingest_payload()
        blank_src["source_id"] = "   "
        self.assertEqual(self.client.post("/api/cases/ingest", json=blank_src).status_code, 422)

        # Out-of-range coordinates in DBSCAN grouping endpoint
        bad_group = self.client.post(
            "/api/alerts/group",
            json={
                "alerts": [
                    {
                        "source_alert_id": "X-1",
                        "source": "GFW",
                        "alert_date": "2025-07-01",
                        "latitude": -91.0,
                        "longitude": -55.0,
                    }
                ]
            },
        )
        self.assertEqual(bad_group.status_code, 422)

    def test_409_conflict_on_stale_decision_revision(self) -> None:
        resp = self.client.post(
            "/api/cases/BR051/decision",
            json={
                "action": "monitor",
                "reviewer": "Officer A",
                "reason": "Testing stale version guard",
                "expected_version": 99,
            },
        )
        self.assertEqual(resp.status_code, 409)
        body = resp.json()
        self.assertEqual(body["error_code"], "CONFLICT")
        self.assertEqual(body["status"], 409)


if __name__ == "__main__":
    unittest.main()
