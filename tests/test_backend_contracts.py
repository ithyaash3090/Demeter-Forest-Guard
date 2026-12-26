"""Unit tests for Phase 1 Task 1 SQLite schema, Pydantic contracts, and FastAPI skeleton."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import create_app
from backend.models import CaseDetailResponse, DecisionCreateRequest

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "backend" / "schema.sql"


def _sample_grid() -> dict:
    return {
        "crs": "LOCAL_SYNTHETIC",
        "size": [32, 32],
        "transform": [10, 0, 0, 0, -10, 320],
        "pixel_size_m": 10,
    }


def _sample_frames() -> list[dict]:
    grid = _sample_grid()
    return [
        {"role": "A", "acquired": "2023-07-01", "grid": grid, "image": "A.png", "valid": "A-valid.png"},
        {"role": "B", "acquired": "2024-07-01", "grid": grid, "image": "B.png", "valid": "B-valid.png"},
        {"role": "C", "acquired": "2025-07-01", "grid": grid, "image": "C.png", "valid": "C-valid.png"},
    ]


class BackendContractTests(unittest.TestCase):
    def test_sqlite_schema_loads_cleanly(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            self.assertTrue({"cases", "case_alerts", "case_frames", "decisions"}.issubset(tables))
        finally:
            conn.close()

    def test_case_detail_contract_accepts_valid_three_date_case(self) -> None:
        case = CaseDetailResponse(
            case_id="SIM-CLEAR",
            site_id="SIM-CLEAR",
            title="Simulated clear persistent clearing",
            source="simulated",
            source_id="SIM-SRC-001",
            version=1,
            alert_date="2024-07-03",
            queue_state="ranked",
            metrics={
                "coverage_ab": 1.0,
                "coverage_followup": 0.9,
                "persistence": 0.9,
                "flagged": 100,
                "visible": 90,
                "persistent": 81,
                "state": "eligible",
            },
            frames=_sample_frames(),
            overlays={"outline": "outline.png", "change": "change.png"},
        )
        self.assertEqual(case.case_id, "SIM-CLEAR")
        self.assertEqual([f.role for f in case.frames], ["A", "B", "C"])

    def test_case_detail_rejects_non_chronological_frames(self) -> None:
        frames = _sample_frames()
        frames[1]["acquired"] = "2023-07-01"
        with self.assertRaises(ValidationError):
            CaseDetailResponse(
                case_id="SIM-BAD",
                title="Invalid order",
                source="simulated",
                source_id="SIM-BAD-1",
                version=1,
                alert_date="2024-07-03",
                queue_state="needs_clearer_imagery",
                metrics={"state": "needs_clearer_imagery"},
                frames=frames,
            )

    def test_decision_request_rejects_blank_reason(self) -> None:
        with self.assertRaises(ValidationError):
            DecisionCreateRequest(action="dismiss", reviewer="Officer A", reason="   ")

    def test_fastapi_skeleton_health_and_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(create_app(db_path=Path(tmpdir) / "test.sqlite3"))
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            cases_resp = client.get("/api/cases")
            self.assertEqual(cases_resp.status_code, 200)
            self.assertGreaterEqual(cases_resp.json()["total_cases"], 2)


if __name__ == "__main__":
    unittest.main()
