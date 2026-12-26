"""Unit tests for Phase 3 Task 2 queue gating, empty masks, and uncalibrated score guardrails."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import get_connection, init_db, upsert_case


def _ab_only_frames() -> list[dict]:
    grid = {
        "crs": "EPSG:32721",
        "size": [256, 256],
        "transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 9000000.0],
        "pixel_size_m": 10.0,
    }
    return [
        {"role": "A", "acquired": "2024-07-01", "grid": dict(grid), "image": "A.png", "valid": "A-valid.png"},
        {"role": "B", "acquired": "2025-07-01", "grid": dict(grid), "image": "B.png", "valid": "B-valid.png"},
    ]


class BackendTriageGatingTests(unittest.TestCase):
    def test_blocks_ranking_override_on_low_coverage_and_missing_followup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demeter.sqlite3"
            init_db(db_path)
            with get_connection(db_path) as conn:
                upsert_case(
                    conn,
                    {
                        "case_id": "GATE-LOW-COV",
                        "title": "Low follow-up coverage attempting ranked override",
                        "source": "simulated",
                        "source_id": "GATE-01",
                        "version": 1,
                        "alert_date": "2025-07-05",
                        "queue_state": "ranked",
                        "priority_score": 92.0,
                        "model_score": 0.85,
                        "calibrated_confidence": 0.85,
                        "confidence_available": False,
                        "metrics": {
                            "coverage_ab": 0.99,
                            "coverage_followup": 0.69,
                            "persistence": 0.95,
                            "flagged": 100,
                            "visible": 69,
                            "persistent": 65,
                            "state": "eligible",
                        },
                        "frames": [],
                    },
                )
                upsert_case(
                    conn,
                    {
                        "case_id": "GATE-MISSING-C",
                        "title": "Missing follow-up frame C",
                        "source": "simulated",
                        "source_id": "GATE-02",
                        "version": 1,
                        "alert_date": "2025-07-05",
                        "queue_state": "ranked",
                        "priority_score": 88.0,
                        "metrics": {
                            "coverage_ab": 0.98,
                            "coverage_followup": 0.95,
                            "persistence": 0.90,
                            "flagged": 120,
                            "visible": 114,
                            "persistent": 102,
                            "state": "eligible",
                        },
                        "frames": _ab_only_frames(),
                    },
                )

            client = TestClient(create_app(db_path=db_path, seed_on_startup=False))
            listing = client.get("/api/cases").json()
            self.assertEqual(listing["ranked"], [])
            held_ids = {item["case_id"] for item in listing["needs_clearer_imagery"]}
            self.assertEqual(held_ids, {"GATE-LOW-COV", "GATE-MISSING-C"})

            low_cov = client.get("/api/cases/GATE-LOW-COV").json()
            self.assertIsNone(low_cov["priority_score"])
            self.assertIsNone(low_cov["calibrated_confidence"])
            self.assertFalse(low_cov["confidence_available"])
            self.assertEqual(low_cov["model_score"], 0.85)

    def test_empty_initial_mask_stays_in_open_review_even_if_ranked_hinted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demeter.sqlite3"
            init_db(db_path)
            with get_connection(db_path) as conn:
                upsert_case(
                    conn,
                    {
                        "case_id": "GATE-EMPTY-MASK",
                        "title": "Empty initial mask must stay open for review",
                        "source": "simulated",
                        "source_id": "GATE-03",
                        "version": 1,
                        "alert_date": "2025-07-05",
                        "queue_state": "ranked",
                        "priority_score": 55.0,
                        "metrics": {
                            "coverage_ab": 0.95,
                            "coverage_followup": None,
                            "persistence": None,
                            "flagged": 0,
                            "visible": None,
                            "persistent": None,
                            "state": "eligible",
                        },
                        "frames": [],
                    },
                )

            client = TestClient(create_app(db_path=db_path, seed_on_startup=False))
            listing = client.get("/api/cases").json()
            self.assertEqual([c["case_id"] for c in listing["open_review"]], ["GATE-EMPTY-MASK"])
            self.assertEqual(listing["ranked"], [])
            detail = client.get("/api/cases/GATE-EMPTY-MASK").json()
            self.assertIsNone(detail["priority_score"])
            self.assertEqual(detail["decisions"], [])


if __name__ == "__main__":
    unittest.main()
