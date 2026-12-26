"""Unit tests for Phase 1 Task 2 SQLite initialization, seeding, and GET /api/cases."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import derive_queue_state, get_connection, init_db, seed_default_cases


class BackendCasesListTests(unittest.TestCase):
    def test_init_and_idempotent_seeding(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demeter.sqlite3"
            init_db(db_path)
            with get_connection(db_path) as conn:
                seed_default_cases(conn)
                first_count = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
                seed_default_cases(conn)
                second_count = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]

            self.assertEqual(first_count, second_count)
            self.assertGreaterEqual(first_count, 5)

    def test_queue_gating_keeps_cloudy_and_empty_masks_out_of_ranked(self) -> None:
        self.assertEqual(
            derive_queue_state(
                {"coverage_ab": 1.0, "coverage_followup": 0.60, "flagged": 100, "visible": 60}
            ),
            "needs_clearer_imagery",
        )
        self.assertEqual(
            derive_queue_state(
                {"coverage_ab": 0.90, "coverage_followup": None, "flagged": 0, "visible": None}
            ),
            "open_review",
        )
        self.assertEqual(
            derive_queue_state(
                {"coverage_ab": 1.0, "coverage_followup": 0.70, "flagged": 100, "visible": 70}
            ),
            "ranked",
        )

    def test_get_cases_separates_ranked_and_held_queues(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            resp = client.get("/api/cases")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()

            ranked_ids = {item["case_id"] for item in body["ranked"]}
            held_ids = {item["case_id"] for item in body["needs_clearer_imagery"]}
            self.assertIn("SIM-CLEAR", ranked_ids)
            self.assertIn("SIM-CLOUD", held_ids)
            self.assertNotIn("SIM-CLOUD", ranked_ids)

            filtered = client.get("/api/cases", params={"queue": "needs_clearer_imagery"})
            self.assertEqual(filtered.status_code, 200)
            self.assertEqual(filtered.json()["ranked"], [])
            self.assertTrue(
                all(c["queue_state"] == "needs_clearer_imagery" for c in filtered.json()["needs_clearer_imagery"])
            )

            bad = client.get("/api/cases", params={"queue": "invalid_queue"})
            self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
