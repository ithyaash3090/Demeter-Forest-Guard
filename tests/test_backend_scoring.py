"""Unit tests for Phase 3 Task 1 100-pt priority scoring and missing-input normalization."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.scoring import compute_priority


class BackendScoringTests(unittest.TestCase):
    def test_missing_protected_area_normalizes_71_of_90_to_78_9(self) -> None:
        # 30 * 1.0 + 30 * 0.90 + 20 * (250/500) + 10 * (1.2/3.0)? Let's hit exact 71/90:
        # change_strength=0.90 (27.0) + persistence=0.90 (27.0) + visible=250 (10.0) + dates=2.1?
        # 30 * 0.90 (27.0) + 30 * 0.80 (24.0) + 20 * (250/500)=10.0 + 10*(3/3)=10.0 => 71.0 / 90.0!
        res = compute_priority(
            queue_state="ranked",
            change_strength=0.90,
            persistence=0.80,
            visible_pixels=250,
            distinct_alert_dates=3,
            protected_area_overlap=None,
        )
        self.assertEqual(res.raw_points, 71.0)
        self.assertEqual(res.available_max_points, 90.0)
        self.assertEqual(res.normalized_score, 78.9)
        self.assertIn("protected_area", res.missing_inputs)
        self.assertFalse(res.confidence_available)

    def test_non_ranked_cases_stay_unranked_even_with_context_inputs(self) -> None:
        res = compute_priority(
            queue_state="needs_clearer_imagery",
            change_strength=0.95,
            persistence=0.95,
            visible_pixels=500,
            distinct_alert_dates=3,
            protected_area_overlap=True,
        )
        self.assertIsNone(res.raw_points)
        self.assertIsNone(res.normalized_score)
        self.assertEqual(res.available_max_points, 100.0)

    def test_api_detail_exposes_breakdown_and_missing_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            clear = client.get("/api/cases/SIM-CLEAR").json()
            self.assertEqual(len(clear["priority_breakdown"]), 5)
            self.assertIn("protected_area", clear["missing_inputs"])
            self.assertEqual(clear["available_priority_max"], 90.0)
            self.assertFalse(clear["confidence_available"])
            self.assertIsNone(clear["calibrated_confidence"])
            self.assertIsNotNone(clear["confidence_note"])


if __name__ == "__main__":
    unittest.main()
