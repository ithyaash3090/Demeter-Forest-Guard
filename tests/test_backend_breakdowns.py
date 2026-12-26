"""Unit tests for Phase 2 Task 3 acquisition vs. alert dates and coverage breakdowns."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app


class BackendBreakdownsTests(unittest.TestCase):
    def test_clear_and_cloudy_cases_expose_coverage_breakdowns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            clear = client.get("/api/cases/SIM-CLEAR").json()
            cb = clear["coverage_breakdown"]
            self.assertEqual(cb["coverage_ab_pct"], 100.0)
            self.assertEqual(cb["coverage_followup_pct"], 90.0)
            self.assertEqual(cb["persistence_pct"], 90.0)
            self.assertTrue(cb["passes_ab_gate"])
            self.assertTrue(cb["passes_followup_gate"])
            self.assertEqual(cb["hold_reasons"], [])
            self.assertIn("90/100", cb["explanation"])

            dates = clear["dates_summary"]
            self.assertEqual(dates["alert_dates"], ["2024-07-03"])
            self.assertEqual(dates["distinct_alert_date_count"], 1)
            self.assertEqual(
                dates["acquisition_dates"],
                {"A": "2023-07-01", "B": "2024-07-01", "C": "2025-07-01"},
            )
            self.assertGreater(dates["baseline_to_alert_days"], 0)
            self.assertGreater(dates["alert_to_followup_days"], 0)

            cloudy = client.get("/api/cases/SIM-CLOUD").json()
            cloudy_cb = cloudy["coverage_breakdown"]
            self.assertEqual(cloudy_cb["coverage_followup_pct"], 60.0)
            self.assertTrue(cloudy_cb["passes_ab_gate"])
            self.assertFalse(cloudy_cb["passes_followup_gate"])
            self.assertTrue(cloudy_cb["hold_reasons"])

    def test_br021_exposes_distinct_alert_dates_separate_from_acquisition_dates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            br021 = client.get("/api/cases/BR021").json()
            self.assertEqual(br021["distinct_alert_dates"], 2)
            self.assertEqual(br021["dates_summary"]["alert_dates"], ["2024-07-22", "2024-07-28"])
            self.assertEqual(br021["dates_summary"]["distinct_alert_date_count"], 2)
            self.assertEqual(
                br021["dates_summary"]["acquisition_dates"],
                {"A": "2023-07-19", "B": "2024-07-18", "C": "2025-07-13"},
            )

            xingu = client.get("/api/cases/para_hotspot_xingu").json()
            self.assertFalse(xingu["coverage_breakdown"]["passes_followup_gate"])
            self.assertEqual(xingu["queue_state"], "needs_clearer_imagery")


if __name__ == "__main__":
    unittest.main()
