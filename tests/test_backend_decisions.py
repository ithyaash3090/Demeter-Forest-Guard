"""Unit tests for Phase 3 Task 3 POST /api/cases/{id}/decision workflow."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app


class BackendDecisionsTests(unittest.TestCase):
    def test_post_decision_persists_successive_reviews_and_preserves_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "demeter.sqlite3"
            imagery_dir = Path(tmpdir) / "imagery"
            client = TestClient(create_app(db_path=db_path, imagery_dir=imagery_dir))

            before = client.get("/api/cases/BR021").json()
            initial_alerts = before["alerts"]
            self.assertEqual(len(initial_alerts), 2)

            first = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "monitor",
                    "reviewer": "Officer Ananya",
                    "reason": "Need field check on grove boundary",
                    "notes": "First review pass",
                },
            )
            self.assertEqual(first.status_code, 201)
            d1 = first.json()
            self.assertEqual(d1["action"], "monitor")
            self.assertEqual(d1["reviewer"], "Officer Ananya")
            self.assertEqual(d1["evidence_version"], before["version"])

            second = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Senior Officer Ravi",
                    "reason": "Change outside the grove",
                    "notes": "Confirmed agricultural rotation",
                },
            )
            self.assertEqual(second.status_code, 201)
            d2 = second.json()
            self.assertGreater(d2["decision_id"], d1["decision_id"])

            # Simulate app reload against the same SQLite file
            reloaded_client = TestClient(create_app(db_path=db_path, imagery_dir=imagery_dir))
            after = reloaded_client.get("/api/cases/BR021").json()
            self.assertEqual(len(after["decisions"]), 2)
            self.assertEqual(after["decisions"][0]["reason"], "Need field check on grove boundary")
            self.assertEqual(after["decisions"][0]["reviewer"], "Officer Ananya")
            self.assertEqual(after["decisions"][1]["reason"], "Change outside the grove")
            self.assertEqual(after["decisions"][1]["action"], "dismiss")
            self.assertEqual(after["latest_decision"]["decision_id"], d2["decision_id"])
            self.assertEqual(after["alerts"], initial_alerts)

    def test_post_decision_validates_reason_action_and_missing_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            blank_reason = client.post(
                "/api/cases/BR051/decision",
                json={"action": "dismiss", "reviewer": "Officer A", "reason": "   "},
            )
            self.assertEqual(blank_reason.status_code, 422)

            bad_action = client.post(
                "/api/cases/BR051/decision",
                json={"action": "auto_delete", "reviewer": "Officer A", "reason": "invalid"},
            )
            self.assertEqual(bad_action.status_code, 422)

            missing_case = client.post(
                "/api/cases/NO-SUCH-CASE/decision",
                json={"action": "escalate", "reviewer": "Officer A", "reason": "Check site"},
            )
            self.assertEqual(missing_case.status_code, 404)


if __name__ == "__main__":
    unittest.main()
