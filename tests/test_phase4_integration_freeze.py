"""Phase 4 feature-freeze and full backend integration test suite."""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.schema_freeze import API_CONTRACT_VERSION, verify_frozen_api_contract


class Phase4IntegrationFreezeTests(unittest.TestCase):
    def test_frozen_api_schema_and_contract_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(
                db_path=Path(tmpdir) / "demeter.sqlite3",
                imagery_dir=Path(tmpdir) / "imagery",
            )
            verified = verify_frozen_api_contract(app)
            self.assertEqual(verified["contract_version"], API_CONTRACT_VERSION)
            self.assertEqual(len(verified["openapi_sha256"]), 64)

            client = TestClient(app)
            resp = client.get("/api/meta/contract")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["openapi_sha256"], verified["openapi_sha256"])
            self.assertEqual(body["queue_states"], ["ranked", "needs_clearer_imagery", "open_review"])
            self.assertEqual(
                body["decision_actions"],
                ["escalate", "monitor", "request_imagery", "dismiss"],
            )
            self.assertIn("/api/cases/{case_id}/export", body["routes"])
            self.assertIn("/api/cases/{case_id}/decisions", body["routes"])

    def test_end_to_end_five_case_triage_decisions_and_export_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "demeter.sqlite3"
            imagery_dir = tmp_path / "imagery"
            client = TestClient(create_app(db_path=db_path, imagery_dir=imagery_dir))

            listing = client.get("/api/cases").json()
            self.assertEqual(
                {c["case_id"] for c in listing["ranked"]},
                {"BR051", "BR012", "BR021", "SIM-CLEAR"},
            )
            self.assertEqual(
                {c["case_id"] for c in listing["needs_clearer_imagery"]},
                {"para_hotspot_xingu", "SIM-CLOUD"},
            )
            self.assertEqual(
                {c["case_id"] for c in listing["open_review"]},
                {"tumucumaque_pa"},
            )

            # Submit two successive decisions on BR021 and verify full parity across detail, audit, JSON & HTML
            d1 = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "monitor",
                    "reviewer": "Officer Meera",
                    "reason": "Inspecting paired reports outside grove",
                    "notes": "240 m apart, 6 days apart",
                },
            )
            self.assertEqual(d1.status_code, 201)
            d2 = client.post(
                "/api/cases/BR021/decision",
                json={
                    "action": "dismiss",
                    "reviewer": "Officer Arjun",
                    "reason": "Change outside the grove",
                    "notes": "Confirmed seasonal field boundary",
                },
            )
            self.assertEqual(d2.status_code, 201)

            # Re-open in a fresh FastAPI instance backed by the same SQLite DB
            fresh_client = TestClient(create_app(db_path=db_path, imagery_dir=imagery_dir))
            detail = fresh_client.get("/api/cases/BR021").json()
            audit = fresh_client.get("/api/cases/BR021/decisions").json()
            exported = json.loads(fresh_client.get("/api/cases/BR021/export").text)
            html_doc = fresh_client.get("/api/cases/BR021/export", params={"format": "html"}).text

            self.assertEqual(len(detail["decisions"]), 2)
            self.assertEqual(detail["decisions"], audit["decisions"])
            self.assertEqual(exported["decision_history"], detail["decisions"])
            self.assertEqual(exported["case"]["alert_count"], 2)
            self.assertEqual(exported["case"]["distinct_alert_dates"], 2)
            self.assertEqual(exported["case"]["frames"], detail["frames"])
            self.assertIn("Officer Meera", html_doc)
            self.assertIn("Officer Arjun", html_doc)
            self.assertIn("Change outside the grove", html_doc)
            self.assertIn("240 m apart, 6 days apart", html_doc)

    def test_error_codes_for_invalid_queue_missing_case_and_blank_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = TestClient(
                create_app(
                    db_path=Path(tmpdir) / "demeter.sqlite3",
                    imagery_dir=Path(tmpdir) / "imagery",
                )
            )
            self.assertEqual(client.get("/api/cases", params={"queue": "bogus"}).status_code, 400)
            self.assertEqual(client.get("/api/cases/NO-SITE").status_code, 404)
            self.assertEqual(client.get("/api/cases/NO-SITE/decisions").status_code, 404)
            self.assertEqual(client.get("/api/cases/NO-SITE/export").status_code, 404)
            self.assertEqual(
                client.post(
                    "/api/cases/BR051/decision",
                    json={"action": "dismiss", "reviewer": "Officer A", "reason": "  "},
                ).status_code,
                422,
            )


if __name__ == "__main__":
    unittest.main()
