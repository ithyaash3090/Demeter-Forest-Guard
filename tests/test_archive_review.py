import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import SITES_JSON_PATH


class ArchiveReviewTests(unittest.TestCase):
    def test_expansion_preserves_history_and_serves_every_tile(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "review.sqlite3"
            decision = dict(action="monitor", reviewer="QA", reason="Simulated archive test")
            with TestClient(create_app(db)) as original:
                self.assertEqual(original.post("/api/cases/BR021/decision", json=decision).status_code, 201)
                before = original.get("/api/cases/BR021").json()
            sites = json.loads(SITES_JSON_PATH.with_name("additional.json").read_text())
            primary = json.loads(SITES_JSON_PATH.read_text())
            self.assertEqual(set(sites) | set(primary), {f"BR{i:03}" for i in range(1, 101)}
                             | {"para_hotspot_xingu", "tumucumaque_pa"})
            with TestClient(create_app(db, include_archive=True)) as client:
                queues = client.get("/api/cases").json()
                ids = {row["case_id"] for name in ("ranked", "open_review", "needs_clearer_imagery")
                       for row in queues[name]}
                self.assertTrue((set(sites) | set(primary)) <= ids)
                self.assertEqual(before, client.get("/api/cases/BR021").json())
                for key, site in sites.items():
                    path = "/api/cases/" + key
                    case = client.get(path).json()
                    self.assertIsNone(case["calibrated_confidence"])
                    self.assertEqual(case["queue_state"] == "ranked", case["priority_score"] is not None)
                    self.assertNotEqual(case["alert_date"], site["frames"][1]["acquired"])
                    for frame, expected in zip(case["frames"], site["frames"], strict=True):
                        self.assertEqual(frame["grid"]["size"], [256, 256])
                        self.assertEqual({k: frame[k] for k in expected}, expected)
                    receipt = client.post(path + "/decision", json=decision)
                    self.assertEqual(receipt.status_code, 201, key)
                    self.assertEqual(client.get(path + "/export").json()["decision_history"], [receipt.json()])
                    self.assertIn(decision["reason"], client.get(path + "/export?format=html").text)
            with TestClient(create_app(db, include_archive=True)) as reopened:
                self.assertEqual(before, reopened.get("/api/cases/BR021").json())
                for key in sites:
                    self.assertEqual(len(reopened.get(f"/api/cases/{key}").json()["decisions"]), 1)
