"""Production UI routing and private storage checks with a disposable build."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fastapi.testclient import TestClient

from scripts.serve_review import review_app


class ReviewHostTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.db = root / "storage" / "cases.sqlite3"
        self.dist = root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text("<title>Demo build</title>", encoding="utf-8")

    def test_keeps_database_outside_public_tree(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            review_app(self.dist / "private.sqlite3", self.dist)
        with self.assertRaisesRegex(RuntimeError, "build"):
            review_app(self.db, self.dist / "missing")

    def test_entry_api_and_persistence_after_restart(self):
        url = "/api/cases/BR021"
        with TestClient(review_app(self.db, self.dist)) as client:
            self.assertIn("Demo build", client.get("/?case=BR021").text)
            self.assertEqual(client.get("/health").json()["status"], "ok")
            case = client.get(url).json()
            self.assertEqual(case["case_id"], "BR021")
            self.assertEqual(case["decisions"], [])
            result = client.post(url + "/decision", json={
                "action": "monitor", "reviewer": "Demo", "reason": "Verify the grove edge",
                "expected_version": case["version"], "expected_last_decision_id": 0,
            })
            self.assertEqual(result.status_code, 201)
            receipt = result.json()

        with TestClient(review_app(self.db, self.dist)) as restarted:
            self.assertEqual(restarted.get(url).json()["decisions"], [receipt])
            self.assertEqual(restarted.get(url + "/export").json()["decision_history"], [receipt])
            for path in ("/storage/cases.sqlite3", "/cases.sqlite3", "/evidence/missing.png"):
                self.assertEqual(restarted.get(path).status_code, 404)
