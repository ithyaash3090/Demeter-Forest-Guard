"""Regression checks for the Vercel review boundary and persisted SQLite snapshots."""

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from api.index import app
from backend.db import get_connection, init_db, seed_default_cases
from backend.review_store import Conflict, ReviewStore, expand_snapshot

ORIGIN = "https://review.example"
PATH = "/api/cases/BR021"
DECISION = {"action": "monitor", "reviewer": "Test", "reason": "Simulated check"}


class HostedReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            db = init_db(Path(folder) / "test.db")
            with get_connection(db) as connection:
                seed_default_cases(connection)
            cls.seed = db.read_bytes()

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"DEMETER_TEAM_KEY": "test-only"}))
        self.client = self.enterContext(TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN}))
        self.store = AsyncMock()
        self.enterContext(patch("api.index.ReviewStore", return_value=self.store))
        self.store.read.return_value = (self.seed, "original")

    def login(self):
        result = self.client.post("/api/login", data={"key": "test-only"}, follow_redirects=False)
        self.assertEqual(result.status_code, 303)
        self.assertIn("HttpOnly", result.headers["set-cookie"])
        self.assertIn("Secure", result.headers["set-cookie"])

    def test_migrate_private_snapshot_once_with_saved_history(self):
        self.login()
        receipt = self.client.post(PATH + "/decision", json=DECISION).json()
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "expanded.sqlite3"
            self.assertEqual(expand_snapshot(self.store.write.await_args.args[0], db), 97)
            self.assertEqual(expand_snapshot(db.read_bytes(), db), 0)
            with get_connection(db) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM cases").fetchone()[0], 104)
            self.store.read.return_value = (db.read_bytes(), "expanded")
            self.assertEqual(self.client.get(PATH).json()["decisions"], [receipt])
            self.assertEqual(self.client.get("/api/cases/BR100/export").status_code, 200)
            with self.assertRaises(sqlite3.DatabaseError):
                expand_snapshot(b"corrupted snapshot", db)

    def test_team_boundary(self):
        self.assertEqual(self.client.get(PATH).status_code, 401)
        self.assertEqual(self.client.post("/api/login", data={"key": "wrong"}).status_code, 401)
        self.login()
        self.assertEqual(self.client.post("/api/cases/ingest").status_code, 404)
        blocked = self.client.post(PATH + "/decision", json=DECISION, headers={"Origin": "https://other.example"})
        self.assertEqual(blocked.status_code, 403)
        self.store.read.assert_not_awaited()

    def test_receipt_and_exports_survive_fresh_request(self):
        self.login()
        result = self.client.post(PATH + "/decision", json=DECISION)
        self.assertEqual(result.status_code, 201)
        updated = self.store.write.await_args.args[0]
        self.store.write.assert_awaited_once_with(updated, etag="original")
        self.assertNotEqual(updated, self.seed)
        self.store.read.return_value = (updated, "next")
        detail = self.client.get(PATH)
        self.assertEqual(detail.json()["decisions"], [result.json()])
        self.assertIn("no-store", detail.headers["cache-control"])
        self.assertEqual(self.client.get(PATH + "/export").json()["decision_history"], [result.json()])
        self.assertIn("Simulated check", self.client.get(PATH + "/export?format=html").text)
        self.assertEqual(self.store.write.await_count, 1)

    def test_no_false_success_or_implicit_reseeding(self):
        self.login()
        self.assertEqual(self.client.post(PATH + "/decision", json={}).status_code, 422)
        self.store.write.assert_not_awaited()
        for error, status in [(Conflict(), 409), (httpx.ReadTimeout("timeout"), 503)]:
            self.store.write.side_effect = error
            self.assertEqual(self.client.post(PATH + "/decision", json=DECISION).status_code, status)
        self.store.read.side_effect = ValueError("invalid database")
        self.assertEqual(self.client.get(PATH).status_code, 503)
        self.assertEqual(self.store.write.await_count, 2)


class BlobTests(unittest.IsolatedAsyncioTestCase):
    async def test_private_consistent_read_and_conditional_write(self):
        def respond(request):
            if request.method == "GET":
                self.assertEqual(request.url.params["cache"], "0")
                return httpx.Response(200, headers={"ETag": '"v1"'}, content=b"SQLite format 3\x00")
            self.assertEqual(request.headers["x-if-match"], '"v1"')
            self.assertEqual(request.headers["x-vercel-blob-access"], "private")
            return httpx.Response(412)

        with patch.dict(os.environ, {"BLOB_READ_WRITE_TOKEN": "vercel_blob_rw_test_example"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                store = ReviewStore(client)
                data, etag = await store.read()
                with self.assertRaises(Conflict):
                    await store.write(data, etag=etag)
