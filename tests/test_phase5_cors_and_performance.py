"""Phase 5 Task 2 API CORS, CPU-only latency, and memory footprint tests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.diagnostics import measure_api_cpu_and_memory, parse_allowed_origins
from backend.schema_freeze import verify_frozen_api_contract


class Phase5CorsAndPerformanceTests(unittest.TestCase):
    def test_cors_preflight_and_origin_configuration(self) -> None:
        self.assertEqual(parse_allowed_origins(""), ["*"])
        self.assertEqual(
            parse_allowed_origins("https://demeter.example.org, http://localhost:5173"),
            ["https://demeter.example.org", "http://localhost:5173"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            wildcard_client = TestClient(
                create_app(db_path=tmp_path / "w.sqlite3", imagery_dir=tmp_path / "img1")
            )
            for path, method in (
                ("/api/cases", "GET"),
                ("/api/cases/BR051", "GET"),
                ("/api/cases/BR051/decision", "POST"),
                ("/api/cases/BR051/export", "GET"),
            ):
                preflight = wildcard_client.options(
                    path,
                    headers={
                        "Origin": "https://frontend-preview.example.com",
                        "Access-Control-Request-Method": method,
                    },
                )
                self.assertEqual(preflight.status_code, 200, path)
                self.assertEqual(preflight.headers.get("access-control-allow-origin"), "*")

            with mock.patch.dict(
                os.environ,
                {"DEMETER_ALLOWED_ORIGINS": "https://demeter-forest-guard.vercel.app"},
            ):
                restricted_app = create_app(
                    db_path=tmp_path / "r.sqlite3",
                    imagery_dir=tmp_path / "img2",
                )
                restricted_client = TestClient(restricted_app)
                allowed = restricted_client.get(
                    "/api/cases",
                    headers={"Origin": "https://demeter-forest-guard.vercel.app"},
                )
                self.assertEqual(allowed.status_code, 200)
                self.assertEqual(
                    allowed.headers.get("access-control-allow-origin"),
                    "https://demeter-forest-guard.vercel.app",
                )
                disallowed = restricted_client.get(
                    "/api/cases",
                    headers={"Origin": "https://untrusted.example.net"},
                )
                self.assertNotEqual(
                    disallowed.headers.get("access-control-allow-origin"),
                    "https://untrusted.example.net",
                )

    def test_cpu_latency_and_memory_footprint_stay_within_budget(self) -> None:
        report = measure_api_cpu_and_memory(
            iterations=10,
            latency_budget_ms=250.0,
            memory_budget_mb=128.0,
        )
        self.assertTrue(report.within_latency_budget, report.endpoints)
        self.assertTrue(report.within_memory_budget, report.peak_traced_mb)
        self.assertTrue(report.all_passed)
        self.assertGreaterEqual(report.total_cases, 7)
        self.assertGreater(report.db_size_bytes, 0)
        self.assertEqual(len(report.endpoints), 6)

    def test_runtime_diagnostics_endpoint_and_frozen_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            app = create_app(db_path=tmp_path / "diag.sqlite3", imagery_dir=tmp_path / "img")
            verify_frozen_api_contract(app)
            client = TestClient(app)
            resp = client.get("/api/meta/diagnostics")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "ok")
            self.assertGreaterEqual(body["total_cases"], 7)
            self.assertEqual(body["queue_counts"]["ranked"], 4)
            self.assertEqual(body["queue_counts"]["needs_clearer_imagery"], 2)
            self.assertEqual(body["queue_counts"]["open_review"], 1)


if __name__ == "__main__":
    unittest.main()
