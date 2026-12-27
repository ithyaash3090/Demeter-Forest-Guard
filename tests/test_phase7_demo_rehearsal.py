"""Phase 7 Task 2 deterministic demo DB reset and live stability tests."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.db import get_connection
from backend.rehearsal import reset_demo_database, run_rehearsal_stability_probe
from backend.schema_freeze import verify_frozen_api_contract

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase7DemoRehearsalTests(unittest.TestCase):
    def test_deterministic_reset_parity_dist_guard_and_trigger_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_a = tmp_path / "demo_a.sqlite3"
            db_b = tmp_path / "demo_b.sqlite3"
            imagery_dir = tmp_path / "imagery"

            dist_dir = tmp_path / "dist"
            dist_dir.mkdir()
            with self.assertRaises(ValueError):
                reset_demo_database(dist_dir / "bad.sqlite3", dist_dir=dist_dir)

            first = reset_demo_database(db_a, imagery_dir=imagery_dir, dist_dir=dist_dir)
            second = reset_demo_database(db_b, imagery_dir=imagery_dir, dist_dir=dist_dir)
            self.assertTrue(first["five_case_ready"])
            self.assertEqual(first["seed_digest_sha256"], second["seed_digest_sha256"])
            self.assertGreaterEqual(first["total_cases"], 7)

            with get_connection(db_a) as conn:
                for sql in (
                    "UPDATE rehearsal_resets SET five_case_ready = 0",
                    "DELETE FROM rehearsal_resets",
                ):
                    with self.assertRaises(sqlite3.DatabaseError):
                        conn.execute(sql)

    def test_rehearsal_stability_probe_and_endpoint_contract(self) -> None:
        report = run_rehearsal_stability_probe(rounds=2)
        self.assertTrue(report.all_passed, report)
        self.assertTrue(report.deterministic_reset_verified)
        self.assertTrue(report.reset_after_rehearsal_clean)
        self.assertEqual(report.failed_requests, 0)
        self.assertEqual(len(report.walkthrough_cases), 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            app = create_app(db_path=tmp_path / "api_reh.sqlite3", imagery_dir=tmp_path / "imagery")
            verify_frozen_api_contract(app)
            client = TestClient(app)
            resp = client.get("/api/pipeline/rehearsal-readiness", params={"rounds": 1})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["all_passed"])
            self.assertEqual(body["seed_digest_sha256"], report.seed_digest_sha256)

    def test_reset_demo_cli_executes_stability_and_reset_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cli_demo.sqlite3"
            reset_proc = subprocess.run(
                [sys.executable, "-m", "scripts.reset_demo_db", "--db-path", str(db_path)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(reset_proc.returncode, 0, reset_proc.stderr)
            reset_payload = json.loads(reset_proc.stdout)
            self.assertTrue(reset_payload["five_case_ready"])

            soak_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.reset_demo_db",
                    "--verify-stability",
                    "--rounds",
                    "2",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(soak_proc.returncode, 0, soak_proc.stderr)
            soak_payload = json.loads(soak_proc.stdout)
            self.assertTrue(soak_payload["all_passed"])
            self.assertEqual(soak_payload["seed_digest_sha256"], reset_payload["seed_digest_sha256"])


if __name__ == "__main__":
    unittest.main()
