"""Phase 7 Task 4 final release sign-off, 7-phase ROADMAP tally, and gate tests."""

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
from backend.schema_freeze import verify_frozen_api_contract
from backend.signoff import (
    count_completed_lead_phases,
    format_signoff_markdown,
    run_final_release_signoff,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase7FinalSignoffTests(unittest.TestCase):
    def test_lead_completed_all_seven_phases_and_full_signoff_passes(self) -> None:
        self.assertEqual(count_completed_lead_phases(), 7)

        report = run_final_release_signoff(release_tag="v1.0.0", quick=False)
        self.assertEqual(report.release_tag, "v1.0.0")
        self.assertEqual(report.phases_completed_for_lead, 7)
        self.assertEqual(report.planned_tasks_per_member, 28)
        self.assertGreaterEqual(report.trigger_count, 18)
        self.assertEqual(report.total_gates, 9)
        self.assertEqual(report.passed_gates, 9)
        self.assertEqual(report.failed_gates, 0)
        self.assertTrue(report.all_signed_off, report)

        md = format_signoff_markdown(report)
        self.assertIn("7/7 (28/28 tasks)", md)
        self.assertIn("REL-CONTRACT-01", md)
        self.assertIn("REL-REHEARSAL-09", md)

    def test_release_signoff_endpoint_and_immutability_triggers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "signoff.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            verify_frozen_api_contract(app)
            client = TestClient(app)

            resp = client.get("/api/pipeline/release-signoff", params={"release_tag": "v1.0.0"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["all_signed_off"])
            self.assertEqual(body["phases_completed_for_lead"], 7)

            with get_connection(db_path) as conn:
                rows = conn.execute("SELECT COUNT(*) FROM release_signoffs").fetchone()[0]
                self.assertEqual(rows, 1)
                for sql in (
                    "UPDATE release_signoffs SET signed_off = 0",
                    "DELETE FROM release_signoffs",
                ):
                    with self.assertRaises(sqlite3.DatabaseError):
                        conn.execute(sql)

    def test_verify_final_signoff_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.verify_final_signoff"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["all_signed_off"])
        self.assertEqual(payload["passed_gates"], 9)
        self.assertEqual(payload["phases_completed_for_lead"], 7)


if __name__ == "__main__":
    unittest.main()
