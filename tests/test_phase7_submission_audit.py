"""Phase 7 Task 3 submission compliance, URL, Markdown link, and metadata tests."""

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
from backend.submission_audit import (
    CATEGORY,
    PROBLEM_ID,
    TEAM_LEAD,
    TEAM_NAME,
    run_submission_audit,
    validate_http_url,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase7SubmissionAuditTests(unittest.TestCase):
    def test_url_validator_and_full_submission_audit(self) -> None:
        self.assertTrue(validate_http_url("https://github.com/ithyaash3090/Demeter-Forest-Guard"))
        self.assertFalse(validate_http_url("not-a-url"))
        self.assertFalse(validate_http_url("ftp://example.com/file"))

        report = run_submission_audit()
        self.assertEqual(report.team_name, TEAM_NAME)
        self.assertEqual(report.problem_id, PROBLEM_ID)
        self.assertEqual(report.category, CATEGORY)
        self.assertEqual(report.team_lead, TEAM_LEAD)
        self.assertTrue(report.all_passed, report)
        self.assertEqual(report.failed_checks, 0)
        self.assertEqual(report.broken_links, [])
        self.assertGreaterEqual(report.relative_links_checked, 10)

    def test_submission_audit_endpoint_contract_and_immutability_triggers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "submission.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            verify_frozen_api_contract(app)
            client = TestClient(app)

            resp = client.get("/api/pipeline/submission-audit")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["all_passed"])
            self.assertEqual(body["problem_id"], "HLT-EI-13")

            with get_connection(db_path) as conn:
                rows = conn.execute("SELECT COUNT(*) FROM submission_audits").fetchone()[0]
                self.assertGreaterEqual(rows, 1)
                for sql in (
                    "UPDATE submission_audits SET all_passed = 0",
                    "DELETE FROM submission_audits",
                ):
                    with self.assertRaises(sqlite3.DatabaseError):
                        conn.execute(sql)

    def test_audit_submission_cli_executes_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.audit_submission"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["all_passed"])
        self.assertEqual(payload["team_name"], "Team Texperts")
        self.assertEqual(payload["problem_id"], "HLT-EI-13")


if __name__ == "__main__":
    unittest.main()
