"""Phase 6 Task 2 clean-DB independent regression tests across all API routes."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.qa_fixtures import build_independent_ingest_fixtures
from backend.qa_runner import format_qa_markdown, run_clean_db_route_regression
from backend.schema_freeze import FROZEN_API_ROUTES, verify_frozen_api_contract

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase6IndependentQaTests(unittest.TestCase):
    def test_clean_empty_and_seeded_db_regression_cover_all_routes(self) -> None:
        clean_report = run_clean_db_route_regression(seed_defaults=False)
        self.assertTrue(clean_report.all_passed, clean_report)
        self.assertEqual(clean_report.route_coverage_pct, 100.0)
        self.assertEqual(clean_report.covered_routes, len(FROZEN_API_ROUTES))
        self.assertEqual(clean_report.failed_checks, 0)

        seeded_report = run_clean_db_route_regression(seed_defaults=True)
        self.assertTrue(seeded_report.all_passed, seeded_report)
        self.assertEqual(seeded_report.route_coverage_pct, 100.0)
        self.assertEqual(seeded_report.failed_checks, 0)

        markdown = format_qa_markdown(clean_report)
        self.assertIn("100.0%", markdown)
        self.assertIn("/api/cases/ingest", markdown)
        self.assertIn("/api/cases/{case_id}/ledger", markdown)

    def test_independent_fixtures_differ_from_seeded_cases_and_pass_qa_endpoint(self) -> None:
        fixture_ids = {item["case_id"] for item in build_independent_ingest_fixtures()}
        self.assertEqual(
            fixture_ids,
            {"IND-ACRE-01", "IND-RO-HELD-02", "IND-AM-NOC-03", "IND-MT-EMPTY-04"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            app = create_app(
                db_path=tmp_path / "qa_api.sqlite3",
                imagery_dir=tmp_path / "imagery",
            )
            verify_frozen_api_contract(app)
            client = TestClient(app)
            qa_resp = client.get("/api/pipeline/qa-report")
            self.assertEqual(qa_resp.status_code, 200)
            body = qa_resp.json()
            self.assertTrue(body["all_passed"])
            self.assertEqual(body["route_coverage_pct"], 100.0)

    def test_independent_qa_cli_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.run_independent_qa", "--include-seeded"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["all_passed"])
        self.assertEqual(len(parsed["passes"]), 2)
        self.assertFalse(parsed["passes"][0]["seed_defaults"])
        self.assertTrue(parsed["passes"][1]["seed_defaults"])


if __name__ == "__main__":
    unittest.main()
