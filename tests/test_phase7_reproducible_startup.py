"""Phase 7 Task 1 tests for dependency locks, reproducible startup, and code hygiene."""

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
from backend.hygiene import (
    check_dependency_lock,
    run_reproducible_startup_check,
    satisfies_specifier,
    scan_backend_ast_hygiene,
)
from backend.schema_freeze import verify_frozen_api_contract

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase7ReproducibleStartupTests(unittest.TestCase):
    def test_dependency_lock_bounds_and_version_matching(self) -> None:
        self.assertTrue(satisfies_specifier("0.143.0", ">=0.115.0,<1.0.0"))
        self.assertFalse(satisfies_specifier("1.0.0", ">=0.115.0,<1.0.0"))
        self.assertTrue(satisfies_specifier("12.2.0", ">=11.0.0,<14.0.0"))

        statuses, all_locked, all_within_bounds = check_dependency_lock()
        self.assertTrue(all_locked, statuses)
        self.assertTrue(all_within_bounds, statuses)
        self.assertEqual(
            {s.package.lower() for s in statuses},
            {"fastapi", "uvicorn", "pydantic", "httpx", "pillow"},
        )

    def test_backend_ast_hygiene_and_boot_audit_immutability_triggers(self) -> None:
        clean, warnings = scan_backend_ast_hygiene()
        self.assertTrue(clean, warnings)
        self.assertEqual(warnings, [])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            db_path = tmp_path / "boot.sqlite3"
            app = create_app(db_path=db_path, imagery_dir=tmp_path / "imagery")
            verify_frozen_api_contract(app)
            client = TestClient(app)

            resp = client.get("/api/pipeline/startup-audit")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["all_passed"])
            self.assertTrue(body["dependencies_locked"])
            self.assertTrue(body["schema_triggers_verified"])
            self.assertTrue(body["backend_ast_clean"])
            self.assertGreaterEqual(body["seeded_case_count"], 7)

            with get_connection(db_path) as conn:
                rows = conn.execute("SELECT COUNT(*) FROM runtime_boot_audits").fetchone()[0]
                self.assertGreaterEqual(rows, 1)
                for sql in (
                    "UPDATE runtime_boot_audits SET verified_clean = 0",
                    "DELETE FROM runtime_boot_audits",
                ):
                    with self.assertRaises(sqlite3.DatabaseError):
                        conn.execute(sql)

    def test_reproducible_startup_helper_and_cli(self) -> None:
        report = run_reproducible_startup_check()
        self.assertTrue(report.all_passed, report)
        self.assertLess(report.cold_boot_ms, 10000.0)

        proc = subprocess.run(
            [sys.executable, "-m", "scripts.verify_reproducible_startup"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_json = json.loads(proc.stdout)
        self.assertTrue(cli_json["all_passed"])
        self.assertTrue(cli_json["dependencies_locked"])


if __name__ == "__main__":
    unittest.main()
