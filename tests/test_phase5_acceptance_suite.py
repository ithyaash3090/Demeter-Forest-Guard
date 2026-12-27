"""Phase 5 Task 4 automated acceptance suite tests for clustering, gating, scoring, and exports."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from backend.acceptance import format_acceptance_markdown, run_acceptance_suite
from backend.schema_freeze import API_CONTRACT_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase5AcceptanceSuiteTests(unittest.TestCase):
    def test_automated_acceptance_suite_passes_all_categories(self) -> None:
        report = run_acceptance_suite()
        self.assertEqual(report.contract_version, API_CONTRACT_VERSION)
        self.assertEqual(report.total_checks, 5)
        self.assertEqual(report.passed_checks, 5)
        self.assertEqual(report.failed_checks, 0)
        self.assertTrue(report.all_passed, report)
        self.assertEqual(
            [check.category for check in report.checks],
            ["clustering", "gating", "scoring", "validation", "exports"],
        )
        for check in report.checks:
            self.assertTrue(check.passed, check)

    def test_markdown_summary_and_cli_execution(self) -> None:
        report = run_acceptance_suite()
        markdown = format_acceptance_markdown(report)
        self.assertIn("ACC-CLUSTER-01", markdown)
        self.assertIn("ACC-GATE-02", markdown)
        self.assertIn("ACC-SCORE-03", markdown)
        self.assertIn("ACC-VALID-04", markdown)
        self.assertIn("ACC-EXPORT-05", markdown)
        self.assertIn("5/5 checks passed", markdown)

        proc_json = subprocess.run(
            [sys.executable, "-m", "backend.acceptance", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
        parsed = json.loads(proc_json.stdout)
        self.assertTrue(parsed["all_passed"])
        self.assertEqual(parsed["passed_checks"], 5)

        proc_md = subprocess.run(
            [sys.executable, "-m", "backend.acceptance", "--markdown"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_md.returncode, 0, proc_md.stderr)
        self.assertIn("Phase 5 Acceptance Suite", proc_md.stdout)


if __name__ == "__main__":
    unittest.main()
