"""Phase 6 Task 4 clustering permutation and multi-site ranking stability stress tests."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.schema_freeze import verify_frozen_api_contract
from backend.stress_test import (
    format_stress_markdown,
    run_clustering_stress_test,
    run_ranking_stability_stress_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class Phase6StressStabilityTests(unittest.TestCase):
    def test_dbscan_clustering_permutation_invariance_and_flood_immunity(self) -> None:
        metrics = run_clustering_stress_test(alert_count=180)
        self.assertEqual(metrics.alert_count, 180)
        self.assertTrue(metrics.permutation_invariant)
        self.assertTrue(metrics.duplicate_flood_isolated)
        self.assertGreaterEqual(metrics.singleton_count, 15)
        self.assertLess(metrics.duration_ms, 5000.0)

        with self.assertRaises(ValueError):
            run_clustering_stress_test(alert_count=10)

    def test_extended_site_ranking_determinism_preserves_primary_five(self) -> None:
        report = run_ranking_stability_stress_test(site_count=16, alert_count=180)
        self.assertTrue(report.five_cases_passed_first)
        self.assertTrue(report.ranked_order_deterministic)
        self.assertTrue(report.primary_five_preserved)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.extra_sites_ingested, 16)
        self.assertGreaterEqual(report.total_cases_after_expansion, 23)
        self.assertGreaterEqual(report.queue_counts["ranked"], 12)
        self.assertGreaterEqual(report.queue_counts["needs_clearer_imagery"], 6)
        self.assertGreaterEqual(report.queue_counts["open_review"], 5)

        markdown = format_stress_markdown(report)
        self.assertIn("Five-case pre-gate:** PASS", markdown)
        self.assertIn("DBSCAN permutation invariant:** True", markdown)

    def test_stress_endpoint_frozen_contract_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            app = create_app(
                db_path=tmp_path / "stress.sqlite3",
                imagery_dir=tmp_path / "imagery",
            )
            verify_frozen_api_contract(app)
            client = TestClient(app)
            resp = client.get("/api/pipeline/stress-report", params={"sites": 8, "alerts": 60})
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertTrue(payload["all_passed"])
            self.assertEqual(payload["extra_sites_ingested"], 8)

        proc = subprocess.run(
            [sys.executable, "-m", "scripts.run_stress_suite", "--sites", "12", "--alerts", "120"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_json = json.loads(proc.stdout)
        self.assertTrue(cli_json["all_passed"])
        self.assertEqual(cli_json["extra_sites_ingested"], 12)


if __name__ == "__main__":
    unittest.main()
