"""Offline checks against real API exports from disposable demo databases."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from backend.app import create_app
from scripts.verify_handover import checked_reference, inspect_file, main


class VerifyHandoverTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.db = root / "reviews #1.sqlite3"
        self.file = root / "BR021.json"
        client = TestClient(create_app(db_path=self.db, imagery_dir=root / "imagery"))
        self.addCleanup(client.close)
        self.client = client
        self.reference = checked_reference()
        self.decision = {"action": "monitor", "reviewer": "Officer", "reason": "Review the grove"}
        for action in ("monitor", "dismiss"):
            response = client.post("/api/cases/BR021/decision", json={**self.decision, "action": action})
            self.assertEqual(response.status_code, 201)
        self.report = client.get("/api/cases/BR021/export").json()

    def check(self, report, db=None):
        self.file.write_text(json.dumps(report), encoding="utf-8")
        return inspect_file(self.file, self.reference, db)

    def test_five_cases_match_read_only_database(self):
        before = self.db.read_bytes()
        for site in ("BR051", "BR012", "BR021", "para_hotspot_xingu", "tumucumaque_pa"):
            with self.subTest(site=site):
                report = self.client.get(f"/api/cases/{site}/export").json()
                result = self.check(report, self.db)
                self.assertTrue(result["passed"], result)
                self.assertEqual(result["case_id"], site)
                self.assertEqual(result["decision_count"], 2 if site == "BR021" else 0)
        self.assertEqual(self.db.read_bytes(), before)

    def test_mixed_batch_reports_each_failure_without_echoing_notes(self):
        self.check(self.report)
        bad = self.file.with_name("edited.json")
        self.report["decision_history"][0]["notes"] = "private note"
        self.report["benchmark"]["models"][1]["recall"] = 0.999
        bad.write_text(json.dumps(self.report), encoding="utf-8")
        output = io.StringIO()
        with redirect_stdout(output):
            code = main([str(self.file), str(bad), "--db", str(self.db)])
        self.assertEqual(code, 1)
        self.assertNotIn("private note", output.getvalue())
        good, rejected = json.loads(output.getvalue())["files"]
        self.assertTrue(good["passed"])
        self.assertFalse(rejected["passed"])
        self.assertIn("history.order_or_content", rejected["errors"])
        self.assertIn("benchmark.siamese_unet_resnet34.recall", rejected["errors"])

    def test_distinguishes_stale_export_from_internal_inconsistency(self):
        self.client.post("/api/cases/BR021/decision", json=self.decision).raise_for_status()
        self.assertTrue(self.check(self.report)["passed"])
        errors = self.check(self.report, self.db)["errors"]
        self.assertIn("database.case.decisions", errors)
        self.assertIn("database.case.latest_decision", errors)
        missing = self.file.with_name("absent.sqlite3")
        self.assertIn("database.unavailable_or_invalid", self.check(self.report, missing)["errors"])
        self.assertFalse(missing.exists())

    def test_wrong_threshold_checkpoint_scope_and_duplicate_detector(self):
        reference = self.report["benchmark"]
        reference["models"].reverse()
        self.assertTrue(self.check(self.report)["passed"])
        model = reference["models"][0]
        model.update(decision_threshold=0.5, checkpoint_sha256=None, score_type="raw_change_score")
        reference["scope_limitation"] = ""
        errors = self.check(self.report)["errors"]
        for key in ("decision_threshold", "checkpoint_sha256", "score_type"):
            self.assertIn(f"benchmark.siamese_unet_resnet34.{key}", errors)
        self.assertIn("benchmark.scope_limitation", errors)
        reference["models"][1] = model
        self.assertIn("benchmark.detectors", self.check(self.report)["errors"])
        self.report["benchmark"] = None
        self.assertIn("benchmark.missing", self.check(self.report)["errors"])

    def test_impossible_evidence_queue_and_unavailable_confidence(self):
        case = self.report["case"]
        case.update(confidence_available=False, calibrated_confidence=0.95)
        case["frames"][1]["grid"]["transform"][2] += 10
        case["metrics"].update(visible=125, persistent=100, coverage_followup=0.7)
        errors = self.check(self.report)["errors"]
        self.assertIn("case.frame_grid", errors)
        self.assertIn("case.confidence_or_score", errors)
        self.assertIn("case.queue_or_priority", errors)
        self.assertIn("case.metrics.coverage_followup", errors)
        case["metrics"]["visible"] = 200
        self.assertIn("case.pixel_counts", self.check(self.report)["errors"])

    def test_rejects_cross_case_or_future_decisions_in_both_copies(self):
        for history in (self.report["decision_history"], self.report["case"]["decisions"]):
            history[0].update(case_id="BR051", evidence_version=999)
        self.assertIn("history.identity_or_evidence", self.check(self.report)["errors"])

    def test_rechecks_displayed_summaries_and_export_time(self):
        self.report["exported_at"] = "2000-01-01T00:00:00Z"
        self.report["case"]["dates_summary"]["distinct_alert_date_count"] = 1
        self.report["case"]["coverage_breakdown"]["persistence_pct"] = 99.9
        errors = self.check(self.report)["errors"]
        self.assertIn("case.dates_summary", errors)
        self.assertIn("case.coverage_breakdown", errors)
        self.assertIn("history.timestamp", errors)

    def test_duplicate_keys_nonfinite_numbers_and_missing_files(self):
        self.assertEqual(inspect_file(self.file, self.reference)["errors"], ["file.unreadable"])
        for text in ('{"extra":0,"extra":1,', '{"extra":NaN,', '{"extra":1e400,'):
            self.file.write_text(text + json.dumps(self.report)[1:], encoding="utf-8")
            self.assertEqual(inspect_file(self.file, self.reference)["errors"], ["file.invalid_json_or_schema"])
