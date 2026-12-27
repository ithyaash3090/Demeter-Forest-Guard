import io
import json
from contextlib import redirect_stdout
import tempfile
import unittest
from pathlib import Path

from privacy.report import publish, reduce_report, render_html


class PrivacyReportTests(unittest.TestCase):
    def setUp(self):
        self.source = {
            "case": {
                "case_id": "BR041", "queue_state": "ranked", "priority_score": 87,
                "latitude": -9.559576, "longitude": -54.7002386,
                "frames": [{"stac_id": "secret"}], "metrics": {"persistence": 0},
            },
            "decision_history": [
                {"reviewer": name, "case_id": "BR041", "reason": "<script>secret</script>",
                 "notes": "confidential", "action": "monitor"}
                for name in ("Alice", "Bob", "Alice")
            ],
            "future_metadata": {"nested": "secret"},
        }

    def test_public_output_uses_only_known_values(self):
        result = reduce_report(self.source)
        self.assertEqual(result["persistence_percent"], 0)
        self.assertIsNone(result["coverage_ab_percent"])
        self.assertEqual([d["reviewer"] for d in result["decisions"]],
                         ["Reviewer 01", "Reviewer 02", "Reviewer 01"])
        for output in (json.dumps(result), render_html(result)):
            for sensitive in ("BR041", "Alice", "Bob", "secret", "confidential", "-9.5", "-54.7"):
                self.assertNotIn(sensitive, output)

    def test_regional_precision_and_no_priority_for_holds(self):
        self.source["case"]["queue_state"] = "needs_clearer_imagery"
        result = reduce_report(self.source, "regional")
        self.assertEqual(result["approximate_degrees"], [-9.6, -54.7])
        self.assertIsNone(result["priority_out_of_100"])

    def test_bad_fields_are_rejected(self):
        for value in ("Alice", True, 101, float("nan")):
            self.source["case"]["priority_score"] = value
            with self.assertRaises(ValueError):
                reduce_report(self.source)

    def test_never_overwrites_original_or_previous_output(self):
        with tempfile.TemporaryDirectory() as folder:
            original = Path(folder) / "handover.json"
            output = Path(folder) / "public"
            original.write_text(json.dumps(self.source), encoding="utf-8")
            # Redirected Windows CLI output can use CP1252 even for UTF-8 reports.
            with io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as console:
                with redirect_stdout(console):
                    publish(original, output)
                console.seek(0)
                self.assertIn("Created public summary", console.read())
            self.assertTrue((output / "summary.html").is_file())
            self.assertTrue((output / "summary.json").is_file())
            with self.assertRaises(FileExistsError):
                publish(original, output)
            self.assertEqual(json.loads(original.read_text(encoding="utf-8")), self.source)
