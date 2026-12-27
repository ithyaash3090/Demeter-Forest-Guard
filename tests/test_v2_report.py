"""Audit the public aggregate evidence without access to model weights."""

import json
import unittest
from pathlib import Path

from ml.audit_v2 import audit


class CandidateEvidenceTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "ml/forest_change_v2.json"
        self.report = json.loads(path.read_bytes())

    def test_report_and_release_decision(self):
        audit(self.report)
        m = self.report["models"]["v2"]["pooled"]["pixels"]
        self.assertLess(m["f1"], self.report["v1_frozen"]["f1"])
        self.assertLess(m["recall"], self.report["v1_frozen"]["recall"])
        self.assertGreater(m["precision"], self.report["v1_frozen"]["precision"])

    def test_inconsistent_accuracy(self):
        self.report["models"]["v2"]["pooled"]["accuracy"] = 1.0
        with self.assertRaisesRegex(ValueError, "accuracy"):
            audit(self.report)

    def test_patch_count_mismatch(self):
        self.report["models"]["v2"]["groups"]["group_01"]["patches"][
            "small_missed"
        ] += 1
        with self.assertRaisesRegex(ValueError, "patches"):
            audit(self.report)

    def test_false_claim_of_cpu_parity(self):
        self.report["cpu"].update(mask_disagreements=0, pairs_with_differences=0)
        with self.assertRaisesRegex(ValueError, "parity"):
            audit(self.report)
