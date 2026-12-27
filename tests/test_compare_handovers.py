import json
import unittest

from scripts.compare_handovers import compare


def snapshot(*ids):
    return {
        "case": {"case_id": "BR041", "priority_score": None},
        "decision_history": [{"case_id": "BR041", "decision_id": i, "notes": "private"}
                             for i in ids],
    }


class ComparisonTests(unittest.TestCase):
    def test_append_and_zero_priority(self):
        later = snapshot(1, 2)
        later["case"]["priority_score"] = 0
        result = compare(snapshot(1), later)
        self.assertTrue(result["history_preserved"])
        self.assertEqual(result["added_decisions"], [2])
        self.assertEqual(result["evidence_changes"]["priority_score"], [None, 0])

    def test_edit_and_removal_hide_notes(self):
        later = snapshot(1)
        later["decision_history"][0]["notes"] = "changed private text"
        result = compare(snapshot(1, 2), later)
        self.assertFalse(result["history_preserved"])
        self.assertEqual(result["removed_decisions"], [2])
        self.assertEqual(result["modified_decision_fields"], {1: ["notes"]})
        self.assertNotIn("private", json.dumps(result))

    def test_reorder(self):
        self.assertFalse(compare(snapshot(1, 2), snapshot(2, 1))["history_preserved"])

    def test_invalid_inputs(self):
        other = snapshot()
        other["case"]["case_id"] = "BR012"
        for bad in (other, snapshot(1, 1), {}, None):
            with self.assertRaises(ValueError):
                compare(snapshot(), bad)
