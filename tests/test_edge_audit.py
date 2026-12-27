import unittest

import numpy as np

from imagery.edge_audit import evaluate, handoff_metrics, scenarios


class EdgeAuditTests(unittest.TestCase):
    def setUp(self):
        self.clear = np.ones((10, 10), dtype=bool)
        self.none = ~self.clear

    def test_missing_and_cloudy_are_distinct(self):
        x = self.clear
        cases = scenarios(x, x, x, x, x, 100)["simulated"]
        self.assertIsNone(cases["missing_c"]["metrics"]["coverage_followup"])
        self.assertEqual(cases["opaque_c"]["metrics"]["coverage_followup"], 0)
        exported = handoff_metrics(cases["opaque_c"]["metrics"])
        self.assertEqual(exported["persistent"], 0)
        self.assertIsNone(exported["persistence"])
        self.assertEqual(cases["empty_initial"]["hectares"], 0)
        self.assertIsNone(cases["unknown_scale"]["hectares"])
        self.assertEqual(cases["unknown_scale"]["metrics"]["persistent"], 100)

    def test_every_visible_count_around_the_gate(self):
        x = self.clear
        for count in range(101):
            c = (np.arange(100) < count).reshape(x.shape)
            with self.subTest(count=count):
                result = evaluate(x, x, c, x, ~c, 100)["metrics"]
                self.assertEqual(result["state"], "eligible" if count >= 70 else "needs_clearer_imagery")
                self.assertEqual(result["visible"], count)
                self.assertEqual(result["persistence"], 0 if count else None)

    def test_low_ab_coverage_with_no_candidates_stays_on_hold(self):
        x = self.clear
        for count in (0, 69, 70, 100):
            a = (np.arange(100) < count).reshape(x.shape)
            results = scenarios(a, x, x, self.none, x, None)
            metrics = results["observed"]["metrics"]
            self.assertEqual(metrics["state"], "open_review" if count >= 70 else "needs_clearer_imagery")
            self.assertIsNone(metrics["persistence"])

    def test_visible_denominator_excludes_new_flags(self):
        x = self.clear
        initial = self.none.copy()
        initial[0] = True
        followup = x.copy()
        followup[0, :3] = False
        later = x.copy()
        later[0, 3:5] = False
        result = evaluate(x, x, followup, initial, later, 100)
        self.assertEqual(result["metrics"]["persistence"], 5 / 7)
        self.assertEqual(result["hectares"], 0.1)

    def test_invalid_inputs_do_not_produce_estimates(self):
        x = self.clear
        for bad in (x.astype("uint8"), x[:2], x.reshape(-1)):
            with self.assertRaises(ValueError):
                evaluate(x, x, bad, x, x, 100)
