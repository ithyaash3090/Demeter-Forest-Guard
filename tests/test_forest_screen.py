import unittest

import numpy as np


class ForestTests(unittest.TestCase):
    def test_first_failed_rule_is_counted_once(self):
        from scripts.forest_audit import exclusions

        reference = np.array([True, True, True, False])
        forest = np.array([False, False, True, False])
        rules = {"first": np.array([False, True, True, False]), "second": forest}
        self.assertEqual(
            exclusions(reference, forest, rules),
            {"excluded_first": 1, "excluded_second": 1},
        )
        with self.assertRaisesRegex(ValueError, "Baseline rules"):
            exclusions(reference, ~forest, rules)

    def test_reference_accounting_uses_disjoint_stages(self):
        from scripts.forest_audit import breakdown

        pixels = np.arange(7)
        counts = breakdown(
            pixels < 6, pixels != 0, pixels != 1, pixels == 2, pixels == 3, pixels == 4
        )
        total = counts.pop("mapped")
        self.assertEqual(total, 6)
        self.assertEqual(sum(counts.values()), total)
        self.assertEqual(set(counts.values()), {1})
