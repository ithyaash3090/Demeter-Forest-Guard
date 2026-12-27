import unittest

import numpy as np

from imagery.reference import check_masks


class ReferenceTests(unittest.TestCase):
    def test_cloudy_followup_with_no_historical_loss(self):
        mask = np.array([[1, 1, 0, 255]])
        result = check_masks(mask, np.full_like(mask, 255), np.zeros_like(mask))
        self.assertEqual(result["state"], "needs_clearer_imagery")
        self.assertIsNone(result["persistence"])
        self.assertEqual(result["historical_overlap"]["prior_loss_pixels"], 0)
        self.assertIsNone(check_masks(mask, mask)["historical_overlap"])

    def test_visibility_cutoff_and_partial_reference(self):
        ab = np.ones((10, 10), dtype="uint8")
        history = np.full_like(ab, 255)
        history[0] = 24
        for n, expected in [(69, "needs_clearer_imagery"), (70, "eligible")]:
            ac = ab.copy()
            ac.flat[n:] = 255
            summary = check_masks(ab, ac, history)
            self.assertEqual(summary["state"], expected)
            self.assertEqual(summary["persistence"], 1)
            self.assertEqual(summary["historical_overlap"]["prior_loss_pixels"], 10)

    def test_empty_and_invalid(self):
        mask = np.zeros((2, 2), dtype=int)
        self.assertEqual(check_masks(mask, mask)["state"], "open_review")
        for history in (mask + 25, mask[:1]):
            with self.assertRaises(ValueError):
                check_masks(mask, mask, history)
