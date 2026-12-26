"""Unit tests for the RGB difference baseline change detector."""

import unittest

from ml.rgb_diff import compute_rgb_diff


class RGBDiffBaselineTests(unittest.TestCase):
    def test_identical_images_produce_zero_raw_change_score(self) -> None:
        img = [
            [(34, 139, 34), (40, 120, 40)],
            [(50, 110, 50), (30, 130, 30)],
        ]
        result = compute_rgb_diff(img, img, decision_threshold=0.5)
        self.assertEqual(result.model_name, "rgb_diff_baseline")
        self.assertEqual(result.score_type, "raw_change_score")
        self.assertFalse(result.confidence_available)
        self.assertEqual(result.raw_change_score, 0.0)
        self.assertEqual(result.max_change_score, 0.0)
        self.assertEqual(result.changed_pixel_count, 0)
        self.assertEqual(result.valid_pixel_count, 4)
        self.assertEqual(result.changed_fraction, 0.0)
        self.assertEqual(result.binary_mask, [[False, False], [False, False]])

    def test_opposite_corners_give_full_change_score(self) -> None:
        before = [[(0, 0, 0)]]
        after = [[(255, 255, 255)]]
        result = compute_rgb_diff(before, after, decision_threshold=0.5)
        self.assertAlmostEqual(result.raw_change_score, 1.0, places=6)
        self.assertAlmostEqual(result.max_change_score, 1.0, places=6)
        self.assertEqual(result.changed_pixel_count, 1)
        self.assertEqual(result.changed_fraction, 1.0)
        self.assertEqual(result.binary_mask, [[True]])

    def test_valid_mask_excludes_cloudy_pixels_from_summary(self) -> None:
        before = [[(0, 0, 0), (0, 0, 0)]]
        after = [[(0, 0, 0), (255, 255, 255)]]
        valid_mask = [[True, False]]
        result = compute_rgb_diff(
            before, after, decision_threshold=0.5, valid_mask=valid_mask
        )
        self.assertEqual(result.valid_pixel_count, 1)
        self.assertEqual(result.changed_pixel_count, 0)
        self.assertEqual(result.raw_change_score, 0.0)
        self.assertEqual(result.max_change_score, 0.0)
        self.assertEqual(result.changed_fraction, 0.0)
        self.assertEqual(result.binary_mask, [[False, False]])

    def test_all_invalid_pixels_leave_changed_fraction_none(self) -> None:
        before = [[(0, 0, 0)]]
        after = [[(255, 255, 255)]]
        result = compute_rgb_diff(before, after, valid_mask=[[False]])
        self.assertEqual(result.valid_pixel_count, 0)
        self.assertIsNone(result.changed_fraction)
        self.assertEqual(result.raw_change_score, 0.0)

    def test_mismatched_dimensions_raise_value_error(self) -> None:
        before = [[(0, 0, 0), (0, 0, 0)]]
        after = [[(0, 0, 0)]]
        with self.assertRaises(ValueError):
            compute_rgb_diff(before, after)

    def test_invalid_threshold_raises_value_error(self) -> None:
        img = [[(0, 0, 0)]]
        with self.assertRaises(ValueError):
            compute_rgb_diff(img, img, decision_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
