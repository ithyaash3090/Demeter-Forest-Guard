"""Unit tests for Phase 2 Task 2 A∩B coverage, A∩C persistence, and <70% hold gate."""

import unittest

from PIL import Image, ImageDraw

from backend.evidence import evaluate_mask_images, evaluate_raw_counts


def _rect_mask(box: tuple[int, int, int, int] | None, size: tuple[int, int] = (32, 32)) -> Image.Image:
    mask = Image.new("1", size)
    if box is not None:
        ImageDraw.Draw(mask).rectangle(box, fill=255)
    return mask


class BackendEvidenceTests(unittest.TestCase):
    def test_mask_evaluation_matches_sim_clear_and_sim_cloud_counts(self) -> None:
        full = _rect_mask((0, 0, 31, 31))
        initial = _rect_mask((10, 10, 19, 19))  # 100 px
        later = _rect_mask((10, 10, 18, 18))  # 81 px

        clear_c = _rect_mask((0, 0, 18, 31))  # x=10..18 -> 90 of 100 visible
        clear_eval = evaluate_mask_images(full, full, clear_c, initial, later)
        self.assertEqual(clear_eval.flagged, 100)
        self.assertEqual(clear_eval.visible, 90)
        self.assertEqual(clear_eval.persistent, 81)
        self.assertAlmostEqual(clear_eval.coverage_ab or 0.0, 1.0)
        self.assertAlmostEqual(clear_eval.coverage_followup or 0.0, 0.90)
        self.assertAlmostEqual(clear_eval.persistence or 0.0, 0.90)
        self.assertEqual(clear_eval.queue_state, "ranked")

        cloudy_c = _rect_mask((0, 0, 15, 31))  # x=10..15 -> 60 of 100 visible
        cloudy_eval = evaluate_mask_images(full, full, cloudy_c, initial, later)
        self.assertEqual(cloudy_eval.visible, 60)
        self.assertEqual(cloudy_eval.persistent, 54)
        self.assertAlmostEqual(cloudy_eval.coverage_followup or 0.0, 0.60)
        self.assertAlmostEqual(cloudy_eval.persistence or 0.0, 0.90)
        self.assertEqual(cloudy_eval.queue_state, "needs_clearer_imagery")
        self.assertTrue(any("below 70%" in reason for reason in cloudy_eval.hold_reasons))

    def test_unrounded_70_percent_boundary(self) -> None:
        held = evaluate_raw_counts(
            total_pixels=1000,
            usable_ab_pixels=950,
            flagged=1000,
            visible=699,
            persistent=699,
        )
        self.assertEqual(held.queue_state, "needs_clearer_imagery")

        passed = evaluate_raw_counts(
            total_pixels=1000,
            usable_ab_pixels=700,
            flagged=1000,
            visible=700,
            persistent=500,
        )
        self.assertEqual(passed.queue_state, "ranked")

    def test_missing_followup_and_empty_initial_mask_states(self) -> None:
        missing_c = evaluate_raw_counts(
            total_pixels=1000,
            usable_ab_pixels=950,
            flagged=120,
            visible=120,
            persistent=100,
            has_followup=False,
        )
        self.assertEqual(missing_c.queue_state, "needs_clearer_imagery")
        self.assertIsNone(missing_c.coverage_followup)
        self.assertIsNone(missing_c.persistence)

        empty_mask = evaluate_raw_counts(
            total_pixels=1000,
            usable_ab_pixels=900,
            flagged=0,
            visible=None,
            persistent=None,
            has_followup=True,
        )
        self.assertEqual(empty_mask.queue_state, "open_review")
        self.assertEqual(empty_mask.imagery_state, "open_review")

    def test_rejects_impossible_pixel_counts(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_raw_counts(flagged=50, visible=60)
        with self.assertRaises(ValueError):
            evaluate_raw_counts(flagged=100, visible=80, persistent=90)


if __name__ == "__main__":
    unittest.main()
