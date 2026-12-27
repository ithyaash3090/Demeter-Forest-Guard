"""Regression checks for the optional signed RGB scorer."""

import unittest
from importlib.util import find_spec

from ml.rgb_diff import compute_rgb_diff

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
SIGNED = "rgb_signed_5x5"


def grid(pixel=BLACK):
    return [[pixel] * 7 for _ in range(7)]


class SignedRGBTests(unittest.TestCase):
    def test_uniform_change_including_edges(self):
        result = compute_rgb_diff(grid(), grid(WHITE), scorer=SIGNED)
        self.assertEqual(result.score_map, grid(1.0))
        self.assertEqual(result.changed_pixel_count, 49)
        self.assertEqual(result.provenance.model_name, SIGNED)
        self.assertFalse(result.confidence_available)

    def test_opposite_changes_cancel(self):
        result = compute_rgb_diff([[BLACK, WHITE]], [[WHITE, BLACK]], scorer=SIGNED)
        self.assertEqual(result.score_map, [[0, 0]])

    def test_invalid_centres_and_neighbours(self):
        valid = grid(False)
        valid[0][0] = True
        after = grid()
        after[0][0] = WHITE
        result = compute_rgb_diff(grid(), after, scorer=SIGNED, valid_mask=valid,
                                  decision_threshold=0)
        self.assertEqual(result.score_map[0][0], 1)
        self.assertEqual(result.score_map[0][1], 0)
        self.assertEqual(result.changed_pixel_count, 1)
        empty = compute_rgb_diff(grid(), grid(WHITE), scorer=SIGNED, valid_mask=grid(False))
        self.assertEqual(empty.score_map, grid(0))
        self.assertIsNone(empty.changed_fraction)

    def test_isolated_noise_and_default_baseline(self):
        after = grid()
        after[3][3] = WHITE
        plain = compute_rgb_diff(grid(), after)
        self.assertEqual(plain.model_name, "rgb_diff_baseline")
        self.assertEqual(plain.changed_pixel_count, 1)
        result = compute_rgb_diff(grid(), after, scorer=SIGNED)
        self.assertEqual(result.score_map[3][3], 1 / 25)
        self.assertEqual(result.score_map[0][0], 0)
        self.assertEqual(result.changed_pixel_count, 0)

    def test_thin_clearing_attenuated(self):
        after = grid()
        for row in after:
            row[3] = WHITE
        result = compute_rgb_diff(grid(), after, scorer=SIGNED, decision_threshold=0.21)
        # The two clipped four-column windows each contain one white column.
        self.assertEqual(result.score_map[3], [0, 0.25, 0.2, 0.2, 0.2, 0.25, 0])
        self.assertEqual(result.changed_pixel_count, 14)

    @unittest.skipUnless(find_spec("numpy"), "NumPy needed for vectorized scoring")
    def test_array_parity(self):
        import numpy as np

        from ml.evaluation import rgb_pair_scores

        rng = np.random.default_rng(117)
        a, b = rng.integers(256, size=(2, 7, 9, 3), dtype=np.uint8)
        for valid in (rng.random((7, 9)) > 0.4, np.zeros((7, 9), dtype=bool)):
            for scorer in ("rgb_diff_baseline", SIGNED):
                reference = compute_rgb_diff(
                    a.tolist(), b.tolist(), scorer=scorer, valid_mask=valid.tolist()
                )
                fast = rgb_pair_scores(a, b, scorer=scorer, valid_mask=valid)
                np.testing.assert_allclose(
                    fast.reshape(valid.shape), reference.score_map, atol=5e-7, rtol=0
                )

    @unittest.skipUnless(find_spec("scipy"), "SciPy needed for validation regions")
    def test_sweep_inclusive_threshold_and_region_hits(self):
        import numpy as np

        from scripts.validate_signed_rgb import Sweep, small_regions

        target = np.array([[1, 0], [0, 1]])
        sweep = Sweep()
        sweep.add(np.array([0.2, 0.1999, 0.0, 0.3]), target, *small_regions(target))
        report = sweep.result()
        self.assertEqual(report["threshold"], 0.2)
        self.assertEqual(report["f1"], 1)
        self.assertEqual(report["small_regions"], 1)
        self.assertEqual(report["small_region_recall"], 1)
