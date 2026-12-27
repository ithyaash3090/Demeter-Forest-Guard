import unittest

import numpy as np

from imagery.forest_history import tile
from imagery.forest_stack import baseline


class ForestTests(unittest.TestCase):
    def test_masks_reject_water_clouds_prior_conversion_and_sparse_cover(self):
        ok = baseline(
            np.array([30, 100, 70, 80, 29, 80, 90, 255]),
            np.array([0, 22, 24, 0, 0, 0, 0, 0]),
            2023,
            np.array([0, 0, 0, 1, 0, 0, 0, 0], bool),
            np.array([0.55, 0.6, 0.7, 0.8, 0.9, 0.8, 0.45, 0.9]),
            np.array([4, 4, 4, 4, 4, 6, 4, 4]),
        )
        self.assertEqual(
            ok.tolist(), [True, False, True, False, False, False, False, False]
        )

    def test_hansen_tile(self):
        self.assertEqual(tile([-64, -9.8, -63, -9.2]), "00N_070W")
        with self.assertRaises(ValueError):
            tile([-61, -9, -59, -8])

    def test_separate_regions_and_validation_threshold(self):
        try:
            from ml.brazil_loss import choose, metrics, split
        except ModuleNotFoundError as e:
            self.skipTest(str(e))
        self.assertEqual(
            [split(g) for g in ["20LLQ", "21LYK", "21MXN"]],
            ["train", "validation", "test"],
        )
        with self.assertRaises(ValueError):
            choose(np.array([False]), np.array([0.4]))
        truth = np.array([True, False, True, False])
        score = np.array([0.9, 0.2, 0.7, 0.4])
        self.assertEqual(metrics(truth, score >= choose(truth, score))["f1"], 1)
