"""Object diagnostics on synthetic binary masks with known overlap."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("scipy"):
    from ml.patch_recall import patch_counts


@unittest.skipUnless(find_spec("scipy"), "SciPy is an optional ML dependency")
class PatchTests(unittest.TestCase):
    def test_empty_and_diagonals(self):
        empty = np.zeros((6, 6), bool)
        diagonal = np.eye(6, dtype=bool)
        self.assertEqual(sum(patch_counts(empty, empty).values()), 0)
        self.assertEqual(patch_counts(diagonal, empty)["unmatched_predictions"], 1)
        self.assertEqual(patch_counts(empty, diagonal)["small_missed"], 1)
        self.assertEqual(patch_counts(diagonal, diagonal)["small_detected"], 1)

    def test_split_and_merge_only_match_once(self):
        separated = np.array([[1, 1, 0, 1, 1]])
        joined = np.ones_like(separated)
        merge = patch_counts(joined, separated)
        self.assertEqual(merge["merged_predictions"], 1)
        self.assertEqual(merge["small_detected"], 1)
        self.assertEqual(merge["small_missed"], 1)
        split = patch_counts(separated, joined)
        self.assertEqual(split["split_labels"], 1)
        self.assertEqual(split["small_detected"], 1)
        self.assertEqual(split["unmatched_predictions"], 1)

    def test_maximum_matching_reassigns_first_prediction(self):
        # Top label touches both predictions. Bottom label touches only the left.
        truth = np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0]])
        pred = np.array([[1, 1, 0, 1, 1], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]])
        self.assertEqual(patch_counts(pred, truth)["small_detected"], 2)
        self.assertEqual(patch_counts(pred, truth, min_iou=0.26)["small_detected"], 1)

    def test_exact_large_boundary_and_bad_shapes(self):
        truth = np.ones((25, 20), bool)
        self.assertEqual(patch_counts(truth, truth)["large_detected"], 1)
        self.assertEqual(patch_counts(~truth, truth)["large_missed"], 1)
        with self.assertRaises(ValueError):
            patch_counts(truth, truth.T)
        with self.assertRaises(ValueError):
            patch_counts(truth, truth, min_iou=0)
