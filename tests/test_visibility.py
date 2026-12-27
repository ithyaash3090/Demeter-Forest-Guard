import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from imagery.visibility import intersections, masks, save_masks, stats


class VisibilityTests(unittest.TestCase):
    def test_partition_including_dark_pixels(self):
        layers = masks(np.arange(12).reshape(3, 4))
        self.assertTrue((sum(layers.values()) == 1).all())
        self.assertEqual(stats(layers["cloud"]), {"pixels": 3, "fraction": .25})
        self.assertEqual(np.flatnonzero(layers["shadow"]).tolist(), [3])
        self.assertEqual(np.flatnonzero(layers["usable"]).tolist(), [4, 5, 6, 7])
        self.assertEqual(np.flatnonzero(layers["other"]).tolist(), [0, 1, 2, 11])

    def test_intersection_is_not_mean_and_missing_is_not_zero(self):
        valid = dict(A=np.array([[True, False]]), B=np.array([[False, True]]))
        self.assertEqual(intersections(valid), {"AB": {"pixels": 0, "fraction": 0}})
        valid["C"] = np.ones((1, 2), dtype=bool)
        self.assertEqual(intersections(valid)["AC"]["fraction"], .5)
        self.assertEqual(intersections(valid)["ABC"]["pixels"], 0)

    def test_reject_malformed_inputs(self):
        for scl in (np.array([[12]]), np.array([[-1]]), np.array([[1.2]]),
                    np.empty((0, 2), dtype=int), np.array([3])):
            with self.assertRaises(ValueError):
                masks(scl)
        with self.assertRaises(ValueError):
            intersections(dict(A=np.ones((2, 2)), B=np.ones((1, 2))))

    def test_overlay_preserves_alignment_and_alpha(self):
        with TemporaryDirectory() as path:
            layers = masks(np.array([[3, 9, 2, 4]]))
            save_masks(Path(path), layers)
            with Image.open(Path(path) / "obscured.png") as image:
                self.assertEqual(image.size, (4, 1))
                self.assertEqual(np.asarray(image)[0, :, 3].tolist(), [180, 180, 0, 0])
                self.assertNotEqual(image.getpixel((0, 0)), image.getpixel((1, 0)))
            for name, mask in layers.items():
                with Image.open(Path(path) / f"{name}.png") as image:
                    np.testing.assert_array_equal(np.asarray(image), mask)
