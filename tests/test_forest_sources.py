import unittest

import numpy as np

from imagery.forest_indices import index


class ForestTests(unittest.TestCase):
    def test_scl_shadows_nodata_and_invalid_index(self):
        from imagery.forest_indices import clear_observation

        self.assertEqual(
            clear_observation(
                np.array([0, 3, 4, 5, 6, 9, 4]),
                np.zeros(7),
                np.array([1, 1, 1, 1, 1, 1, np.nan]),
            ).tolist(),
            [False, False, True, True, True, False, False],
        )

    def test_unsigned_difference_and_zero_denominators(self):
        result = index(
            np.array([10, 0, 0, 5], dtype="uint16"),
            np.array([30, 0, 40, 5], dtype="uint16"),
        )
        self.assertEqual(result[0], -0.5)
        self.assertTrue(np.isnan(result[1:3]).all())
        self.assertEqual(result[3], 0)

    def test_export_masks_each_date_and_joint_support(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import rasterio
        from imagery.forest_indices import export_indices

        grid = {
            "size": [2, 2],
            "crs": "EPSG:32720",
            "transform": [10, 0, 500000, 0, -10, 9000000],
        }
        stack = {role: np.ones((2, 2, 2), dtype=np.float32) for role in "ABC"}
        for i, role in enumerate("ABC"):
            stack["ok" + role] = np.arange(4).reshape(2, 2) != i
        with TemporaryDirectory() as root:
            path = Path(root) / "indices.tif"
            export_indices(path, grid, stack, [{"role": role} for role in "ABC"])
            with rasterio.open(path) as src:
                self.assertEqual(src.count, 10)
                self.assertTrue(np.isnan(src.read(1)[0, 0]))
                self.assertEqual(src.read(3)[0, 0], 1)
                self.assertEqual(src.read(10).tolist(), [[0, 0], [0, 1]])

    def test_missing_c_fails_before_any_source_read(self):
        from imagery.forest_indices import optical_arrays

        with self.assertRaisesRegex(ValueError, "A, B and C"):
            optical_arrays(
                "BR051",
                {"frames": [{"role": "A"}, {"role": "B"}]},
                None,
                None,
                None,
                None,
                2,
            )
