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

    def test_audit_rejects_shifted_or_wrong_scene_before_scoring(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import rasterio

        from imagery.forest_indices import optical_arrays

        frames = [
            {"role": role, "stac_id": "source-" + role, "acquired": "2025-01-01"}
            for role in "ABC"
        ]
        site = {"frames": frames}
        transform = rasterio.Affine(10, 0, 500000, 0, -10, 9000000)
        crs = "EPSG:32720"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "A"
            folder.mkdir()
            item = {
                "id": "source-A",
                "properties": {
                    "datetime": "2025-01-01T12:00:00Z",
                    "earthsearch:boa_offset_applied": True,
                },
                "assets": {"nir": {"href": "fixture-nir"}},
            }
            (folder / "item.json").write_text(json.dumps(item))
            for grid, scene, source in [
                (
                    rasterio.Affine(10, 0, 500010, 0, -10, 9000000),
                    "source-A",
                    "fixture-nir",
                ),
                (transform, "source-B", "fixture-nir"),
                (transform, "source-A", "wrong-band"),
            ]:
                with self.subTest(grid=grid, scene=scene, source=source):
                    with rasterio.open(
                        folder / "nir.tif",
                        "w",
                        driver="GTiff",
                        width=2,
                        height=2,
                        count=1,
                        dtype="uint16",
                        crs=crs,
                        transform=grid,
                    ) as dst:
                        dst.write(np.ones((2, 2), dtype="uint16"), 1)
                        dst.update_tags(scene=scene, source=source)
                    with self.assertRaisesRegex(
                        ValueError, "Misregistered fixture A nir"
                    ):
                        optical_arrays("fixture", site, root, root, transform, crs, 2)
