import unittest
from datetime import date

from rasterio.warp import transform_geom

from imagery.context import fire_points, protected_overlap


class ContextTests(unittest.TestCase):
    grid = dict(crs="EPSG:32631", transform=[10, 0, 500000, 0, -10, 20], size=[2, 2])

    def test_unknown_boundaries_and_duplicate_polygons(self):
        self.assertIsNone(protected_overlap(self.grid, None))
        polygon = transform_geom("EPSG:32631", "EPSG:4326", dict(type="Polygon", coordinates=[[
            (500000, 0), (500010, 0), (500010, 20), (500000, 20), (500000, 0)]]))
        self.assertEqual(protected_overlap(self.grid, [polygon, polygon])["fraction"], .5)
        with self.assertRaises(ValueError):
            protected_overlap(self.grid, [{"type": "Point"}])

    def test_temporal_gap_differs_from_distant_detection(self):
        day = date(2025, 1, 1)
        near = dict(longitude=3, latitude=0, acq_date=day.isoformat())
        far = dict(near, longitude=4)
        future = dict(near, acq_date="2026-01-01")
        def count(rows):
            return fire_points(rows, self.grid, day, day)["observed_nearby"]
        self.assertIsNone(count([future]))
        self.assertEqual(count([far]), 0)
        self.assertEqual(count([near, far, future]), 1)
        with self.assertRaises(ValueError):
            count([dict(near, latitude=91)])
