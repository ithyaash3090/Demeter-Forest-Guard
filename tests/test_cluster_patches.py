"""Unit tests for mapping alert cluster footprints to inference boxes and patches."""

import unittest

from backend.clustering import AlertPoint, group_alerts_dbscan
from ml.cluster_patches import (
    RasterGridSpec,
    map_cluster_to_patches,
    map_clusters_to_patches,
    parse_utm_crs,
    wgs84_to_utm,
)


def _grid_around(lat: float, lon: float, *, crs: str = "EPSG:32721", width: int = 512, height: int = 512, pixel_size_m: float = 10.0) -> RasterGridSpec:
    cx, cy = wgs84_to_utm(lat, lon, crs)
    x0 = cx - (width * pixel_size_m) / 2.0
    y0 = cy + (height * pixel_size_m) / 2.0
    return RasterGridSpec(
        crs=crs,
        width=width,
        height=height,
        transform=(pixel_size_m, 0.0, x0, 0.0, -pixel_size_m, y0),
        pixel_size_m=pixel_size_m,
    )


class ClusterPatchMappingTests(unittest.TestCase):
    def test_parse_utm_crs_supports_north_and_south_hemispheres(self) -> None:
        self.assertEqual(parse_utm_crs("EPSG:32721"), (21, True))
        self.assertEqual(parse_utm_crs("EPSG:32622"), (22, False))
        with self.assertRaises(ValueError):
            parse_utm_crs("EPSG:4326")

    def test_from_frame_grid_validates_north_up_transform(self) -> None:
        grid = RasterGridSpec.from_frame_grid(
            {
                "crs": "EPSG:32721",
                "size": [512, 512],
                "transform": [10, 0, 500000, 0, -10, 8800000],
                "pixel_size_m": 10,
            }
        )
        self.assertEqual(grid.to_crs_bounds(), (500000.0, 8794880.0, 505120.0, 8800000.0))

        with self.assertRaises(ValueError):
            RasterGridSpec.from_frame_grid(
                {
                    "crs": "EPSG:32721",
                    "size": [512, 512],
                    "transform": [10, 1, 500000, 0, -10, 8800000],
                    "pixel_size_m": 10,
                }
            )

    def test_multi_alert_cluster_spans_all_members_and_preserves_metadata(self) -> None:
        center_lat, center_lon = -11.5, -55.0
        grid = _grid_around(center_lat, center_lon, width=512, height=512, pixel_size_m=10.0)
        alerts = [
            AlertPoint("ALT-1", "Sentinel-2 NDVI", "2026-07-01", center_lat, center_lon),
            AlertPoint("ALT-2", "Sentinel-2 NDVI", "2026-07-07", center_lat + 0.0018, center_lon + 0.001),
        ]
        clusters = group_alerts_dbscan(alerts, radius_m=500.0, window_days=14)
        self.assertEqual(len(clusters), 1)

        footprint = map_cluster_to_patches(clusters[0], grid, buffer_m=200.0, patch_size=256)
        self.assertEqual(footprint.cluster_id, clusters[0].cluster_id)
        self.assertEqual(footprint.source_alert_ids, ("ALT-1", "ALT-2"))
        self.assertEqual(footprint.distinct_dates, ("2026-07-01", "2026-07-07"))
        self.assertFalse(footprint.is_singleton)
        self.assertTrue(footprint.in_bounds)
        self.assertFalse(footprint.clipped_to_grid)
        self.assertGreaterEqual(len(footprint.patch_coords), 1)
        self.assertFalse(footprint.inference_bbox.is_empty)
        self.assertGreater(footprint.inference_bbox.width_px, 40)
        self.assertGreater(footprint.inference_bbox.height_px, 40)

    def test_singleton_alert_crossing_patch_boundary_selects_multiple_patches(self) -> None:
        center_lat, center_lon = -11.5, -55.0
        grid = _grid_around(center_lat, center_lon, width=512, height=512, pixel_size_m=10.0)
        solo = AlertPoint("SOLO-1", "Simulated", "2026-07-10", center_lat, center_lon)
        clusters = group_alerts_dbscan([solo])
        self.assertTrue(clusters[0].is_singleton)

        # Center sits right at pixel (256, 256), so a 250 m buffer crosses all 4 patches.
        footprint = map_cluster_to_patches(clusters[0], grid, buffer_m=250.0, patch_size=256)
        self.assertTrue(footprint.is_singleton)
        self.assertEqual(
            {(p.patch_row, p.patch_col) for p in footprint.patch_coords},
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )

    def test_out_of_bounds_cluster_returns_empty_bbox_without_crashing(self) -> None:
        grid = _grid_around(-11.5, -55.0, width=256, height=256, pixel_size_m=10.0)
        far_alert = AlertPoint("FAR-1", "Simulated", "2026-07-12", -12.0, -55.5)
        clusters = group_alerts_dbscan([far_alert])

        footprint = map_cluster_to_patches(clusters[0], grid, buffer_m=100.0, patch_size=128)
        self.assertFalse(footprint.in_bounds)
        self.assertTrue(footprint.clipped_to_grid)
        self.assertTrue(footprint.inference_bbox.is_empty)
        self.assertEqual(footprint.patch_coords, ())
        self.assertIsNotNone(footprint.notes)

    def test_edge_patch_marks_clipped_when_raster_not_divisible_by_patch_size(self) -> None:
        center_lat, center_lon = -11.5, -55.0
        grid = _grid_around(center_lat, center_lon, width=300, height=300, pixel_size_m=10.0)
        solo = AlertPoint("EDGE-1", "Simulated", "2026-07-15", center_lat, center_lon)
        clusters = group_alerts_dbscan([solo])

        # Center sits at pixel (150, 150); a 1200 m buffer (120 px) reaches [30, 270) into patch (1, 1).
        results = map_clusters_to_patches(clusters, grid, buffer_m=1200.0, patch_size=256)
        self.assertEqual(len(results), 1)
        by_coord = {(p.patch_row, p.patch_col): p for p in results[0].patch_coords}
        self.assertIn((1, 1), by_coord)
        self.assertTrue(by_coord[(1, 1)].clipped)
        self.assertEqual(by_coord[(1, 1)].pixel_bbox.width_px, 44)
        self.assertEqual(by_coord[(1, 1)].pixel_bbox.height_px, 44)


if __name__ == "__main__":
    unittest.main()
