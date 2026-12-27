import unittest

import numpy as np

from scripts.forest_bundle import crosscheck, gate


class ForestTests(unittest.TestCase):
    def test_fire_dates_and_missing_year(self):
        from datetime import date

        from imagery.context import fire_points
        from imagery.forest_modis import missing_years

        sources = {"2025": {"first": "2025-01-01", "last": "2025-12-31"}}
        self.assertEqual(missing_years(sources, "2025-02-01", "2026-01-01"), [2026])
        self.assertEqual(missing_years(sources, "2025-01-01", "2025-12-31"), [])
        grid = {"crs": "EPSG:4326", "transform": [1, 0, 0, 0, -1, 2], "size": [2, 2]}
        rows = [
            {"acq_date": f"2025-01-0{i}", "longitude": 1, "latitude": 1}
            for i in range(1, 5)
        ]
        rows.append({"acq_date": "2025-01-02", "longitude": 4, "latitude": 1})
        result = fire_points(rows, grid, date(2025, 1, 2), date(2025, 1, 3), 0)
        self.assertEqual(
            [f["properties"]["acquired"] for f in result["features"]],
            ["2025-01-02", "2025-01-03"],
        )

    def test_boundary_clip_and_disjoint_area(self):
        from scripts.forest_bundle import clip_polygon

        grid = {"crs": "EPSG:4326", "transform": [1, 0, 0, 0, -1, 2], "size": [2, 2]}

        def count(x):
            return clip_polygon(
                {
                    "type": "Polygon",
                    "coordinates": [[[x, 0], [x + 2, 0], [x + 2, 2], [x, 2], [x, 0]]],
                },
                grid,
            ).sum()

        self.assertEqual(count(-1), 2)
        self.assertEqual(count(3), 0)

    def test_terrain_risk_and_missing_radar(self):
        from imagery.forest_radar import comparable, risk

        h = np.zeros((3, 3))
        self.assertFalse(risk(h).any())
        self.assertTrue(risk(np.tile([0.0, 10.0, 20.0], (3, 1))).all())
        h[0, 0] = np.nan
        self.assertTrue(risk(h)[0, 0])
        arrays = {
            role + channel: np.ones((3, 3))
            for role in "ABC"
            for channel in ("vv", "vh")
        }
        arrays["Bvh"][0, 0] = np.nan
        arrays["Cvv"][1, 1] = 0
        blocked = np.eye(3, dtype=bool)
        self.assertEqual(comparable(arrays, blocked).sum(), 6)
        self.assertEqual(comparable(arrays, ~np.ones((3, 3), bool)).sum(), 7)
        del arrays["Avv"]
        self.assertIsNone(comparable(arrays, blocked))

    def test_mismatched_radar_orbit_and_duplicate_dates(self):
        from imagery.forest_radar import verify_triplet

        dates = ["2023-01-01", "2024-01-01", "2025-01-01"]
        site = {
            "grid": [32720, 500000, 9000000, 256],
            "frames": [{"acquired": d} for d in dates],
        }
        meta = {
            "orbit": [1, "descending"],
            "frames": [{"id": d, "acquired": d, "offset_days": 0} for d in dates],
        }
        items = [
            {
                "id": d,
                "assets": {"vh": {}, "vv": {}},
                "bbox": [-180, -90, 180, 90],
                "properties": {
                    "sat:relative_orbit": 1,
                    "sat:orbit_state": "descending",
                    "sar:instrument_mode": "IW",
                    "sar:observation_direction": "right",
                    "datetime": d,
                },
            }
            for d in dates
        ]
        verify_triplet(site, meta, items)
        with self.assertRaises(ValueError):
            verify_triplet(site, meta, [items[0]] * 3)
        items[1]["properties"]["sat:relative_orbit"] = 2
        with self.assertRaises(ValueError):
            verify_triplet(site, meta, items)

    def test_missing_is_not_a_zero(self):
        self.assertEqual(gate(0, 0, 0), "no_baseline")
        self.assertEqual(gate(100, 69, 5), "cloud_hold")
        self.assertEqual(gate(100, 70, 0), "open")
        self.assertEqual(gate(100, 70, 1), "candidate")

    def test_alert_date_bounds_and_unknown_classes(self):
        from imagery.gfw_alerts import decode

        m, days = decode(np.array([0, 20001, 30002, 30003]), "2015-01-01", "2015-01-02")
        self.assertEqual(m.tolist(), [False, True, True, False])
        self.assertEqual(days, ["2015-01-01", "2015-01-02"])
        with self.assertRaises(ValueError):
            decode(np.array([10003]), "2015-01-01", "2015-01-02")

    def test_crosscheck_distinguishes_unavailable_and_empty(self):
        mask = np.array([[True, False]])
        empty = np.zeros_like(mask)
        self.assertIsNone(crosscheck(mask, None, {"alerts": mask, "radd": mask}))
        self.assertIsNone(crosscheck(mask, empty, {"alerts": mask}))
        self.assertFalse(crosscheck(mask, empty, {"alerts": mask, "glad": empty}).any())

    def test_crosscheck_counts_unique_eligible_pixels_outside_flags(self):
        usable = np.array([[True, True, False, True, True]])
        flags = np.array([[False, True, False, False, False]])
        feeds = {
            "alerts": np.array([[True, True, True, False, True]]),
            "glad": np.array([[True, True, True, True, False]]),
            "radd": np.array([[True, False, False, True, False]]),
        }
        self.assertEqual(
            crosscheck(usable, flags, feeds).tolist(),
            [[True, False, False, True, False]],
        )
        with self.assertRaises(ValueError):
            crosscheck(usable, ~usable, feeds)
        with self.assertRaises(ValueError):
            crosscheck(usable, flags, {**feeds, "glad": flags.T})
