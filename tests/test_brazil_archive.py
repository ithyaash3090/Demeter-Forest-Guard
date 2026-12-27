import unittest

from scripts.stage_brazil import catalogue


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(site_id=f"BR{i:03}", date=f"{year}-07-01", latitude="-9", longitude="-50",
                 scene_id=f"scene-{year}", epsg="32722", left_m="500000", top_m="8900000",
                 width_m="2560", height_m="2560")
            for i in range(1, 101) for year in (2025, 2023, 2024)
        ]

    def test_complete_index_orders_each_sequence(self):
        sites = list(catalogue(self.rows))
        self.assertEqual(len(sites), 100)
        self.assertEqual(sites[-1][0], "BR100")
        self.assertEqual([f["stac_id"] for f in sites[0][1]["frames"]],
                         ["scene-2023", "scene-2024", "scene-2025"])

    def test_incomplete_or_misaligned_series_fails(self):
        for rows in [self.rows[1:], self.rows[3:], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                list(catalogue(rows))
        self.rows[0]["left_m"] = "500010"
        with self.assertRaises(ValueError):
            list(catalogue(self.rows))
