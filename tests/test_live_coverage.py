import unittest
from copy import deepcopy

from scripts.check_live_coverage import coverage_rows


class LiveCoverageTests(unittest.TestCase):
    def setUp(self):
        self.frames = [
            dict(role=role, acquired=f"202{i}-07-01", stac_id=role, usable_fraction=1,
                 cloud_fraction=0, usable_hectares=1, pixel_area_m2=100)
            for i, role in enumerate("ABC")
        ]
        self.frames[1]["comparison"] = dict(total=100, usable=100, flagged=0)
        self.frames[2].update(usable_fraction=0, usable_hectares=0, cloud_fraction=1,
                              comparison=dict(total=100, usable=0, flagged=None))

    def test_baseline_clear_and_obscured_are_distinct(self):
        rows = coverage_rows("fixture", self.frames, deepcopy(self.frames))
        self.assertEqual([r[6] for r in rows], ["Baseline", "0.00 ha", "Unknown"])
        self.assertEqual(rows[2][3:6], ("0%", "100%", "0.00 ha"))
        self.assertTrue(all(row[-1] == "Unavailable" for row in rows))

    def test_rgb_hectares_are_independent_of_footprint(self):
        self.frames[1]["comparison"]["flagged"] = 8
        rows = coverage_rows("fixture", self.frames, self.frames)
        self.assertEqual(rows[1][5:7], ("1.00 ha", "0.08 ha"))

    def test_rejects_stale_dates_sources_and_counts(self):
        for key, value in (("acquired", "2020-08-20"), ("stac_id", "other"), ("comparison", {})):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "differs"):
                remote = deepcopy(self.frames)
                remote[1][key] = value
                coverage_rows("fixture", self.frames, remote)

    def test_rejects_invalid_scale_and_unobservable_flags(self):
        for patch in (dict(pixel_area_m2=None), dict(usable_hectares=0.7),
                      dict(comparison=dict(total=100, usable=0, flagged=0))):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                frames = deepcopy(self.frames)
                frames[2].update(patch)
                coverage_rows("fixture", frames, frames)
