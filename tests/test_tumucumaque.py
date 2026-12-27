import unittest

import numpy as np

from imagery.tumucumaque import chronology, compare


class HistoricalAuditTests(unittest.TestCase):
    def setUp(self):
        self.loss = np.ma.array([[0, 1, 24, 0]], mask=[[False, False, False, True]])
        self.cover = np.ma.array([[95, 100, 100, 0]], mask=self.loss.mask)
        self.images = [np.zeros((1, 4, 3), dtype=np.uint8) for _ in range(3)]
        self.masks = [np.ones((1, 4), bool) for _ in range(3)]

    def run_audit(self):
        return compare(self.loss, self.cover, self.images, self.masks)

    def test_years_zero_and_unknown_stay_distinct(self):
        self.images[1][:] = 255
        self.images[2][:] = 255
        self.masks[2][0, 2] = False
        result = self.run_audit()
        self.assertEqual(result["loss_by_year"], {"2001": 1, "2024": 1})
        self.assertEqual(result["flags"]["historical_loss"], 2)
        self.assertEqual(result["persistent"], dict(total=3, unknown=1, historical_loss=1, no_loss_code=1))
        self.assertEqual(result["canopy2000_mean_pct"], 98.33)

    def test_missing_followup_and_empty_flags(self):
        self.assertIsNone(self.run_audit()["persistent_fraction"])
        self.images[1][:] = 255
        self.masks[2][:] = False
        result = self.run_audit()
        self.assertEqual(result["visible"]["total"], 0)
        self.assertIsNone(result["persistent_fraction"])
        self.assertIsNone(result["persistent"]["historical_loss"])

    def test_no_reclassification_of_missing_history(self):
        self.loss.mask = True
        self.images[1][:] = 255
        self.assertIsNone(self.run_audit()["flags"]["historical_loss"])
        self.assertEqual(self.run_audit()["tile"]["no_loss_code"], 0)

    def test_invalid_codes_and_dimensions(self):
        for code in (-1, 25, 255):
            self.loss[0, 0] = code
            with self.assertRaisesRegex(ValueError, "GFC"):
                self.run_audit()
        self.cover = self.cover.T
        with self.assertRaisesRegex(ValueError, "registered"):
            self.run_audit()

    def test_timing_checks_all_three_catalogue_identities(self):
        dates = ["2025-08-18", "2026-10-20", "2026-10-25"]
        frames = [dict(role=r, acquired=d, stac_id="S2_" + d.replace("-", "")) for r, d in zip("ABC", dates)]
        obs = {key: dict(datetime=f["acquired"], stac_id=f["stac_id"]) for key, f in
               zip(("A_before", "B_alert", "C_clear"), frames)}
        self.assertEqual(chronology(frames, obs)["days_bc"], 5)
        with self.assertRaises(ValueError):
            chronology(frames[:-1], obs)
        obs["C_clear"]["stac_id"] = "different"
        with self.assertRaisesRegex(ValueError, "acquisition"):
            chronology(frames, obs)
