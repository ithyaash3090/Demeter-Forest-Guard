import unittest

from imagery.payload import observation


class ObservationTests(unittest.TestCase):
    frame = dict(role="A", stac_id="fixture", acquired="2023-07-12", grid={"size": [3, 3]})

    def test_preserve_subsecond_time(self):
        stamp = "2023-07-12T14:45:29.574000Z"
        self.assertEqual(observation(self.frame, dict(self.frame, acquired_utc=stamp)), stamp)

    def test_refuse_ambiguous_or_wrong_day(self):
        for stamp in ("2023-07-12T11:00", "2023-07-12T10:00+01:00", "2023-07-11T23:59Z"):
            with self.assertRaises(ValueError):
                observation(self.frame, dict(self.frame, acquired_utc=stamp))

    def test_refuse_mixed_identity(self):
        for changed in (dict(role="C"), dict(grid={}), dict(stac_id="another")):
            with self.assertRaises(ValueError):
                observation(self.frame, dict(self.frame, **changed))
