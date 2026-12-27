import unittest

import numpy as np

from imagery.heatmap import decline


class DeclineTests(unittest.TestCase):
    def test_invisible_and_unchanged_are_transparent(self):
        result = np.asarray(decline(np.array([[np.nan, np.inf, -1, 0, .1]])))
        self.assertFalse(result[0, :4].any())
        self.assertGreater(result[0, 4, 3], 0)

    def test_constant_scale_and_saturation(self):
        values = np.array([[.2, .4, .6, 1.5]])
        result = np.asarray(decline(values))
        self.assertEqual(result[0, :, 3].tolist(), [130, 180, 210, 210])
        np.testing.assert_array_equal(result[0, 0], np.asarray(decline(values[:, :1]))[0, 0])
