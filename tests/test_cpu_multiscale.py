import importlib.util
import unittest

AVAILABLE = all(
    importlib.util.find_spec(name)
    for name in (
        "numpy",
        "scipy",
        "sklearn",
        "psutil",
        "joblib",
        "threadpoolctl",
        "PIL",
    )
)
if AVAILABLE:
    import numpy as np

    from ml import cpu_multiscale as cpu


@unittest.skipUnless(AVAILABLE, "Install ml/requirements-cpu.txt")
class TestMultiscale(unittest.TestCase):
    def setUp(self):
        self.a, self.b = np.random.default_rng(7).integers(
            256, size=(2, 85, 111, 3), dtype=np.uint8
        )

    def test_deterministic_label_independent_sampling(self):
        target = self.a[..., 0] > 100
        rng = np.random.default_rng(42)
        expected = np.random.default_rng(42)
        for labels in (target, ~target):
            x, y = cpu.sample(self.a, self.b, labels, rng)
            indices = expected.choice(target.size, 2000, replace=False)
            np.testing.assert_array_equal(
                x, cpu.features(self.a, self.b).reshape(-1, 13)[indices]
            )
            np.testing.assert_array_equal(y, labels.ravel()[indices])
        x1, y1 = cpu.sample(self.a, self.b, target, np.random.default_rng(42))
        x2, y2 = cpu.sample(self.a, self.b, ~target, np.random.default_rng(42))
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, ~y2)

    def test_signed_difference_and_reflection(self):
        a = np.zeros_like(self.a)
        b = a.copy()
        a[0, 0, 0] = b[0, 0, 1] = 255
        values = cpu.features(a, b)[0, 0]
        expected = [-1, 1, 0, np.sqrt(2), 0.5, 0.5, 0]
        for size in (5, 17, 49):
            expected.extend([4 * np.sqrt(2) / size**2] * 2)
        np.testing.assert_allclose(values, expected, atol=1e-7)

    def test_mean_norm_differs_from_norm_of_mean(self):
        a = np.zeros_like(self.a)
        b = a.copy()
        a[30, 30, 1] = b[30, 31, 1] = 255
        np.testing.assert_allclose(
            cpu.features(a, b)[30, 30, 7:9], [2 / 25, 0], atol=1e-7
        )

    def test_seams_and_partial_tiles(self):
        class Probe:
            def predict_proba(self, x):
                score = x.mean(axis=1)
                return np.column_stack([1 - score, score])

        result = cpu.predict(Probe(), self.a, self.b, tile=31)
        self.assertEqual(result.shape, (85, 111))
        np.testing.assert_allclose(
            result, cpu.features(self.a, self.b).mean(axis=2), atol=1e-6
        )
        with self.assertRaises(ValueError):
            cpu.predict(Probe(), self.a, self.b[:-1])

    def test_smoothed_edges_use_valid_support(self):
        a = np.zeros_like(self.a)
        np.testing.assert_allclose(cpu.rgb(a, a + 255, True), 1)

    def test_pooled_validation_metrics(self):
        hist = np.zeros((2, cpu.GRID + 1), dtype=int)
        hist[0, 0], hist[0, 9000], hist[1, 5000] = 9, 1, 3
        result = cpu.best_metrics(hist)
        self.assertEqual(result["precision"], 0.75)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["iou"], 0.75)
        self.assertEqual(result["fpr"], 0.1)
        self.assertAlmostEqual(result["f1"], 6 / 7)
