"""CPU timing and test-only error diagnostics."""

import io
from unittest import TestCase, mock

from PIL import Image

from ml import cpu_benchmark as cpu
from ml.dataset_loader import DatasetPair


def image_bytes(values):
    image = Image.new("L", (len(values), 1))
    image.putdata(values)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class CpuBenchmarkTests(TestCase):
    def setUp(self):
        self.pair = DatasetPair("id", "test", "group", "a", "b", "mask")
        self.images = {
            "a": image_bytes([0, 0, 0, 0]),
            "b": image_bytes([255, 255, 0, 0]),
            "mask": image_bytes([255, 0, 255, 0]),
        }
        self.report = cpu.ev.evaluate_scores_on_held_out_split(
            model_name="rgb_diff_baseline",
            test_scores=[1.0, 1.0, 0.0, 0.0],
            test_targets=[1, 0, 1, 0],
            use_validation_threshold=False,
            calibration_method="none",
        )

    def test_warmup_is_outside_timer(self):
        events = []

        def predict(a, b):
            events.append("predict")
            return a + b

        def clock():
            events.append("clock")
            return len(events) * 1_000_000

        with mock.patch.object(cpu, "perf_counter_ns", clock):
            self.assertEqual(cpu.measure(predict, 1, 2, warmup=True), (3, 2))
        self.assertEqual(events, ["predict", "clock", "predict", "clock"])

    def test_p95_uses_nearest_rank(self):
        rows = [
            {
                "latency_ms": i,
                "pattern": "exact_match",
                "tp": 1,
                "fp": 0,
                "tn": 0,
                "fn": 0,
            }
            for i in range(20, 0, -1)
        ]
        result = cpu.summarize(rows)
        self.assertEqual(result["median_ms"], 10.5)
        self.assertEqual(result["p95_ms"], 19)
        self.assertEqual(result["patterns"], {"exact_match": 20})

    def test_error_patterns(self):
        for counts, expected in [
            ((0, 0, 0), "exact_match"),
            ((0, 2, 0), "false_alarm_on_empty_mask"),
            ((0, 0, 2), "missed_all_change"),
            ((0, 1, 2), "no_overlap"),
            ((2, 1, 1), "equal_errors"),
            ((2, 1, 0), "excess_detections"),
            ((2, 0, 1), "missed_pixels_dominate"),
        ]:
            self.assertEqual(cpu.error_pattern(*counts), expected)

    def test_rgb_catalog_preserves_ids_and_confusion_counts(self):
        result = cpu.profile_pairs([self.pair], self.images.__getitem__, self.report)
        (row,) = result["pairs"]
        self.assertEqual((row["pair_id"], row["group_id"]), ("id", "group"))
        self.assertEqual(row["iou"], 1 / 3)
        self.assertEqual(
            result["summary"]["pixels"], {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
        )
        self.assertFalse(any(result["summary"]["pixel_delta_vs_evaluation"].values()))

    def test_rejects_non_test_pairs_before_reading(self):
        pair = DatasetPair("id", "val", "group", "a", "b", "mask")
        with self.assertRaisesRegex(ValueError, "held-out"):
            cpu.profile_pairs([pair], self.fail, self.report)

    def test_rejects_mismatched_masks_and_missing_calibration(self):
        with self.assertRaisesRegex(ValueError, "mask totals"):
            cpu.profile_pairs(
                [self.pair],
                self.images.__getitem__,
                self.report.model_copy(update={"positive_pixel_count": 3}),
            )
        with self.assertRaisesRegex(ValueError, "calibration"):
            cpu.profile_pairs(
                [self.pair],
                self.images.__getitem__,
                self.report.model_copy(update={"threshold_on_calibrated": True}),
            )

    def test_siamese_cpu_inputs_and_output_alignment(self):
        if not (cpu.ev.TORCH_AVAILABLE and cpu.ev.NUMPY_AVAILABLE):
            self.skipTest("Optional torch and numpy dependencies")
        model = mock.Mock()
        model.predict_raw_score_map.side_effect = lambda a, b: b[:, :1]
        report = self.report.model_copy(update={"model_name": "siamese_unet_resnet34"})
        result = cpu.profile_pairs([self.pair], self.images.__getitem__, report, model)
        self.assertEqual(result["pairs"][0]["pattern"], "equal_errors")
        before, after = model.predict_raw_score_map.call_args.args
        self.assertEqual(tuple(before.shape), (1, 3, 1, 4))
        self.assertEqual(after.device.type, "cpu")
        self.assertEqual(after.max().item(), 1.0)
        model.predict_raw_score_map.side_effect = lambda a, b: b
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            cpu.profile_pairs([self.pair], self.images.__getitem__, report, model)
