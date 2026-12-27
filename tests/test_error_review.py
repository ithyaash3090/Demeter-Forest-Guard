"""Paired CPU diagnostics must preserve linked groups and raw denominators."""

import json
import unittest

from ml.error_review import build_review, render_review, review_markdown
from ml.release import PairTiming


def row(group, pair, tp, fn, fp=0, tn=10):
    return PairTiming(group_id=group, pair_id=pair, latency_ms=1.0,
                      tp=tp, fn=fn, fp=fp, tn=tn)


class ErrorReviewTests(unittest.TestCase):
    def test_reordered_pairs_and_whole_group_omission(self):
        # Two linked pairs benefit from U-Net, while the other group favors RGB.
        rgb = [row("a", "large", 0, 90), row("a", "small", 0, 10), row("b", "other", 2, 0)]
        unet = [row("b", "other", 0, 2), row("a", "small", 10, 0), row("a", "large", 90, 0)]
        result = build_review(rgb, unet)
        self.assertEqual(result, build_review(rgb[::-1], unet[::-1]))
        self.assertAlmostEqual(result["pooled"]["unet"]["f1"], 200 / 202)
        self.assertAlmostEqual(result["pooled"]["rgb"]["f1"], 4 / 104)
        self.assertGreater(result["pooled"]["f1_delta"], 0)
        a, b = result["groups"]
        self.assertEqual((a["group_id"], a["pair_count"]), ("a", 2))
        self.assertEqual(a["without_group"]["f1_delta"], -1)
        self.assertEqual(b["without_group"]["f1_delta"], 1)
        self.assertEqual(result["pairs"][0]["pair_id"], "other")
        self.assertEqual(result["lower_f1_pairs"], 1)
        self.assertEqual(result["zero_overlap_pairs"], 1)

    def test_rates_are_pooled_and_false_positives_affect_f1(self):
        rgb = [row("g", "p", 6, 4, 4, 6)]
        unet = [row("g", "p", 7, 3, 2, 8)]
        report = build_review(rgb, unet)
        metrics = report["groups"][0]["unet"]
        self.assertAlmostEqual(metrics["iou"], 7 / 12)
        self.assertAlmostEqual(metrics["precision"], 7 / 9)
        self.assertAlmostEqual(metrics["recall"], 0.7)
        self.assertAlmostEqual(metrics["false_positive_rate"], 0.2)
        self.assertAlmostEqual(report["pooled"]["f1_delta"], 14 / 19 - 0.6)

    def test_empty_truth_is_not_a_miss_and_undefined_scores_remain_null(self):
        empty = row("only", "clear", 0, 0)
        review = build_review([empty], [empty])
        self.assertIsNone(review["pooled"]["f1_delta"])
        self.assertIsNone(review["pooled"]["unet"]["recall"])
        self.assertIsNone(review["groups"][0]["without_group"])
        self.assertEqual(review["zero_overlap_pairs"], 0)
        self.assertIn("n/a", "\n".join(review_markdown(review)))
        json.dumps(review, allow_nan=False)
        false_alarm = build_review([empty], [row("only", "clear", 0, 0, 1, 9)])
        self.assertEqual(false_alarm["zero_overlap_pairs"], 0)
        self.assertEqual(false_alarm["lower_f1_pairs"], 0)
        self.assertEqual(false_alarm["pooled"]["unet"]["f1"], 0)

    def test_misaligned_and_incomplete_inputs_fail_closed(self):
        sample = row("a", "p", 1, 1)
        for left, right in (
            ([], []),
            ([sample], [sample, sample]),
            ([sample], [row("b", "p", 1, 1)]),
            ([sample], [row("a", "q", 1, 1)]),
            ([sample], [row("a", "p", 1, 2)]),
            ([sample], [row("a", "p", 1, 1, tn=11)]),
        ):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                build_review(left, right)

    def test_html_serializes_ids_as_inert_data_without_source_paths(self):
        identifier = "pair</script><b>review</b>"
        pair = row("group", identifier, 1, 0)
        review = build_review([pair], [pair])
        page = render_review({
            "cpu": {"error_review": review, "report_sha256": "abc", "processor": "local processor"},
            "scope_limitation": "Test only", "models": {}, "dataset_revision": "revision",
            "checkpoint_path": "private/path",
        })
        self.assertNotIn(identifier, page)
        self.assertNotIn("local processor", page)
        self.assertNotIn("private/path", page)
        payload = page.split('id="payload" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(json.loads(payload)["review"], review)
