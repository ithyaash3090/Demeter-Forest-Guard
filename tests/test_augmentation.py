"""Tests for the validation-only aligned augmentation experiment."""

import io
import random
import unittest
from unittest.mock import Mock

from PIL import Image

from ml.dataset_loader import DatasetPair
from ml.siamese_unet import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch

    from ml.augmentation import ARMS, TrainingPairs, augment, compare, run, validate
    from ml.evaluation import _ManifestPairDataset


def fixture(split):
    payloads = {}
    for key, value in (("a", 255), ("b", 192), ("label", 255)):
        image = Image.new("L", (8, 8))
        image.putpixel((1, 2), value)
        data = io.BytesIO()
        image.save(data, format="PNG")
        payloads[key] = data.getvalue()
    pair = DatasetPair("marker", split, "g1", "a", "b", "label")
    return _ManifestPairDataset([pair], payloads.__getitem__)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required")
class AugmentationTests(unittest.TestCase):
    def test_marker_alignment_and_binary_label_for_every_transform(self):
        sample = fixture("train")[0]
        for dims, marker in [
            ((), (2, 1)),
            ((-1,), (2, 6)),
            ((-2,), (5, 1)),
            ((-2, -1), (5, 6)),
        ]:
            for arm in ARMS[1:]:
                rng = Mock()
                rng.choice.return_value = dims
                rng.uniform.side_effect = [1.05, 0.02]
                before, after, mask = augment(sample, arm, rng)
                self.assertEqual(mask.nonzero().tolist(), [[0, *marker]])
                self.assertEqual(mask.unique().tolist(), [0, 1])
                for image in (before, after):
                    self.assertTrue(torch.equal(image[:1] > 0.5, mask.bool()))

    def test_shared_colour_and_clipping(self):
        a, _, mask = fixture("train")[0]
        before, after, target = augment(
            (a, a.clone(), mask), "geometry_colour", random.Random(42)
        )
        self.assertTrue(torch.equal(before, after))
        self.assertTrue(torch.all((before >= 0) & (before <= 1)))
        self.assertFalse(torch.equal(before[0], target[0]))

    def test_seed_and_geometry_are_reproducible(self):
        train = fixture("train")
        first = TrainingPairs(train, "geometry_colour", 42)[0]
        second = TrainingPairs(train, "geometry_colour", 42)[0]
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(first, second)))
        self.assertFalse(
            torch.equal(first[0], TrainingPairs(train, "geometry_colour", 43)[0][0])
        )
        self.assertTrue(
            torch.equal(first[2], TrainingPairs(train, "geometry", 42)[0][2])
        )
        self.assertEqual(first[2].unique().tolist(), [0, 1])

    def test_validation_bytes_and_split_guard(self):
        val = fixture("val")
        expected = tuple(x.numpy().tobytes() for x in val[0])
        model = Mock()
        model.predict_raw_score_map.side_effect = lambda a, b: a[:, :1]
        for arm in ARMS:
            TrainingPairs(fixture("train"), arm, 42)[0]
            report = validate(model, val, "cpu")
            self.assertEqual(report["mean_group_f1"], 1)
            self.assertEqual(report["pooled"]["tn"], 63)
            inputs = model.predict_raw_score_map.call_args.args
            self.assertEqual(tuple(x.numpy().tobytes() for x in inputs), expected[:2])
            self.assertEqual(tuple(x.numpy().tobytes() for x in val[0]), expected)
        for split in ("val", "test"):
            with self.assertRaises(ValueError):
                TrainingPairs(fixture(split), "geometry", 1)

    def test_reject_unpinned_archive_before_training(self):
        from pathlib import Path

        with self.assertRaisesRegex(ValueError, "pinned"):
            run(Path(__file__))

    def test_group_averaging_and_pooled_counts(self):
        class Samples:
            pairs = tuple(Mock(split="val", group_id=g) for g in ("a", "a", "b"))

            def __len__(self):
                return len(self.pairs)

            def __getitem__(self, index):
                label = torch.tensor([[[1.0, 0.0]]])
                prediction = label if index < 2 else 1 - label
                return prediction, prediction, label

        model = Mock()
        model.predict_raw_score_map.side_effect = lambda a, b: a
        result = validate(model, Samples(), "cpu")
        self.assertEqual(result["mean_group_f1"], 0.5)
        self.assertEqual(result["pooled"]["f1"], 0.666667)
        self.assertEqual(result["pooled"]["false_positive_rate"], 0.333333)
        self.assertEqual(result["groups"]["b"]["fn"], 1)
        with self.assertRaises(ValueError):
            validate(model, fixture("test"), "cpu")

    def test_both_targets_are_required(self):
        def row(f1, fp):
            return {"mean_group_f1": f1, "pooled": {"fp": fp, "tn": 1000 - fp}}

        baseline = row(0, 0)
        self.assertTrue(compare(row(0.02, 2), baseline)["meets_target"])
        self.assertFalse(compare(row(0.019, 1), baseline)["meets_target"])
        self.assertFalse(compare(row(0.05, 3), baseline)["meets_target"])
