"""Input contracts for the multiscale Siamese training recipe."""

import random
import unittest
from unittest.mock import Mock, call

from ml.siamese_unet import TORCH_AVAILABLE, TORCHVISION_AVAILABLE

if TORCH_AVAILABLE:
    import torch

    from ml.siamese_v2 import (
        AugmentedPairs,
        SiameseV2,
        align_pair,
        augment_pair,
        transform,
    )


def draws(width, top, left, view, swap):
    rng = Mock()
    rng.choice.return_value = width
    rng.randrange.side_effect = [top, left, view, swap]
    return rng


@unittest.skipUnless(TORCH_AVAILABLE, "requires PyTorch")
class PairGeometryTests(unittest.TestCase):
    def test_all_views_both_scales_and_both_date_orders(self):
        for width in (8, 16):
            # Asymmetric L marker covers complete 2x2 cells at the coarser scale.
            marker = torch.zeros(1, 8, 8)
            marker[:, 1:5, 2:4] = 1
            marker[:, 4:6, 2:6] = 1
            tile = marker.repeat_interleave(width // 8, -1).repeat_interleave(
                width // 8, -2
            )
            mask = torch.zeros(1, 16, 20)
            top, left = (3, 5) if width == 8 else (0, 2)
            mask[:, top : top + width, left : left + width] = tile
            a = mask.expand(3, -1, -1)
            b = a * 0.75
            orientations = set()
            for view in range(8):
                for swap in (0, 1):
                    rng = draws(width, top, left, view, swap)
                    first, second, y = augment_pair(
                        (a, b, mask), rng, size=8, jitter=False
                    )
                    rng.choice.assert_called_once_with((8, 16))
                    self.assertEqual(y.unique().tolist(), [0, 1])
                    orientations.add(y.numpy().tobytes())
                    torch.testing.assert_close(transform(y, view, inverse=True), marker)
                    for rgb in (first, second):
                        self.assertTrue(torch.equal(rgb > 0.5, y.bool().expand_as(rgb)))
                    self.assertEqual(first.max() < second.max(), bool(swap))
            self.assertEqual(len(orientations), 8)

    def test_independent_bounded_drift_after_swap(self):
        a = torch.tensor([0.0, 0.25, 0.75, 1.0]).reshape(1, 2, 2).expand(3, -1, -1)
        b = 1 - a
        mask = (a[:1] > 0.5).float()
        rng = draws(2, 0, 0, 0, 1)
        rng.uniform.side_effect = [1.08, 0.025, 0.92, 0.92, -0.025, 1.08]
        first, second, y = augment_pair((a, b, mask), rng, size=2)
        self.assertEqual(
            rng.uniform.call_args_list,
            [call(0.92, 1.08), call(-0.025, 0.025), call(0.92, 1.08)] * 2,
        )
        torch.testing.assert_close(
            first, ((b - 0.5) * 1.08 + 0.525).clamp(0, 1).pow(0.92)
        )
        torch.testing.assert_close(
            second, ((a - 0.5) * 0.92 + 0.475).clamp(0, 1).pow(1.08)
        )
        torch.testing.assert_close(y, mask)

    def test_epoch_seed_order_and_split_isolation(self):
        class Source:
            def __init__(self, split):
                self.pairs = [Mock(split=split) for _ in range(2)]
                a = torch.linspace(0, 1, 400 * 400).reshape(1, 400, 400)
                self.sample = (
                    a.expand(3, -1, -1),
                    (1 - a).expand(3, -1, -1),
                    (a > 0.5).float(),
                )

            def __getitem__(self, index):
                return self.sample

            def __len__(self):
                return len(self.pairs)

        for split in ("val", "test"):
            with self.assertRaises(ValueError):
                AugmentedPairs(Source(split), 42)
        source = Source("train")
        original = tuple(x.clone() for x in source[0])
        dataset = AugmentedPairs(source, 42)
        dataset.epoch = 1
        state = random.getstate()
        first = dataset[0]
        self.assertEqual(first[0].shape, (3, 384, 384))
        self.assertFalse(torch.equal(first[0], dataset[1][0]))
        dataset.epoch = 2
        self.assertFalse(torch.equal(first[0], dataset[0][0]))
        dataset.epoch = 1
        for x, y in zip(first, dataset[0]):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(state, random.getstate())
        for x, y in zip(original, source[0]):
            self.assertTrue(torch.equal(x, y))

    def test_jitter_ablation_preserves_the_crop_and_records_its_settings(self):
        class Pair:
            pairs = (Mock(split="train"),)

            def __getitem__(self, index):
                marker = torch.eye(16)[None]
                rgb = marker.expand(3, -1, -1) * 0.5 + 0.25
                return rgb, rgb, marker

        joint = AugmentedPairs(Pair(), 42, size=12)
        control = AugmentedPairs(Pair(), 42, size=12, jitter=False)
        a, b, mask = joint[0]
        x, y, target = control[0]
        self.assertEqual(mask.shape, (1, 12, 12))
        self.assertTrue(torch.equal(mask, target))
        self.assertTrue(torch.equal(x, y))
        self.assertFalse(torch.equal(a, b))
        self.assertIsNone(control.recipe()["per_date_jitter"])
        self.assertEqual(joint.recipe()["per_date_jitter"]["gamma"], [0.92, 1.08])
        self.assertEqual(joint.recipe()["output_size"], 12)

    def test_reject_unaligned_or_invalid_shapes(self):
        rgb = torch.zeros(3, 8, 8)
        for label in (rgb, rgb[0], rgb[:1, :7]):
            with self.assertRaises(ValueError):
                augment_pair((rgb, rgb, label), random.Random(0), 8)
        with self.assertRaises(ValueError):
            augment_pair((rgb, rgb, rgb[:1]), random.Random(0), 9)

    def test_alignment_is_per_channel_per_pair_and_symmetric(self):
        base = torch.linspace(-1, 1, 32).reshape(1, 1, 4, 8)
        a = base * 0.1 + torch.tensor([0.2, 0.4, 0.6]).view(1, 3, 1, 1)
        b = base * 0.2 + 0.55 + torch.zeros_like(a)
        x, y = align_pair(a, b)
        torch.testing.assert_close(x, y)
        torch.testing.assert_close(x.mean((-1, -2)), ((a + b) / 2).mean((-1, -2)))
        torch.testing.assert_close(align_pair(b, a), (y, x))
        both = align_pair(torch.cat((a, a * 0)), torch.cat((b, b * 0 + 1)))
        for aligned in both:
            torch.testing.assert_close(aligned[:1], x)
            torch.testing.assert_close(aligned[1:], torch.full_like(x, 0.5))

    @unittest.skipUnless(TORCHVISION_AVAILABLE, "requires torchvision")
    def test_single_normalization_for_training_and_inference(self):
        model = SiameseV2(pretrained=False)
        seen = []
        model.encoder.register_forward_pre_hook(
            lambda _, args: seen.append(args[0].detach())
        )
        a = torch.linspace(0, 1, 3 * 64 * 64).reshape(1, 3, 64, 64)
        b = 1 - a
        original = (a.numpy().tobytes(), b.numpy().tobytes())
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        with torch.no_grad():
            for align in (False, True):
                model.align = align
                dates = align_pair(a, b) if align else (a, b)
                expected = (torch.cat(dates) - mean) / std
                seen.clear()
                model.train()(a, b)
                score = model.predict_raw_score_map(a, b)
                self.assertTrue(model.training)
                self.assertEqual(len(seen), 2)
                for observed in seen:
                    torch.testing.assert_close(observed, expected)
                torch.testing.assert_close(score, model.predict_raw_score_map(b, a))
        self.assertEqual(original, (a.numpy().tobytes(), b.numpy().tobytes()))
