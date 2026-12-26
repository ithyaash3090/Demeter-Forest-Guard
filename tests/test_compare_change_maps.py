"""Unit tests for side-by-side Siamese U-Net vs. RGB difference change-score maps."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ml.change_map_contract import ChangeMapGrid
from ml.compare_change_maps import (
    compare_change_maps,
    compare_multidate_sequence,
    compute_siamese_change_map,
)
from ml.siamese_unet import TORCH_AVAILABLE, TORCHVISION_AVAILABLE, TrainingConfig, run_training_pipeline

if TORCH_AVAILABLE:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from ml.siamese_unet import SiameseUNetResNet34


def _make_solid_rgb(width: int, height: int, color: tuple[int, int, int]) -> list[list[list[int]]]:
    return [[list(color) for _ in range(width)] for _ in range(height)]


class CompareChangeMapsGuardrailTests(unittest.TestCase):
    def test_rgb_fallback_when_torch_unavailable(self) -> None:
        before = _make_solid_rgb(4, 4, (0, 120, 0))
        after = _make_solid_rgb(4, 4, (255, 120, 0))
        after[0][0] = [0, 120, 0]
        valid_mask = [[True] * 4 for _ in range(4)]
        valid_mask[0][0] = False

        with mock.patch("ml.compare_change_maps.TORCH_AVAILABLE", False):
            comparison = compare_change_maps(
                before,
                after,
                case_id="BR051",
                pair_label="A->B",
                valid_mask=valid_mask,
                rgb_threshold=0.5,
            )

        self.assertEqual(comparison.case_id, "BR051")
        self.assertEqual(comparison.pair_label, "A->B")
        self.assertEqual(comparison.score_type, "raw_change_score")
        self.assertFalse(comparison.confidence_available)
        self.assertFalse(comparison.siamese_available)
        self.assertIsNone(comparison.siamese_unet)
        self.assertIsNone(comparison.agreement)
        self.assertIsNotNone(comparison.siamese_unavailable_reason)
        self.assertEqual(comparison.rgb_diff.valid_pixel_count, 15)
        self.assertEqual(comparison.rgb_diff.changed_pixel_count, 15)

    def test_misaligned_grid_and_contract_size_raise_value_error(self) -> None:
        before = _make_solid_rgb(4, 4, (10, 20, 30))
        after_bad = _make_solid_rgb(4, 3, (10, 20, 30))
        with self.assertRaises(ValueError):
            compare_change_maps(before, after_bad)

        grid = ChangeMapGrid(crs="EPSG:32721", size=(8, 8), pixel_size_m=10.0)
        with self.assertRaises(ValueError):
            compare_change_maps(before, before, grid=grid)

    def test_all_invalid_mask_leaves_changed_fraction_none(self) -> None:
        before = _make_solid_rgb(4, 4, (0, 0, 0))
        after = _make_solid_rgb(4, 4, (255, 255, 255))
        empty_mask = [[False] * 4 for _ in range(4)]

        with mock.patch("ml.compare_change_maps.TORCH_AVAILABLE", False):
            comparison = compare_change_maps(before, after, valid_mask=empty_mask)

        self.assertEqual(comparison.rgb_diff.valid_pixel_count, 0)
        self.assertIsNone(comparison.rgb_diff.changed_fraction)


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
    "PyTorch and torchvision are required for Siamese U-Net comparison tests",
)
class CompareChangeMapsTorchTests(unittest.TestCase):
    def test_side_by_side_comparison_and_agreement_metrics(self) -> None:
        model = SiameseUNetResNet34(in_channels=3, pretrained_encoder=False)
        before = _make_solid_rgb(32, 32, (20, 110, 30))
        after = _make_solid_rgb(32, 32, (20, 110, 30))
        for y in range(16):
            for x in range(16):
                after[y][x] = [240, 240, 240]

        valid_mask = [[True] * 32 for _ in range(32)]
        valid_mask[0][0] = False

        comparison = compare_change_maps(
            before,
            after,
            case_id="para_hotspot_xingu",
            pair_label="A->B",
            grid=ChangeMapGrid(crs="EPSG:32722", size=(32, 32), pixel_size_m=10.0),
            valid_mask=valid_mask,
            siamese_model=model,
            device="cpu",
        )

        self.assertTrue(comparison.siamese_available)
        self.assertIsNotNone(comparison.siamese_unet)
        self.assertIsNotNone(comparison.agreement)
        assert comparison.siamese_unet is not None
        assert comparison.agreement is not None

        self.assertEqual(comparison.score_type, "raw_change_score")
        self.assertFalse(comparison.confidence_available)
        self.assertFalse(comparison.siamese_unet.confidence_available)
        self.assertEqual(comparison.siamese_unet.width, 32)
        self.assertEqual(comparison.siamese_unet.height, 32)
        self.assertEqual(comparison.siamese_unet.valid_pixel_count, 32 * 32 - 1)
        self.assertEqual(comparison.agreement.valid_pixel_count, 32 * 32 - 1)
        self.assertEqual(
            comparison.agreement.both_changed_count
            + comparison.agreement.rgb_only_changed_count
            + comparison.agreement.siamese_only_changed_count
            + comparison.agreement.both_unchanged_count,
            comparison.agreement.valid_pixel_count,
        )
        self.assertGreaterEqual(comparison.agreement.mask_iou, 0.0)
        self.assertLessEqual(comparison.agreement.mask_iou, 1.0)
        self.assertGreaterEqual(comparison.agreement.mask_agreement_rate, 0.0)
        self.assertLessEqual(comparison.agreement.mask_agreement_rate, 1.0)

    def test_checkpoint_loading_and_multidate_sequence(self) -> None:
        torch.manual_seed(0)
        before_t = torch.rand(2, 3, 32, 32)
        after_t = torch.rand(2, 3, 32, 32)
        mask_t = (torch.rand(2, 1, 32, 32) > 0.7).float()
        loader = DataLoader(TensorDataset(before_t, after_t, mask_t), batch_size=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "siamese.pt"
            run_training_pipeline(
                loader,
                loader,
                dataset_id="Forest-Change",
                train_config=TrainingConfig(
                    epochs=1,
                    device="cpu",
                    pretrained_encoder=False,
                    checkpoint_path=str(ckpt),
                ),
            )

            date_a = _make_solid_rgb(32, 32, (10, 100, 20))
            date_b = _make_solid_rgb(32, 32, (200, 200, 200))
            date_c = _make_solid_rgb(32, 32, (220, 220, 220))

            single = compute_siamese_change_map(
                date_a, date_b, checkpoint_path=ckpt, device="cpu"
            )
            self.assertEqual(single.model_name, "siamese_unet_resnet34")
            self.assertFalse(single.confidence_available)

            seq = compare_multidate_sequence(
                "BR012",
                date_a,
                date_b,
                date_c,
                checkpoint_path=ckpt,
                device="cpu",
            )
            self.assertEqual(seq.case_id, "BR012")
            self.assertEqual(seq.baseline_to_observation.pair_label, "A->B")
            self.assertIsNotNone(seq.baseline_to_followup)
            assert seq.baseline_to_followup is not None
            self.assertEqual(seq.baseline_to_followup.pair_label, "A->C")
            self.assertTrue(seq.baseline_to_followup.siamese_available)
