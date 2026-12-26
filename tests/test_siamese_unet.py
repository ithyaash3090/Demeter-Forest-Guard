"""Unit tests for the PyTorch Siamese U-Net (shared ResNet-34) pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ml.config import default_ml_config
from ml.siamese_unet import (
    TORCH_AVAILABLE,
    TORCHVISION_AVAILABLE,
    TrainingConfig,
    compute_binary_metrics,
    ensure_dataset_permitted,
    metrics_from_counts,
    run_training_pipeline,
)

if TORCH_AVAILABLE:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from ml.siamese_unet import BCEDiceLoss, SiameseUNetResNet34


class SiameseUNetGuardrailTests(unittest.TestCase):
    def test_forest_change_is_permitted_for_training_and_eval(self) -> None:
        cfg = default_ml_config()
        ensure_dataset_permitted(cfg, "Forest-Change", purpose="training")
        ensure_dataset_permitted(cfg, "Forest-Change", purpose="evaluation")

    def test_jl1_cd_trees_is_blocked_by_permission_gate(self) -> None:
        cfg = default_ml_config()
        with self.assertRaises(PermissionError):
            ensure_dataset_permitted(cfg, "JL1-CD-Trees", purpose="training")
        with self.assertRaises(PermissionError):
            ensure_dataset_permitted(cfg, "JL1-CD-Trees", purpose="evaluation")

    def test_unknown_dataset_is_blocked(self) -> None:
        cfg = default_ml_config()
        with self.assertRaises(PermissionError):
            ensure_dataset_permitted(cfg, "Unknown-Dataset", purpose="training")

    def test_metrics_from_counts_and_binary_grids(self) -> None:
        metrics = compute_binary_metrics(
            predictions=[[True, False], [True, False]],
            targets=[[True, True], [False, False]],
        )
        self.assertEqual((metrics.tp, metrics.fp, metrics.tn, metrics.fn), (1, 1, 1, 1))
        self.assertAlmostEqual(metrics.iou, 1 / 3, places=6)
        self.assertAlmostEqual(metrics.precision, 0.5, places=6)
        self.assertAlmostEqual(metrics.recall, 0.5, places=6)
        self.assertAlmostEqual(metrics.f1, 0.5, places=6)
        self.assertAlmostEqual(metrics.false_positive_rate, 0.5, places=6)

        zero_metrics = metrics_from_counts(0, 0, 0, 0)
        self.assertEqual(zero_metrics.iou, 0.0)
        self.assertEqual(zero_metrics.f1, 0.0)
        self.assertEqual(zero_metrics.false_positive_rate, 0.0)

    def test_fallback_result_when_torch_unavailable(self) -> None:
        cfg = default_ml_config()
        with mock.patch("ml.siamese_unet.TORCH_AVAILABLE", False):
            result = run_training_pipeline(
                train_loader=[],
                val_loader=[],
                ml_config=cfg,
                train_config=TrainingConfig(epochs=1, device="cpu"),
                dataset_id="Forest-Change",
            )
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.model_name, "rgb_diff_baseline")
        self.assertEqual(result.score_type, "raw_change_score")
        self.assertFalse(result.confidence_available)
        self.assertIsNotNone(result.fallback_reason)

    def test_pipeline_blocks_unpermitted_dataset_before_training(self) -> None:
        cfg = default_ml_config()
        with self.assertRaises(PermissionError):
            run_training_pipeline(
                train_loader=[],
                val_loader=[],
                ml_config=cfg,
                train_config=TrainingConfig(epochs=1, device="cpu"),
                dataset_id="JL1-CD-Trees",
            )


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
    "PyTorch and torchvision are required for SiameseUNetResNet34 model tests",
)
class SiameseUNetTorchTests(unittest.TestCase):
    def _make_loader(self, num_samples: int = 2, size: int = 64) -> DataLoader:
        torch.manual_seed(0)
        before = torch.rand(num_samples, 3, size, size)
        after = torch.rand(num_samples, 3, size, size)
        mask = (torch.rand(num_samples, 1, size, size) > 0.7).float()
        return DataLoader(TensorDataset(before, after, mask), batch_size=2)

    def test_forward_shape_and_weight_sharing(self) -> None:
        model = SiameseUNetResNet34(in_channels=3, pretrained_encoder=False)
        self.assertTrue(model.shared_weights)
        before = torch.rand(2, 3, 64, 64)
        after = torch.rand(2, 3, 64, 64)
        logits = model(before, after)
        self.assertEqual(tuple(logits.shape), (2, 1, 64, 64))

        scores = model.predict_raw_score_map(before, after)
        self.assertEqual(tuple(scores.shape), (2, 1, 64, 64))
        self.assertGreaterEqual(float(scores.min().item()), 0.0)
        self.assertLessEqual(float(scores.max().item()), 1.0)

        # Symmetry check: |f(a) - f(b)| == |f(b) - f(a)|
        self.assertTrue(
            torch.allclose(
                model.predict_raw_score_map(before, after),
                model.predict_raw_score_map(after, before),
                atol=1e-5,
            )
        )

    def test_misaligned_inputs_raise_value_error(self) -> None:
        model = SiameseUNetResNet34(in_channels=3, pretrained_encoder=False)
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 64, 64), torch.rand(1, 3, 32, 32))

    def test_bce_dice_loss_returns_scalar(self) -> None:
        criterion = BCEDiceLoss(dice_weight=0.5)
        logits = torch.randn(2, 1, 32, 32)
        targets = (torch.rand(2, 1, 32, 32) > 0.5).float()
        loss = criterion(logits, targets)
        self.assertEqual(loss.ndim, 0)
        self.assertGreaterEqual(float(loss.item()), 0.0)

    def test_end_to_end_cpu_training_and_checkpoint_save(self) -> None:
        train_loader = self._make_loader(num_samples=2, size=64)
        val_loader = self._make_loader(num_samples=2, size=64)
        test_loader = self._make_loader(num_samples=2, size=64)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "siamese_unet.pt"
            result = run_training_pipeline(
                train_loader,
                val_loader,
                test_loader=test_loader,
                dataset_id="Forest-Change",
                train_config=TrainingConfig(
                    epochs=1,
                    learning_rate=1e-3,
                    device="cpu",
                    pretrained_encoder=False,
                    checkpoint_path=str(ckpt),
                ),
            )
            self.assertTrue(ckpt.exists())
            self.assertEqual(result.checkpoint_path, str(ckpt))

        self.assertFalse(result.fallback_used)
        self.assertEqual(result.model_name, "siamese_unet_resnet34")
        self.assertEqual(result.score_type, "raw_change_score")
        self.assertFalse(result.confidence_available)
        self.assertTrue(result.shared_weights)
        self.assertEqual(len(result.history), 1)
        self.assertEqual(result.best_epoch, 1)
        self.assertIsNotNone(result.eval_metrics)
        assert result.eval_metrics is not None
        self.assertGreaterEqual(result.eval_metrics.iou, 0.0)
        self.assertLessEqual(result.eval_metrics.iou, 1.0)


if __name__ == "__main__":
    unittest.main()
