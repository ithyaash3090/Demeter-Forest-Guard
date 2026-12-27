"""Offline compatibility and spatial invariants for the optional v2 model."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ml import siamese_unet as net
from ml.compare_change_maps import load_siamese_checkpoint

if net.TORCH_AVAILABLE and net.TORCHVISION_AVAILABLE:
    import torch

    from ml.siamese_v2 import SiameseV2


@unittest.skipUnless(net.TORCH_AVAILABLE and net.TORCHVISION_AVAILABLE, "Requires torch/vision")
class SiameseV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_swap_and_output_geometry(self):
        model = SiameseV2()
        for height, width in ((65, 93), (480, 480)):
            a, b = torch.rand(2, 1, 3, height, width)
            scores = model.predict_raw_score_map(a, b)
            self.assertEqual(scores.shape, (1, 1, height, width))
            torch.testing.assert_close(scores, model.predict_raw_score_map(b, a))
            self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            model(a, b[..., :-1])

    def test_gradients_reach_both_dates_and_branches(self):
        model = SiameseV2()
        a, b = [torch.rand(2, 3, 65, 67, requires_grad=True) for _ in range(2)]
        model(a, b).square().mean().backward()
        for x in (a, b, model.encoder.stem[0].weight, model.edges[0].weight,
                  model.fusions[0].attention[3].bias, model.context[1][0].weight):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_offline_legacy_and_v2_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "torch.hub.load_state_dict_from_url", side_effect=AssertionError("download")
        ):
            path = Path(tmp) / "weights.pt"
            legacy = net.SiameseUNetResNet34()
            torch.save(legacy.state_dict(), path)
            restored = load_siamese_checkpoint(path, device="cpu")
            self.assertIsInstance(restored, net.SiameseUNetResNet34)
            torch.testing.assert_close(restored.head[-1].weight, legacy.head[-1].weight)
            del legacy, restored
            batch = [(torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64),
                      torch.zeros(2, 1, 64, 64))]
            result = net.run_training_pipeline(
                batch, batch, train_config=net.TrainingConfig(
                    architecture="siamese_unet_v2", device="cpu", checkpoint_path=str(path)
                )
            )
            restored = load_siamese_checkpoint(path, device="cpu")
            self.assertIsInstance(restored, SiameseV2)
            self.assertFalse(restored.training)
            self.assertEqual(result.provenance.model_version, restored.model_version)

    def test_bad_metadata(self):
        for payload in ({"architecture": "v9"}, {"architecture": "siamese_unet_v2"},
                        {"model_version": "unknown"}):
            with patch("torch.load", return_value=payload), self.assertRaises(ValueError):
                load_siamese_checkpoint("bad.pt", device="cpu")
