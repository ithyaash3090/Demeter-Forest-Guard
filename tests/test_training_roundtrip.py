"""Exercise the full training/selection loop without an archive or pretrained weights."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ml.siamese_unet import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch

    from ml import train_v2
    from scripts import replay_training

    class TinyPairModel(torch.nn.Module):
        architecture = "fixture"

        def __init__(self, **kwargs):
            super().__init__()
            self.encoder = torch.nn.Linear(1, 1, bias=False)
            self.head = torch.nn.Linear(1, 1, bias=False)
            for layer in (self.encoder, self.head):
                torch.nn.init.ones_(layer.weight)

        def forward(self, before, after):
            return self.head(self.encoder(after - before))

    class ValidationPairs(torch.utils.data.Dataset):
        pairs = tuple(
            SimpleNamespace(split="val", group_id=str(i % 2), pair_id=str(i))
            for i in range(49)
        )

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, index):
            delta = torch.tensor([[[-1.0], [1.0]]])
            return torch.zeros_like(delta), delta, (delta > 0).float()


@unittest.skipUnless(TORCH_AVAILABLE, "requires PyTorch")
class CheckpointRoundTrip(unittest.TestCase):
    def test_full_schedule_keeps_first_tied_epoch_and_replays_weights(self):
        val = ValidationPairs()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            with (
                patch.object(train_v2, "SiameseV2", TinyPairModel),
                patch.object(
                    train_v2, "load_data", return_value=([val[0]], val)
                ) as load,
                patch("builtins.print"),
            ):
                train_v2.train(
                    None,
                    out,
                    device="cpu",
                    augment=False,
                    batch_size=16,
                    epochs=18,
                    lr=0.01,
                    pretrained=False,
                )
            load.assert_called_once_with(None, ("train", "val"))
            log = json.loads((out / "training.json").read_text(encoding="utf-8"))
            saved = torch.load(
                out / "selected.pt", map_location="cpu", weights_only=True
            )
            with (
                patch.object(replay_training, "SiameseV2", TinyPairModel),
                patch.object(
                    replay_training, "load_data", return_value=(val,)
                ) as reload_data,
            ):
                replay = replay_training.replay(None, out, "cpu")
            reload_data.assert_called_once_with(None, ("val",))

        self.assertEqual(len(log["history"]), 18)
        self.assertEqual(log["best_epoch"], 1)
        self.assertEqual(saved["best_epoch"], 1)
        self.assertFalse(saved["amp"])
        for key, value in log["recipe"].items():
            self.assertEqual(saved[key], value)
        for row in log["history"]:
            self.assertEqual(row["pooled"]["tp"], 49)
            self.assertEqual(row["pooled"]["tn"], 49)
            self.assertEqual(row["pooled"]["f1"], 1.0)
            self.assertEqual(set(row["groups"]), {"0", "1"})
        first = log["history"][0]
        self.assertGreater(log["history"][-1]["threshold"], first["threshold"])
        self.assertEqual(saved["raw_threshold"], first["threshold"])
        self.assertEqual(replay["epoch"], 1)
        self.assertEqual(replay["validation_pairs"], 49)
        self.assertEqual(replay["groups"], first["groups"])
