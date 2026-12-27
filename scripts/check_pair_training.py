"""Exercise the v2 input pipeline on the pinned archive without touching test labels."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ml.siamese_unet import BCEDiceLoss, train_one_epoch
from ml.siamese_v2 import AugmentedPairs, SiameseV2
from ml.train_v2 import load_data


def fingerprint(dataset):
    digest = hashlib.sha256()
    for index in range(len(dataset)):
        a, b, mask = dataset[index]
        for x in (a, b, mask):
            digest.update(x.numpy().tobytes())
    return digest.hexdigest()


def check(archive, *, seed=42, align=False):
    train, val = load_data(archive, ("train", "val"))
    original = fingerprint(val)
    torch.manual_seed(seed)
    model = SiameseV2(pretrained=False, align=align)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    pairs = AugmentedPairs(train, seed)
    # Use the same two examples in both epochs to exercise epoch-dependent sampling.
    loader = DataLoader(Subset(pairs, [0, 1]), batch_size=2)
    for epoch in (1, 2):
        pairs.epoch = epoch
        loss = train_one_epoch(model, loader, optimizer, BCEDiceLoss(), "cpu")
        if not torch.isfinite(torch.tensor(loss)):
            raise RuntimeError("Nonfinite training loss")
        print(f"Epoch {epoch}, one CPU batch, loss {loss}", flush=True)
    a, b, mask = val[0]
    score = model.predict_raw_score_map(a[None], b[None])
    reverse = model.predict_raw_score_map(b[None], a[None])
    torch.testing.assert_close(score, reverse)
    if score[0].shape != mask.shape or not torch.isfinite(score).all():
        raise RuntimeError("Expected finite native-resolution predictions")
    if fingerprint(val) != original:
        raise RuntimeError("Validation data changed")
    print(f"Unchanged validation pairs {len(val)}, SHA-256 {original}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    torch.set_num_threads(4)
    check(**vars(parser.parse_args()))
