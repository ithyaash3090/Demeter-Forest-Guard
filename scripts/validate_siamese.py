"""Replay Siamese checkpoints on the pinned validation split only."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader

from ml.compare_change_maps import load_siamese_checkpoint
from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.evaluation import _ManifestPairDataset
from ml.provenance import compute_file_sha256
from ml.release import load_release
from ml.validation_grid import histogram, select


@torch.inference_mode()
def replay(dataset, checkpoint):
    model = load_siamese_checkpoint(checkpoint, device="cpu")
    groups = {}
    for pair, (a, b, y) in zip(dataset.pairs, DataLoader(dataset, batch_size=1), strict=True):
        scores = model.predict_raw_score_map(a, b)
        counts = histogram(scores.numpy(), y.numpy())
        groups[pair.group_id] = groups.get(pair.group_id, 0) + counts
    return {
        "checkpoint_sha256": compute_file_sha256(checkpoint),
        "parameters": sum(p.numel() for p in model.parameters()),
        **select(groups, split="val"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    if compute_file_sha256(args.archive) != load_release().archive_sha256:
        raise ValueError("Expected the pinned Forest-Change archive")
    manifest = load_group_isolated_forest_change_manifest(args.archive)
    with ZipFile(args.archive) as source:
        dataset = _ManifestPairDataset(manifest.splits["val"], source.read)
        for checkpoint in args.checkpoints:
            print(json.dumps(replay(dataset, checkpoint)), flush=True)


if __name__ == "__main__":
    main()
