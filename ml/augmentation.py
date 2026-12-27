"""Validation-only Forest-Change augmentation ablation. Run with python -m ml.augmentation."""

import argparse
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader, Dataset

from ml.config import default_ml_config
from ml.dataset_loader import (
    load_group_isolated_forest_change_manifest,
    verify_split_isolation,
)
from ml.evaluation import _ManifestPairDataset
from ml.provenance import compute_file_sha256
from ml.release import load_release
from ml.siamese_unet import (
    BCEDiceLoss,
    SiameseUNetResNet34,
    ensure_dataset_permitted,
    metrics_from_counts,
    train_one_epoch,
)

ARMS = ("none", "geometry", "geometry_colour")


def augment(sample, arm, rng):
    """Draw one spatial transform and one colour mapping for the whole pair."""
    if arm == "none":
        return sample
    if arm not in ARMS:
        raise ValueError(f"Unknown augmentation arm: {arm}")
    dims = rng.choice(((), (-1,), (-2,), (-2, -1)))
    before, after, mask = (x.flip(dims) if dims else x for x in sample)
    if arm == "geometry_colour":
        contrast = rng.uniform(0.9, 1.1)
        brightness = rng.uniform(-0.05, 0.05)

        def adjust(rgb):
            return ((rgb - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)

        before, after = adjust(before), adjust(after)
    return before, after, mask


class TrainingPairs(Dataset):
    """One deterministic training pass, independent of loader order and global RNG."""

    def __init__(self, source, arm, seed):
        if any(pair.split != "train" for pair in source.pairs):
            raise ValueError("Only train pairs may be augmented")
        self.source = source
        self.arm = arm
        self.seed = seed

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        before, after, mask = self.source[index]
        images = interpolate(
            torch.stack((before, after)),
            size=128,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        label = interpolate(mask[None], size=128, mode="nearest-exact")[0]
        rng = random.Random(f"{self.seed}:{index}")
        return augment((images[0], images[1], label), self.arm, rng)


@torch.inference_mode()
def validate(model, validation, device):
    if any(pair.split != "val" for pair in validation.pairs):
        raise ValueError("Expected validation pairs only")
    model.eval()
    counts = defaultdict(lambda: torch.zeros(4, dtype=torch.long))
    groups = iter(pair.group_id for pair in validation.pairs)
    for a, b, mask in DataLoader(validation, batch_size=2):
        scores = model.predict_raw_score_map(a.to(device), b.to(device)).cpu()
        for pred, target in zip(scores >= 0.5, mask.bool()):
            # Binary codes 00, 01, 10, 11 correspond to TN, FN, FP, TP.
            counts[next(groups)] += torch.bincount(
                (2 * pred.long() + target.long()).flatten(), minlength=4
            )

    def metrics(values):
        tn, fn, fp, tp = values.tolist()
        return metrics_from_counts(tp, fp, tn, fn).model_dump()

    per_group = {key: metrics(value) for key, value in counts.items()}
    return {
        "pooled": metrics(sum(counts.values())),
        "groups": per_group,
        "mean_group_f1": mean(
            2 * row["tp"] / max(1, 2 * row["tp"] + row["fp"] + row["fn"])
            for row in per_group.values()
        ),
    }


def compare(result, baseline):
    """Apply both validation gates before rounding for display."""

    def fpr(row):
        counts = row["pooled"]
        return counts["fp"] / max(1, counts["fp"] + counts["tn"])

    gain = result["mean_group_f1"] - baseline["mean_group_f1"]
    increase = fpr(result) - fpr(baseline)
    return {
        "delta_mean_f1": gain,
        "delta_fpr": increase,
        "meets_target": gain >= 0.02 and increase <= 0.002,
    }


def run(archive, seed=42, device="cpu"):
    digest = compute_file_sha256(archive)
    if digest != load_release().archive_sha256:
        raise ValueError("Expected the pinned Forest-Change archive")
    manifest = load_group_isolated_forest_change_manifest(archive)
    verify_split_isolation(manifest)
    for purpose in ("training", "evaluation"):
        ensure_dataset_permitted(
            default_ml_config(), manifest.dataset_id, purpose=purpose
        )
    with zipfile.ZipFile(archive) as source:
        train = _ManifestPairDataset(manifest.splits["train"], source.read)
        val = _ManifestPairDataset(manifest.splits["val"], source.read)

    results = {}
    for arm in ARMS:
        print(f"Training {arm} on {device}", flush=True)
        torch.manual_seed(seed)
        model = SiameseUNetResNet34().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        loader = DataLoader(
            TrainingPairs(train, arm, seed),
            batch_size=4,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        loss = train_one_epoch(model, loader, optimizer, BCEDiceLoss(), device)
        print(f"Validating {arm}, loss={loss}", flush=True)
        result = validate(model, val, device)
        results[arm] = result
        result["train_loss"] = loss
        result.update(compare(result, results["none"]))
        print(arm, result["pooled"], flush=True)
    return {
        "seed": seed,
        "device": device,
        "torch_version": torch.__version__,
        "archive_sha256": digest,
        "split_counts": manifest.counts,
        "epochs": 1,
        "raw_threshold": 0.5,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("build/augmentation.json"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    report = run(args.archive, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
