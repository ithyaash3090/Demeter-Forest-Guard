"""Controlled CPU loss trials on the pinned Forest-Change training split."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml import evaluation as ev
from ml import siamese_unet as net
from ml.provenance import compute_file_sha256

SEED = 42
VARIANTS = {
    "baseline": None,
    "positive_2": 2.0,
    "positive_4": 4.0,
    "hard_negative": None,
}
RELEASE = json.loads(Path(__file__).with_name("forest_change_v1.json").read_text())


def mining_mask(logits, targets, generator):
    """Keep positives, the hardest 3 negatives per positive and 1% of the rest."""
    keep = targets.flatten() >= 0.5
    negatives = (~keep).nonzero().flatten()
    count = min(3 * int(keep.sum()), negatives.numel())
    if count:
        # Negative BCE increases monotonically with the logit.
        order = (
            logits.detach().flatten()[negatives].argsort(descending=True, stable=True)
        )
        keep[negatives[order[:count]]] = True
        negatives = negatives[order[count:]]
    sample = (negatives.numel() + 99) // 100
    indices = torch.randperm(negatives.numel(), generator=generator)[:sample]
    keep[negatives[indices]] = True
    return keep.view_as(targets)


class HardNegativeLoss(net.BCEDiceLoss):
    def __init__(self, seed=SEED):
        super().__init__()
        self.generator = torch.Generator().manual_seed(seed)

    def forward(self, logits, targets):
        if self.training:
            keep = mining_mask(logits, targets, self.generator)
            return super().forward(logits[keep], targets[keep])
        return super().forward(logits, targets)


def load_inputs(path):
    cfg = ev.default_ml_config()
    for purpose in ("training", "evaluation"):
        net.ensure_dataset_permitted(cfg, RELEASE["dataset_id"], purpose=purpose)
    if compute_file_sha256(path) != RELEASE["archive_sha256"]:
        raise ValueError("Expected the pinned Forest-Change archive")
    splits = ev.load_group_isolated_forest_change_manifest(path).splits
    with ZipFile(path) as archive:
        train = ev._ManifestPairDataset(splits["train"], archive.read)
        val = ev._ManifestPairDataset(splits["val"], archive.read)
    small = []
    for a, b, mask in DataLoader(train, batch_size=8):
        images = torch.nn.functional.interpolate(
            torch.cat([a, b]), size=128, mode="area"
        )
        labels = torch.nn.functional.interpolate(mask, size=128, mode="nearest")
        small.extend(zip(*images.chunk(2), labels))
    return small, DataLoader(val, batch_size=2), [p.group_id for p in splits["val"]]


def trial(name, train, val):
    torch.manual_seed(SEED)
    model = net.SiameseUNetResNet34()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss = (
        HardNegativeLoss()
        if name == "hard_negative"
        else net.BCEDiceLoss(pos_weight=VARIANTS[name])
    )
    loader = DataLoader(
        train, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(SEED)
    )
    mean_loss = net.train_one_epoch(model, loader, optimizer, loss, "cpu")
    print(name, "training loss", mean_loss, flush=True)
    scores, labels = ev._collect_siamese_pair_scores(model, val, "cpu")
    return mean_loss, scores, labels


def summarize(scores, labels, groups):
    """Maximize recall under the pooled validation cap, excluding boundary ties."""
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=bool)
    if (
        scores.shape != labels.shape
        or len(groups) != len(labels)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected aligned finite scores, labels and group IDs")
    background = scores[~labels]
    if not background.size:
        raise ValueError("Validation FPR requires unchanged pixels")
    budget = background.size * 12 // 1000
    boundary = background.size - budget - 1
    background.partition(boundary)
    threshold = float(np.nextafter(background[boundary], np.float32(np.inf)))
    predictions = scores >= threshold

    def counts(indices):
        pred, true = predictions[indices], labels[indices]
        tp = int(np.count_nonzero(pred & true))
        fp = int(pred.sum()) - tp
        fn = int(true.sum()) - tp
        metrics = net.metrics_from_counts(tp, fp, true.size - tp - fp - fn, fn)
        return dict(**metrics.model_dump(), pairs=len(true), fp_per_pair=fp / len(true))

    groups = np.asarray(groups)
    return {
        "raw_threshold": threshold,
        "pooled": counts(slice(None)),
        "groups": {str(g): counts(groups == g) for g in np.unique(groups)},
    }


def select_loss(results):
    """Annotate each run and return the best eligible loss at the shared cap."""
    base = results["baseline"]["pooled"]
    positives = base["tp"] + base["fn"]
    if not positives:
        raise ValueError("Validation recall requires changed pixels")
    eligible = []
    for name, row in results.items():
        metrics = row["pooled"]
        if metrics["tp"] + metrics["fn"] != positives or (
            metrics["tn"] + metrics["fp"] != base["tn"] + base["fp"]
        ):
            raise ValueError("Validation pixel totals changed between runs")
        if metrics["fp"] * 1000 > 12 * (metrics["fp"] + metrics["tn"]):
            raise ValueError("Validation FPR ceiling exceeded")
        gain = (metrics["tp"] - base["tp"]) / positives
        row["recall_gain"] = gain
        # Same positives in all arms. Compare F1 without rounding.
        preserves_f1 = metrics["tp"] * (positives + base["fp"]) >= base["tp"] * (
            positives + metrics["fp"]
        )
        row["meets_target"] = gain >= 0.04 and preserves_f1
        if row["meets_target"]:
            eligible.append((gain, metrics["f1"], name))
    return max(eligible)[2] if eligible else "baseline"


def report(results):
    return {
        "dataset_revision": RELEASE["dataset_revision"],
        "archive_sha256": RELEASE["archive_sha256"],
        "split_counts": RELEASE["split_counts"],
        "evaluation_split": "val",
        "score_type": "raw_change_score",
        "confidence_available": False,
        "fpr_ceiling": 0.012,
        "seed": SEED,
        "torch": str(torch.__version__),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "model": "SiameseUNetResNet34 from scratch",
        "optimizer": "AdamW lr=0.0001 weight_decay=0.0001",
        "epochs": 1,
        "checkpoint": "final epoch",
        "augmentation": "none",
        "dice_weight": 0.5,
        "mining": "per batch, 3 negatives per positive plus 1% of remainder, rounded up",
        "threshold_rule": "lowest float32 cutoff meeting pooled validation FPR cap (>=)",
        "train_size": [128, 128],
        "validation_size": "native",
        "batch_size": 8,
        "validation_batch_size": 2,
        "selected_loss": select_loss(results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    train, val, groups = load_inputs(args.archive)
    reference = None
    results = {}
    for name in VARIANTS:
        loss, scores, labels = trial(name, train, val)
        labels = np.asarray(labels, dtype=bool)
        if reference is None:
            reference = labels
        elif not np.array_equal(labels, reference):
            raise ValueError("Validation masks changed between runs")
        results[name] = dict(train_loss=loss, **summarize(scores, labels, groups))
    out = Path("build/loss_comparison.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report(results), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
