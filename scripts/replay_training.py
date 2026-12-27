"""Verify the selected training epoch and replay its full validation sweep offline.

Use the original device and library versions for this exact comparison. CPU
and CUDA kernels can place scores on opposite sides of a grid boundary. For
the recorded epoch 15, CPU replay with batch size 2 selected 0.410 while
the original CUDA run selected 0.411. Replay never changes the saved cutoff.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from ml.provenance import compute_file_sha256
from ml.release import load_release
from ml.siamese_unet import metrics_from_counts, resolve_device
from ml.siamese_v2 import SiameseV2
from ml.train_v2 import checkpoint_rank, load_data, validate

COUNTS = ("tp", "fp", "tn", "fn")


def check_history(record, checkpoint):
    """Reject incomplete runs, inconsistent populations and stale checkpoint files."""
    recipe, rows = record["recipe"], record["history"]
    if not rows or len(rows) != recipe["epochs"]:
        raise ValueError("Incomplete epoch history")
    if any(checkpoint.get(key) != value for key, value in recipe.items()):
        raise ValueError("Checkpoint recipe mismatch")
    population = None
    for epoch, row in enumerate(rows, 1):
        if row["epoch"] != epoch or not math.isfinite(row["train_loss"]):
            raise ValueError("Invalid epoch order or loss")
        if not 0 <= row["grid_average_precision"] <= 1:
            raise ValueError("Invalid PR area")
        cutoff = row["threshold"]
        if not 0 <= cutoff <= 1 or round(cutoff * 1000) / 1000 != cutoff:
            raise ValueError("Off-grid threshold")
        groups = row["groups"]
        sizes = {g: (m["tp"] + m["fn"], m["tn"] + m["fp"]) for g, m in groups.items()}
        if not groups or (population is not None and population != sizes):
            raise ValueError("Validation population changed")
        population = sizes
        for key in COUNTS:
            if sum(m[key] for m in groups.values()) != row["pooled"][key]:
                raise ValueError("Group counts disagree with pooled counts")
        for values in [row["pooled"], *groups.values()]:
            metrics = metrics_from_counts(*(values[k] for k in COUNTS)).model_dump()
            if any(values[k] != v for k, v in metrics.items()):
                raise ValueError("Metrics disagree with counts")
    best = max(rows, key=checkpoint_rank)
    if (
        best["epoch"] != record["best_epoch"]
        or best["epoch"] != checkpoint["best_epoch"]
        or best["threshold"] != checkpoint["raw_threshold"]
    ):
        raise ValueError("Checkpoint does not match the winning epoch and threshold")
    return best


def replay(archive, run, device):
    record = json.loads((run / "training.json").read_text(encoding="utf-8"))
    recipe = record["recipe"]
    if (
        recipe["archive_sha256"] != load_release().archive_sha256
        or recipe["architecture"] != SiameseV2.architecture
    ):
        raise ValueError("Unexpected archive or architecture")
    path = run / "selected.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    winner = check_history(record, checkpoint)
    (dataset,) = load_data(archive, ("val",))
    model = SiameseV2(pretrained=False, align=recipe["align"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    if device == "cuda":
        model.to(memory_format=torch.channels_last)
    result = validate(model, dataset, device, recipe["batch_size"])
    for key in ("threshold", "pooled", "grid_average_precision"):
        if result[key] != winner[key]:
            raise ValueError(f"Validation replay mismatch in {key}")
    if result["groups"].keys() != winner["groups"].keys():
        raise ValueError("Unexpected validation groups")
    for group, logged in winner["groups"].items():
        if any(result["groups"][group][key] != value for key, value in logged.items()):
            raise ValueError(f"Validation replay mismatch in {group}")
    return {
        "checkpoint_sha256": compute_file_sha256(path),
        "epoch": winner["epoch"],
        "validation_pairs": len(dataset),
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(6)
    print(
        json.dumps(
            replay(args.archive, args.run, resolve_device(args.device)),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
