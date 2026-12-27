"""Lock a validation-only policy, then compare fixed detectors on Forest-Change."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from scipy.special import expit, logit
from torch.utils.data import DataLoader

from ml.compare_change_maps import load_siamese_checkpoint
from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.evaluation import _ManifestPairDataset
from ml.patch_recall import patch_counts
from ml.postprocess import (
    aligned_rgb,
    calibrated_scores,
    confusion,
    decide,
    grouped_histograms,
    select_policy,
    smooth,
    view_scores,
)
from ml.provenance import compute_file_sha256
from ml.release import UNET, load_release
from ml.siamese_unet import metrics_from_counts, resolve_device
from ml.validation_grid import select


def evaluation_data(archive, split):
    """Check pinned evaluation permission and image-hash isolation before decoding."""
    release = load_release()
    if (
        split not in ("val", "test")
        or compute_file_sha256(archive) != release.archive_sha256
    ):
        raise ValueError("Expected the pinned Forest-Change evaluation archive")
    manifest = load_group_isolated_forest_change_manifest(archive)
    with ZipFile(archive) as source:
        return _ManifestPairDataset(manifest.splits[split], source.read)


def write_new(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(text)


def training_summary(run):
    history = json.loads((run / "training.json").read_text(encoding="utf-8"))
    recipe = history["recipe"]
    if (
        recipe["archive_sha256"] != load_release().archive_sha256
        or len(history["history"]) != recipe["epochs"]
    ):
        raise ValueError("Expected a complete pinned training run")
    best = history["history"][history["best_epoch"] - 1]
    checkpoint = run / "selected.pt"
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (
        payload["best_epoch"] != best["epoch"]
        or payload["raw_threshold"] != best["threshold"]
        or any(payload[k] != v for k, v in recipe.items())
    ):
        raise ValueError("Selected checkpoint disagrees with training record")
    return {
        "recipe": recipe,
        "selected": best,
        "checkpoint_sha256": compute_file_sha256(checkpoint),
    }


@torch.inference_mode()
def lock(archive, runs, output, device, tta=(1, 2, 4, 8)):
    """Only validation labels are decoded. Every candidate is ranked before test."""
    device = resolve_device(device)
    summaries = [training_summary(run) for run in runs]
    winner = max(
        range(len(runs)), key=lambda i: summaries[i]["selected"]["pooled"]["f1"]
    )
    model = load_siamese_checkpoint(runs[winner] / "selected.pt", device=device)
    val = evaluation_data(archive, "val")
    ids = [p.group_id for p in val.pairs]
    scores = defaultdict(list)
    targets, rgb = [], []
    for a, b, y in DataLoader(val, batch_size=4):
        targets.append(y[:, 0].bool().numpy())
        rgb.append(aligned_rgb(a, b)[:, 0].numpy())
        for key, maps in view_scores(model, a.to(device), b.to(device), tta).items():
            scores[key].append(maps[:, 0].cpu().numpy())
    truth = np.concatenate(targets)
    maps = {k: np.concatenate(v) for k, v in scores.items()}
    chosen, trials, calibration = select_policy(maps, truth, ids, split="val")
    baseline = select(grouped_histograms(np.concatenate(rgb), truth, ids), split="val")
    release = load_release()
    settings = {
        "release": "forest-change-v2",
        "dataset_revision": release.dataset_revision,
        "archive_sha256": release.archive_sha256,
        "linked_groups": release.linked_groups,
        "split_counts": release.split_counts,
        "scope_limitation": release.scope_limitation,
        "threshold_selected_on": "validation_only",
        "score_type": "raw_change_score",
        "confidence_available": False,
        "runs": summaries,
        "selected_run": winner,
        "validation": chosen,
        "aligned_rgb_validation": baseline,
        "calibration": calibration,
        "device": device,
        "patch_iou": 0.25,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "trials.json", trials)
    write_new(output / "lock.json", settings)
    print("Selected", runs[winner], chosen["policy"], chosen["pooled"])
    print("Calibration", calibration["method"], calibration["group_oof_brier"])
    print("Lock SHA-256", compute_file_sha256(output / "lock.json"))


def verify_lock(directory, checkpoint, expected):
    path = directory / "lock.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Invalid validation lock digest")
    settings = json.loads(raw)
    release = load_release()
    if (
        settings["release"] != "forest-change-v2"
        or settings["archive_sha256"] != release.archive_sha256
        or settings["threshold_selected_on"] != "validation_only"
        or settings["split_counts"] != release.split_counts
        or settings["linked_groups"] != release.linked_groups
    ):
        raise ValueError("Invalid validation lock")
    chosen = settings["runs"][settings["selected_run"]]
    if compute_file_sha256(checkpoint) != chosen["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from validation lock")
    return settings


def summarize(rows):
    tp, fp, tn, fn = np.sum([r["counts"] for r in rows], axis=0).tolist()
    patches = Counter()
    for row in rows:
        patches.update(row["patches"])
    return {
        "pairs": len(rows),
        "pixels": metrics_from_counts(tp, fp, tn, fn).model_dump(),
        "accuracy": round((tp + tn) / (tp + fp + tn + fn), 6),
        "patches": dict(patches),
        "zero_overlap_pairs": sum(
            row["counts"][0] == 0 and row["counts"][3] > 0 for row in rows
        ),
    }


def aggregate(rows):
    groups = sorted({r["group"] for r in rows})
    return {
        "pooled": summarize(rows),
        "groups": {
            group: summarize([r for r in rows if r["group"] == group])
            for group in groups
        },
    }


def v1_mask(score, reference):
    params = reference.parameters
    z = logit(np.clip(score.astype(float), 1e-6, 1 - 1e-6))
    return expit(params.slope * z + params.intercept) >= reference.decision_threshold


@torch.inference_mode()
def evaluate(archive, checkpoint, v1, directory, digest):
    settings = verify_lock(directory, checkpoint, digest)
    reference = load_release().models[UNET]
    if compute_file_sha256(v1) != reference.checkpoint_sha256:
        raise ValueError("Expected the original v1 checkpoint")
    device = settings["device"]
    model = load_siamese_checkpoint(checkpoint, device=device)
    replay = load_siamese_checkpoint(checkpoint, device="cpu")
    baseline = load_siamese_checkpoint(v1, device="cpu")
    policy = settings["validation"]["policy"]
    views = policy["views"]

    def predict(net, a, b):
        scores = view_scores(net, a, b, (views,))[views][0, 0].cpu().numpy()
        return scores, decide(scores, policy)

    # Exclusive marker prevents accidental repeated test evaluation or tuning in this run.
    (directory / "test.started").touch(exist_ok=False)
    test = evaluation_data(archive, "test")
    rows = defaultdict(list)
    timings, disagreements = [], []
    calibration_error = 0.0
    for pair, (a, b, y) in zip(test.pairs, DataLoader(test, batch_size=1), strict=True):
        truth = y[0, 0].numpy().astype(bool)
        scores, pred = predict(model, a.to(device), b.to(device))
        start = perf_counter()
        _, cpu = predict(replay, a, b)
        timings.append(1000 * (perf_counter() - start))
        disagreements.append(int(np.count_nonzero(cpu != pred)))
        old = v1_mask(baseline.predict_raw_score_map(a, b)[0, 0].numpy(), reference)
        for key, mask in (("v1_cpu", old), ("v2", pred), ("v2_cpu", cpu)):
            rows[key].append(
                {
                    "group": pair.group_id,
                    "pair": pair.pair_id,
                    "counts": confusion(mask, truth).tolist(),
                    "patches": patch_counts(mask, truth, min_iou=settings["patch_iou"]),
                }
            )
        calibrated = calibrated_scores(
            smooth(scores, policy["width"]), settings["calibration"]
        )
        if calibrated is not None:
            calibration_error += float(np.sum((calibrated - truth) ** 2))
    write_new(
        directory / "pairs.json",
        {"models": rows, "mask_disagreements": disagreements, "cpu_ms": timings},
    )
    results = {name: aggregate(data) for name, data in rows.items()}
    metrics = results["v2"]["pooled"]["pixels"]
    total = sum(metrics[k] for k in ("tp", "fp", "tn", "fn"))
    calibration = settings["calibration"]
    report = dict(
        **{k: v for k, v in settings.items() if k != "calibration"},
        validation_lock_sha256=digest,
        pairs_sha256=compute_file_sha256(directory / "pairs.json"),
        evaluation_split="test",
        models=results,
        v1_checkpoint_sha256=reference.checkpoint_sha256,
        v1_parameters=sum(p.numel() for p in baseline.parameters()),
        v1_frozen=reference.metrics.model_dump(),
        calibration={
            "method": calibration["method"],
            "group_oof_brier": calibration["group_oof_brier"],
            "test_brier": calibration_error / total if calibration["curve"] else None,
        },
        cpu={
            "mask_disagreements": sum(disagreements),
            "pairs_with_differences": sum(n > 0 for n in disagreements),
            "threads": torch.get_num_threads(),
            "median_ms": float(np.median(timings)),
            "p95_ms": float(np.percentile(timings, 95)),
        },
    )
    write_new(directory / "forest_change_v2.json", report)
    print("v2", results["v2"]["pooled"], report["cpu"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fit = actions.add_parser(
        "lock", help="Choose model and inference settings on validation"
    )
    fit.add_argument("archive", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("runs", type=Path, nargs="+")
    fit.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    fit.add_argument(
        "--tta", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1, 2, 4, 8]
    )
    test = actions.add_parser("test", help="Evaluate an already locked candidate once")
    test.add_argument("archive", type=Path)
    test.add_argument("checkpoint", type=Path)
    test.add_argument("v1", type=Path)
    test.add_argument("directory", type=Path)
    test.add_argument("--digest", required=True)
    args = vars(parser.parse_args(argv))
    torch.set_num_threads(8)
    action = args.pop("action")
    (lock if action == "lock" else evaluate)(**args)


if __name__ == "__main__":
    main()
