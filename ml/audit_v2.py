"""Verify the v2 candidate report independently of CUDA, training data and weights."""

import json
import re
from pathlib import Path

from ml.provenance import compute_file_sha256
from ml.release import COUNTS, UNET, load_release
from ml.siamese_unet import metrics_from_counts


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_pixels(row, total):
    counts = [row[k] for k in COUNTS]
    require(all(type(n) is int and n >= 0 for n in counts), "Invalid pixel counts")
    require(sum(counts) == total, "Unexpected pixel total")
    require(
        metrics_from_counts(*counts).model_dump()
        == {k: v for k, v in row.items() if k != "grid_average_precision"},
        "Pixel metrics disagree with counts",
    )


def check_validation(block):
    pooled, groups = block["pooled"], block["groups"]
    require(len(groups) == 5, "Expected five validation groups")
    check_pixels(pooled, 49 * 480**2)
    for row in groups.values():
        total = sum(row[k] for k in COUNTS)
        require(total > 0 and total % 480**2 == 0, "Incomplete validation group")
        check_pixels(row, total)
    for key in COUNTS:
        require(
            sum(g[key] for g in groups.values()) == pooled[key], "Bad validation pool"
        )


def check_detector(detector):
    pooled, groups = detector["pooled"], detector["groups"]
    require(
        len(groups) == 3 and pooled["pairs"] == 53,
        "Expected 53 held-out pairs in three groups",
    )
    for row in [pooled, *groups.values()]:
        pixels = row["pixels"]
        total = row["pairs"] * 480**2
        require(
            total > 0 and 0 <= row["zero_overlap_pairs"] <= row["pairs"],
            "Bad pair count",
        )
        check_pixels(pixels, total)
        accuracy = round((pixels["tp"] + pixels["tn"]) / total, 6)
        require(accuracy == row["accuracy"], "Bad pixel accuracy")
        require(
            all(type(v) is int and v >= 0 for v in row["patches"].values()),
            "Bad patch count",
        )
    for key in ("pairs", "zero_overlap_pairs"):
        require(sum(g[key] for g in groups.values()) == pooled[key], "Bad group counts")
    for field, keys in (("pixels", COUNTS), ("patches", pooled["patches"])):
        for key in keys:
            require(
                sum(g[field][key] for g in groups.values()) == pooled[field][key],
                f"Inconsistent {field} totals",
            )


def label_totals(model):
    result = {}
    for name, row in model["groups"].items():
        p, c = row["pixels"], row["patches"]
        result[name] = (
            row["pairs"],
            p["tp"] + p["fn"],
            c["small_detected"] + c["small_missed"],
            c["large_detected"] + c["large_missed"],
        )
    return result


def check_pairs(rows, models):
    identities = None
    for name, model in models.items():
        records = rows["models"][name]
        keys = [(r["group"], r["pair"]) for r in records]
        require(len(keys) == len(set(keys)) == 53, "Missing or duplicate test pair")
        if identities is None:
            identities = keys
        require(keys == identities, "Pair order differs between detectors")
        for group, expected in model["groups"].items():
            matched = [r for r in records if r["group"] == group]
            require(len(matched) == expected["pairs"], "Group size mismatch")
            for i, field in enumerate(COUNTS):
                require(
                    sum(r["counts"][i] for r in matched) == expected["pixels"][field],
                    "Pair pixel counts disagree with group",
                )
            for field, count in expected["patches"].items():
                require(
                    sum(r["patches"][field] for r in matched) == count,
                    "Pair patches disagree with group",
                )
            missed = sum(r["counts"][0] == 0 and r["counts"][3] > 0 for r in matched)
            require(missed == expected["zero_overlap_pairs"], "Zero overlap mismatch")


def audit(report, evidence=None):
    reference = load_release()
    old = reference.models[UNET]
    require(
        report["release"] == "forest-change-v2"
        and report["evaluation_split"] == "test"
        and report["threshold_selected_on"] == "validation_only"
        and report["confidence_available"] is False
        and report["score_type"] == "raw_change_score",
        "Invalid score contract",
    )
    for key in (
        "archive_sha256",
        "split_counts",
        "linked_groups",
        "dataset_revision",
        "scope_limitation",
    ):
        require(report[key] == getattr(reference, key), f"Changed {key}")
    require(
        report["v1_checkpoint_sha256"] == old.checkpoint_sha256
        and report["v1_frozen"] == old.metrics.model_dump(),
        "Changed v1 reference",
    )
    for digest in (
        report["pairs_sha256"],
        report["validation_lock_sha256"],
        *(run["checkpoint_sha256"] for run in report["runs"]),
    ):
        require(re.fullmatch("[0-9a-f]{64}", digest), "Invalid digest")
    runs = report["runs"]
    for run in runs:
        check_validation(run["selected"])
        require(
            run["recipe"]["archive_sha256"] == reference.archive_sha256,
            "Changed training data",
        )
    best = max(range(len(runs)), key=lambda i: runs[i]["selected"]["pooled"]["f1"])
    require(report["selected_run"] == best, "Unexpected selected training run")
    check_validation(report["validation"])
    check_validation(report["aligned_rgb_validation"])
    calibration = report["calibration"]
    brier = calibration["group_oof_brier"]
    require(
        all(0 <= v <= 1 for v in brier.values())
        and min(brier, key=brier.get) == calibration["method"],
        "Invalid calibration selection",
    )
    policy = report["validation"]["policy"]
    require(
        policy["views"] in (1, 2, 4, 8)
        and policy["width"] in (1, 5)
        and 0 <= policy["threshold"] <= 1
        and policy["low_ratio"] in (0.8, 1)
        and policy["min_area"] in (1, 32, 96)
        and report["patch_iou"] == 0.25,
        "Invalid inference policy",
    )
    models = report["models"]
    require(set(models) == {"v1_cpu", "v2", "v2_cpu"}, "Missing detector")
    for detector in models.values():
        check_detector(detector)
        require(
            label_totals(detector) == label_totals(models["v1_cpu"]), "Unpaired groups"
        )
        p = detector["pooled"]["pixels"]
        require(
            p["tp"] + p["fn"] == old.metrics.tp + old.metrics.fn, "Changed test labels"
        )
    cpu = report["cpu"]
    require(
        0 <= cpu["pairs_with_differences"] <= min(53, cpu["mask_disagreements"]),
        "Bad CPU disagreement count",
    )
    require(
        (cpu["pairs_with_differences"] == 0) == (cpu["mask_disagreements"] == 0),
        "Inconsistent mask parity",
    )
    if cpu["mask_disagreements"] == 0:
        require(models["v2"] == models["v2_cpu"], "CPU parity contradicted by metrics")
    if evidence is not None:
        for filename, key in (
            ("pairs.json", "pairs_sha256"),
            ("lock.json", "validation_lock_sha256"),
        ):
            require(
                compute_file_sha256(evidence / filename) == report[key],
                f"Changed {filename}",
            )
        lock = json.loads((evidence / "lock.json").read_bytes())
        require(
            all(lock[k] == report[k] for k in lock if k != "calibration"),
            "Lock differs from report",
        )
        rows = json.loads((evidence / "pairs.json").read_bytes())
        check_pairs(rows, models)
        require(
            all(
                lock["calibration"][k] == calibration[k]
                for k in ("method", "group_oof_brier")
            ),
            "Calibration differs from lock",
        )
        deltas = rows["mask_disagreements"]
        require(
            len(deltas) == 53
            and sum(deltas) == cpu["mask_disagreements"]
            and sum(n > 0 for n in deltas) == cpu["pairs_with_differences"],
            "CPU delta mismatch",
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    audit(json.loads(args.report.read_bytes()), args.evidence)
    print("Forest-Change v2 report verified")
