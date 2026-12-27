"""Recount the research queue and audit where mapped clearing drops out of evaluation."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from imagery.forest_indices import export_indices
from imagery.forest_radar import comparable, risk
from imagery.forest_sources import catalog
from imagery.forest_stack import compute_stack
from scripts.forest_bundle import digest


def exclusions(reference, forest, rules):
    """Count only the first failed rule per reference pixel."""
    remaining = reference.copy()
    counts = {}
    for name, passes in rules.items():
        counts["excluded_" + name] = int((remaining & ~passes).sum())
        remaining &= passes
    if not np.array_equal(remaining, reference & forest):
        raise ValueError("Baseline rules disagree with forest mask")
    return counts


def breakdown(reference, forest, observed, ambiguous, flags, overlap):
    """Assign every positive reference pixel to exactly one stage."""
    eligible = reference & forest & observed & ~ambiguous
    missed = eligible & ~flags
    return {
        "mapped": int(reference.sum()),
        "outside_baseline": int((reference & ~forest).sum()),
        "obscured": int((reference & forest & ~observed).sum()),
        "ambiguous": int((reference & forest & observed & ambiguous).sum()),
        "flagged_reference": int((eligible & flags).sum()),
        "missed_with_overlap": int((missed & overlap).sum()),
        "missed_without_overlap": int((missed & ~overlap).sum()),
    }


def audit(bundle, data, previous=None):
    index = json.loads((bundle / "index.json").read_text())
    sites = catalog(data)
    rows = []
    test = Counter()
    for key, row in index["sites"].items():
        folder = bundle / key
        report = json.loads((folder / "report.json").read_text(encoding="utf8"))
        if digest(folder / "report.json") != row["sha256"]:
            raise ValueError("Report digest mismatch " + key)
        if previous:
            prior = json.loads(
                (previous / key / "report.json").read_text(encoding="utf8")
            )
            if (
                prior["model_sha256"] != report["model_sha256"]
                or prior["rgb"] != report["rgb"]
                or prior["metrics"]
                != {
                    k: v
                    for k, v in report["metrics"].items()
                    if k != "crosscheck" or k in prior["metrics"]
                }
                or any(
                    report["layers"].get(k) != h
                    for k, h in prior["layers"].items()
                    if k not in ("vv", "vh")
                )
            ):
                raise ValueError("Prior evidence changed " + key)
        shape = tuple(report["grid"]["size"][::-1])

        def read(name, folder=folder, shape=shape, report=report):
            if name not in report["layers"]:
                return np.zeros(shape, bool)
            p = folder / (name + ".png")
            if digest(p) != report["layers"][name]:
                raise ValueError("Changed image " + str(p))
            with Image.open(p) as img:
                return np.array(img.getchannel("A")) > 0

        flags = read("loss")
        overlap = read("crosscheck")
        stack = data / "forest" / key / "stack.npz"
        if digest(stack) != report["stack_sha256"]:
            raise ValueError("Changed evaluation inputs " + key)
        with np.load(stack) as d:
            observed = d["okB"] & d["okC"]
            eligible = observed & d["forest"]
            if row["loss"] is not None:
                a, b, c = map(read, ("alerts", "glad", "radd"))
                expected = ((a & b) | (a & c) | (b & c)) & eligible & ~flags
                if (
                    not np.array_equal(expected, overlap)
                    or int(overlap.sum()) != row["crosscheck"]
                ):
                    raise ValueError("Overlap differs from feed masks " + key)
            rebuilt, rules = compute_stack(data, key, sites[key])
            if any(
                not np.array_equal(d[k], v, equal_nan=True) for k, v in rebuilt.items()
            ):
                raise ValueError("Raw inputs disagree with stack " + key)
            stats = {}
            if key.startswith("BR"):
                stats = breakdown(
                    d["label"], d["forest"], observed, d["unknown"], flags, overlap
                )
                stats.update(exclusions(d["label"], d["forest"], rules))
                if report["split"] == "test":
                    test.update(stats)
        ctx = report["context"]
        root = data / "forest" / key
        region = root.parent / sites[key]["group"]
        for name, checksum in report["inputs"].items():
            base = (
                root
                if name in ("height.npy", "geometry.json", "radar.json", "radar.npz")
                or ("/" in name and name.endswith(".tif"))
                else region
            )
            if digest(base / name) != checksum:
                raise ValueError("Changed source " + key + " " + name)
        if "radar" in ctx:
            with np.load(root / "radar.npz") as arrays:
                ok = comparable(arrays, risk(np.load(root / "height.npy")))
                if ok is None or int(ok.sum()) != ctx["radar"]["usable"]:
                    raise ValueError("Radar support differs " + key)
                for channel in ("vv", "vh"):
                    if np.any(read(channel) & ~ok):
                        raise ValueError("Unsupported radar pixels " + key)
        export_indices(
            folder / "indices.tif", report["grid"], rebuilt, report["frames"]
        )
        for role in "ABC":
            if int(rebuilt["ok" + role].sum()) != ctx["clear_pixels"][role]:
                raise ValueError("Clear pixels differ " + key)
        if (
            int((rebuilt["okA"] & rebuilt["okB"] & rebuilt["okC"]).sum())
            != ctx["clear_pixels"]["joint"]
        ):
            raise ValueError("Joint coverage differs " + key)
        for layer in ("protected", "indigenous"):
            if int(read(layer).sum()) != ctx[layer]["pixels"]:
                raise ValueError("Boundary overlay mismatch " + key)
        rows.append(
            dict(
                site=key,
                group=sites[key]["group"],
                indices_sha256=digest(folder / "indices.tif"),
                **{
                    role + "_source": json.loads(
                        (region / role / "item.json").read_text()
                    )["id"]
                    for role in "ABC"
                },
                **{
                    r + "_date": f["acquired"]
                    for r, f in zip("ABC", report["frames"], strict=True)
                },
                **{r + "_clear": count for r, count in ctx["clear_pixels"].items()},
                protected_px=ctx["protected"]["pixels"],
                indigenous_px=ctx["indigenous"]["pixels"],
                modis_points=None if ctx["modis"] is None else len(ctx["modis"]),
                modis_missing="|".join(map(str, ctx.get("modis_missing", []))),
                radar_px=ctx.get("radar", {}).get("usable"),
                split=report["split"],
                queue=row["status"],
                forest_px=row["baseline"],
                usable_px=row["usable"],
                model_px=row["loss"],
                overlap_px=row["crosscheck"],
                deter_types="|".join(
                    sorted({v["name"] for v in ctx["alerts"]["records"]})
                ),
                viirs_points=None if ctx["fire"] is None else len(ctx["fire"]),
                **stats,
                evidence=row["sha256"],
            )
        )
    with (bundle / "audit.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    expected = index["evaluation"]["test"]
    if (
        test["flagged_reference"] != expected["tp"]
        or test["missed_with_overlap"] + test["missed_without_overlap"]
        != expected["fn"]
    ):
        raise ValueError("Held-out results differ from evaluation")
    print("Sites", len(rows), "held-out mapped pixels", dict(test))
    print(
        "Empty model mask with overlap",
        [
            (r["site"], r["overlap_px"], r["deter_types"], r["viirs_points"])
            for r in rows
            if r["model_px"] == 0 and r["overlap_px"]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    audit(args.bundle, args.data, args.previous)
