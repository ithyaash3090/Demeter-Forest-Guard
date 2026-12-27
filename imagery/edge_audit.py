"""Replay simulated observation gaps on real case masks without editing evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from .area import hectares, verified_pixel_area
from .evidence import measure
from .phase3 import SITES, load


def evaluate(a, b, c, initial, later, scale):
    """Preserve the distinction between zero flags and unavailable observations."""
    inputs = (a, b, c, initial, later)
    if any(mask is not None and (mask.ndim != 2 or mask.dtype != bool) for mask in inputs):
        raise ValueError("Expected two-dimensional boolean masks")
    metrics = measure(*(Image.fromarray(m) if m is not None else None for m in inputs))
    return dict(metrics=metrics, hectares=hectares(metrics["flagged"], scale))


def scenarios(a, b, c, initial, later, scale):
    observed = evaluate(a, b, c, initial, later, scale)
    empty = np.zeros_like(a)
    missing = evaluate(a, b, None, initial, None, scale)
    obscured = evaluate(a, b, empty, initial, later, scale)
    no_flags = evaluate(a, b, c, empty, later, scale)
    unscaled = evaluate(a, b, c, initial, later, None)
    for result in (missing, obscured, no_flags):
        metrics = result["metrics"]
        if metrics["persistence"] is not None or metrics["persistent"] is not None:
            raise ValueError("No visible denominator for persistence")
    if missing["metrics"]["state"] != "needs_clearer_imagery" or missing["metrics"]["visible"] is not None:
        raise ValueError("Missing C was interpreted as an observation")
    if observed["metrics"]["flagged"]:
        hidden = obscured["metrics"]
        if hidden["visible"] != 0 or hidden["coverage_followup"] != 0 or hidden["state"] != "needs_clearer_imagery":
            raise ValueError("Clouds must hide all initial flags")
    expected = "open_review" if observed["metrics"]["coverage_ab"] >= 0.7 else "needs_clearer_imagery"
    if no_flags["metrics"]["state"] != expected or no_flags["metrics"]["flagged"] != 0:
        raise ValueError("Empty candidate mask was misclassified")
    if unscaled["hectares"] is not None or unscaled["metrics"] != observed["metrics"]:
        raise ValueError("Missing scale changed pixel counts or fabricated area")
    return dict(observed=observed, simulated=dict(missing_c=missing, opaque_c=obscured,
                                                 empty_initial=no_flags, unknown_scale=unscaled))


def handoff_metrics(metrics):
    # API counters enumerate observed pixels. A zero count must never change
    # an undefined persistence fraction into an observed zero percent.
    result = metrics.copy()
    for key in ("visible", "persistent"):
        if result[key] is None:
            result[key] = 0
    return result


def replay(folder, original):
    case = load(folder / "case.json")
    source = load(original / "case.json")
    if case["case_id"] != folder.name or source["case_id"] != folder.name:
        raise ValueError("Mismatched source case")
    masks = []
    for role, frame, raw in zip("ABC", case["frames"], source["frames"], strict=True):
        if frame["role"] != role or any(frame[k] != raw[k] for k in ("role", "grid", "acquired", "stac_id")):
            raise ValueError("Mismatched acquisition")
        with Image.open(folder / role / "valid.png") as image:
            values = np.asarray(image)
            if image.mode != "L" or not np.isin(values, [0, 255]).all():
                raise ValueError("Invalid validity mask")
            masks.append(values == 255)
    for i, role in enumerate("BC", 1):
        with rasterio.open(folder / f"candidate_A{role}.tif") as src:
            values = src.read(1)
            if not np.isin(values, [0, 1, 255]).all() or not np.array_equal(values != 255, masks[0] & masks[i]):
                raise ValueError("Invalid candidates or nodata footprint")
            masks.append(values == 1)
    result = scenarios(*masks, verified_pixel_area(source, original))
    observed = result["observed"]
    if handoff_metrics(observed["metrics"]) != case["metrics"] or observed["hectares"] != case["hectares"]:
        raise ValueError(f"Observed values differ from {folder.name} handoff")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("originals", type=Path)
    args = parser.parse_args()
    results = {}
    for site in SITES:
        variant = "cloudy" if site == "para_hotspot_xingu" else "clear"
        results[site] = replay(args.cases / site, args.originals / site / variant)
    print(json.dumps(results, indent=2, allow_nan=False))
