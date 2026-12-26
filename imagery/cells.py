"""Partition the observation into non-overlapping local evidence windows."""

import json
import string
from dataclasses import asdict

import numpy as np
from PIL import Image
from rasterio.transform import Affine, xy
from rasterio.warp import transform_geom

from backend.evidence import evaluate_raw_counts
from .area import hectares


def summarize(ab, ac, pixel_area_m2):
    """Compute evidence from tri-state rasters. Missing follow-up cannot clear a case."""
    if ab.ndim != 2 or not ab.size or (ac is not None and ac.shape != ab.shape):
        raise ValueError("Expected aligned nonempty masks")
    if any(not np.isin(mask, [0, 1, 255]).all() for mask in (ab, ac) if mask is not None):
        raise ValueError("Invalid candidate mask")
    initial = ab == 1
    visible = persistent = None
    if ac is not None:
        visible = int((initial & (ac != 255)).sum())
        persistent = int((initial & (ac == 1)).sum())
    counts = dict(total_pixels=ab.size, usable_ab_pixels=int((ab != 255).sum()),
                  flagged=int(initial.sum()), visible=visible, persistent=persistent)
    evidence = evaluate_raw_counts(**counts, has_followup=ac is not None)
    metrics = asdict(evidence)
    metrics.pop("queue_state")  # Only the backend can rank a case.
    return dict(raw_counts=counts, metrics=metrics, pixel_area_m2=pixel_area_m2,
                flagged_hectares=hectares(counts["flagged"], pixel_area_m2),
                observed_persistent_hectares=hectares(persistent, pixel_area_m2) if visible else None)


def windows(width, height):
    """Integer edges cover odd-sized and small tiles without padding or overlap."""
    rows, columns = min(8, height), min(8, width)
    for row in range(rows):
        for col in range(columns):
            yield (f"{string.ascii_uppercase[col]}{row + 1}",
                   (col * width // columns, row * height // rows,
                    (col + 1) * width // columns, (row + 1) * height // rows))


def footprint(grid, window):
    left, top, right, bottom = window
    affine = Affine(*grid["transform"])
    xs, ys = xy(affine, [top, bottom, bottom, top, top],
                [left, left, right, right, left], offset="ul")
    ring = list(zip(xs, ys))
    return transform_geom(grid["crs"], "EPSG:4326", dict(type="Polygon", coordinates=[ring]))


def read_masks(folder, frame, size):
    """Reject silently shifted counts and inconsistent mask partitions."""
    layers = {}
    for name in ("usable", "shadow", "cloud", "other"):
        with Image.open(folder / frame["assets"][name]) as image:
            if list(image.size) != size or image.mode != "1":
                raise ValueError("Expected an aligned binary visibility mask")
            mask = np.asarray(image)
        if int(mask.sum()) != frame["coverage"][name]["pixels"]:
            raise ValueError("Visibility totals disagree with the source mask")
        layers[name] = mask
    if not np.all(sum(layers.values()) == 1):
        raise ValueError("Scene classes must partition every pixel exactly once")
    return layers


def partition(ab, ac, report, masks):
    grid = report["grid"]
    width, height = grid["size"]
    if ab.shape != (height, width) or ac.shape != ab.shape:
        raise ValueError("Candidate dimensions disagree with the review grid")
    for role in "ABC":
        if any(layer.shape != ab.shape for layer in masks[role].values()):
            raise ValueError("Visibility dimensions disagree with the review grid")
    a, b, c = (masks[r]["usable"] for r in "ABC")
    if np.any((ab != 255) & ~(a & b)) or np.any((ac != 255) & ~(a & c)):
        raise ValueError("Spectral evidence includes obscured pixels")

    features = []
    scale = report["pixel_area_m2"]
    for name, bounds in windows(width, height):
        x, y, end_x, end_y = bounds
        region = np.s_[y:end_y, x:end_x]
        summary = summarize(ab[region], ac[region], scale)
        counts = summary["raw_counts"]
        initial = ab[region] == 1
        hidden = initial & (ac[region] == 255)
        causes = {key: int((hidden & layer[region]).sum()) for key, layer in masks["C"].items()}
        # A usable scene class can still lack a valid spectral sample.
        causes["missing_spectrum"] = causes.pop("usable")
        if sum(causes.values()) != counts["flagged"] - counts["visible"]:
            raise ValueError("Unexplained hidden candidate count")
        scene_counts = {role: {k: int(v[region].sum()) for k, v in layers.items()}
                        for role, layers in masks.items()}
        props = dict(cell=name, window=bounds, scene_pixels=scene_counts,
                     hidden_by=causes, **summary)
        geometry = footprint(grid, bounds) if scale is not None else None
        features.append(dict(type="Feature", id=name, geometry=geometry, properties=props))

    for key, value in report["raw_counts"].items():
        if sum(f["properties"]["raw_counts"][key] for f in features) != value:
            raise ValueError(f"Local evidence disagrees with tile total for {key}")
    return dict(type="FeatureCollection", case_id=report["case_id"],
                source_manifest_sha256=report["source_manifest_sha256"],
                method=report["method"], grid=grid, attribution=report["attribution"],
                observations={role: {key: report["frames"][role][key]
                                     for key in ("acquired", "stac_id")} for role in "ABC"},
                features=features)


def write_cells(folder, ab, ac, report):
    masks = {r: read_masks(folder, report["frames"][r], report["grid"]["size"]) for r in "ABC"}
    collection = partition(ab, ac, report, masks)
    name = "cells.geojson"
    (folder / name).write_text(json.dumps(collection, allow_nan=False), encoding="utf-8")
    report["cells"] = dict(path=name, count=len(collection["features"]),
                           window_order="left, top, right exclusive, bottom exclusive")
    return collection
