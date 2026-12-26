"""Validate a Phase 1 Sentinel-2 tile manifest without opening the rasters."""

import argparse
import json
import math
import re
from datetime import date
from pathlib import Path

from .evidence import validate_sequence


def asset_path(value):
    """Require portable, bundle-relative paths."""
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", value):
        raise ValueError("Invalid asset path")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("Expected a relative asset path")


def validate_case(case):
    if case["version"] != 1 or case["source"] != "Sentinel-2 L2A":
        raise ValueError("Expected a version 1 Sentinel-2 L2A case")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case["case_id"]):
        raise ValueError("Invalid case ID")
    if case["alert_date"] is not None:
        date.fromisoformat(case["alert_date"])
    frames = case["frames"]
    validate_sequence(frames)
    grid = frames[0]["grid"]
    if not re.fullmatch(r"EPSG:32[67](0[1-9]|[1-5][0-9]|60)", grid["crs"]):
        raise ValueError("Expected a WGS84 UTM grid")
    if len(grid["size"]) != 2 or any(type(n) is not int or n <= 0 for n in grid["size"]):
        raise ValueError("Invalid width or height")
    a, b, x, d, e, y = grid["transform"]
    if (a, b, d, e, grid["pixel_size_m"]) != (10, 0, 0, -10, 10):
        raise ValueError("Expected a north-up 10 m grid")
    if not all(math.isfinite(v) for v in (x, y)):
        raise ValueError("Invalid origin")
    if len({frame["stac_id"] for frame in frames}) != 3:
        raise ValueError("Expected three distinct scenes")
    used = set()
    for frame in frames:
        scene = re.fullmatch(r"S2[A-Z]_[0-9]{2}[A-Z]{3}_([0-9]{8})_[0-9]+_L2A", frame["stac_id"])
        if not scene or scene.group(1) != frame["acquired"].replace("-", ""):
            raise ValueError("Earth Search scene ID disagrees with acquisition date")
        for key in ("image", "valid", "cloud", "cloud_mask", "rgb", "scl", "red", "green", "blue", "nir"):
            asset_path(frame[key])
            if frame[key] in used:
                raise ValueError("A file cannot represent two layers or dates")
            used.add(frame[key])
        for key in ("valid_fraction", "cloud_fraction"):
            if not 0 <= frame[key] <= 1:
                raise ValueError("Tile fractions must be between zero and one")
        if case["overlays"][frame["role"]] != frame["cloud"]:
            raise ValueError("Cloud overlay must reference its own acquisition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    validate_case(json.loads(args.manifest.read_text(encoding="utf-8")))
    print("Valid Phase 1 manifest")
