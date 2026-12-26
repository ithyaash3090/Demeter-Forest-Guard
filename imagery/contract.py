"""Validate a Phase 1 Sentinel-2 tile manifest without opening the rasters."""

import argparse
import json
import math
import re
import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

from .evidence import validate_sequence


def asset_path(value):
    """Require portable, bundle-relative paths."""
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", value):
        raise ValueError("Invalid asset path")
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("Expected a relative asset path")


def validate_case(case, index=None):
    try:
        _validate(case, index)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"Incomplete or malformed case metadata: {exc}") from exc


def _validate(case, index):
    if case["version"] != 1 or case["source"] != "Sentinel-2 L2A":
        raise ValueError("Expected a version 1 Sentinel-2 L2A case")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case["case_id"]):
        raise ValueError("Invalid case ID")
    if case["alert_date"] is not None:
        date.fromisoformat(case["alert_date"])
    frames = case["frames"]
    validate_sequence(frames)
    if index is not None:
        site = index[case["case_id"]]
        for key in ("case_id", "source", "version"):
            if case[key] != site[key]:
                raise ValueError(f"Shared index differs on {key}")
        for f, ref in zip(frames, site["frames"], strict=True):
            if (f["role"], f["acquired"], f.get("index_scene_id", f["stac_id"])) != (
                ref["role"], ref["acquired"], ref["stac_id"]
            ):
                raise ValueError("Frame does not match the shared index")
        west, south, east, north = case["bbox_wgs84"]
        if not (west <= site["longitude"] <= east and south <= site["latitude"] <= north):
            raise ValueError("Site center lies outside the supplied bounds")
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
        if "acquired_utc" in frame:
            stamp = datetime.fromisoformat(frame["acquired_utc"])
            if stamp.utcoffset() != timedelta(0) or stamp.date().isoformat() != frame["acquired"]:
                raise ValueError("Invalid UTC acquisition timestamp")
        if "index_scene_id" in frame:
            platform, tile, day, _, _ = frame["stac_id"].split("_")
            if not re.fullmatch(rf"{platform}_T{tile}_{day}T\d{{6}}_L2A", frame["index_scene_id"]):
                raise ValueError("Index and catalog refer to different acquisitions")
        layers = ["image", "valid", "cloud", "cloud_mask", "rgb", "scl", "red", "green", "blue", "nir"]
        if "classification" in frame:
            layers.append("classification")
        for key in layers:
            asset_path(frame[key])
            if frame[key].casefold() in used:
                raise ValueError("A file cannot represent two layers or dates")
            used.add(frame[key].casefold())
        for key in ("valid_fraction", "cloud_fraction"):
            if type(frame[key]) not in (int, float) or not 0 <= frame[key] <= 1:
                raise ValueError("Tile fractions must be between zero and one")
        if frame["valid_fraction"] + frame["cloud_fraction"] > 1 + 1e-12:
            raise ValueError("Cloud and usable pixels cannot overlap")
        total = math.prod(grid["size"])
        if "scl_counts" in frame:
            counts = [frame["scl_counts"][str(i)] for i in range(12)]
            if any(type(v) is not int or v < 0 for v in counts) or sum(counts) != total:
                raise ValueError("Invalid SCL histogram")
            if (sum(counts[4:8]) != frame["valid_pixels"]
                    or sum(counts[8:11]) != frame["cloud_pixels"]
                    or frame.get("vegetation_fraction", counts[4] / total) != counts[4] / total):
                raise ValueError("SCL classes disagree with tile statistics")
        for field in ("valid", "cloud"):
            count = frame.get(field + "_pixels")
            if count is not None and (type(count) is not int or count / total != frame[field + "_fraction"]):
                raise ValueError("Pixel count disagrees with fraction")
        if case["overlays"][frame["role"]] != frame["cloud"]:
            raise ValueError("Cloud overlay must reference its own acquisition")
    if "sha256" in case and (len(case["sha256"]) != len(used)
                             or {k.casefold() for k in case["sha256"]} != used):
        raise ValueError("Incomplete digest inventory")


def verify_files(case, folder):
    validate_case(case)
    for name, digest in case["sha256"].items():
        asset_path(name)
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError(f"Missing or external asset: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--verify-files", action="store_true")
    args = parser.parse_args()
    case = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_case(case, json.loads(args.index.read_text(encoding="utf-8")) if args.index else None)
    if args.verify_files:
        verify_files(case, args.manifest.parent)
    print("Valid Phase 1 manifest")
