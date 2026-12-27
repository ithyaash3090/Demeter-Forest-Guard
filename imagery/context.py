"""Offline, time-bounded context for a verified Sentinel-2 review."""

import csv
import hashlib
import json
from datetime import date
from math import hypot
from pathlib import Path

import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform, transform_geom

from scripts.setup_datasets import BRAZIL_SITES


def protected_overlap(grid, polygons):
    """Measure covered pixel centres for supplied WGS84 boundaries only."""
    if not polygons:
        return None
    if any(p["type"] not in ("Polygon", "MultiPolygon") for p in polygons):
        raise ValueError("Expected protected-area polygon boundaries")
    geoms = [transform_geom("EPSG:4326", grid["crs"], p) for p in polygons]
    mask = geometry_mask(geoms, tuple(reversed(grid["size"])),
                         rasterio.Affine(*grid["transform"]), invert=True)
    return dict(pixels=int(mask.sum()), fraction=float(mask.mean()))


def separate_land_intersections(grid, conservation_polygons=None, indigenous_polygons=None):
    """Clip conservation units and Indigenous lands separately; None preserves unknown feed."""
    conservation = (
        None if conservation_polygons is None
        else ({"pixels": 0, "fraction": 0.0} if len(conservation_polygons) == 0
              else protected_overlap(grid, conservation_polygons))
    )
    indigenous = (
        None if indigenous_polygons is None
        else ({"pixels": 0, "fraction": 0.0} if len(indigenous_polygons) == 0
              else protected_overlap(grid, indigenous_polygons))
    )
    return {"conservation_units": conservation, "indigenous_lands": indigenous}


def fire_points(rows, grid, start, end, radius_m=1000):
    """Measure distance to the tile rectangle, including pixels within it."""
    if end < start or radius_m < 0:
        raise ValueError("Invalid search window")
    west, south, east, north = rasterio.transform.array_bounds(
        *reversed(grid["size"]), rasterio.Affine(*grid["transform"]))
    candidates = []
    days = set()
    for row in rows:
        day = date.fromisoformat(row["acq_date"])
        days.add(day)
        if start <= day <= end:
            lon, lat = float(row["longitude"]), float(row["latitude"])
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("Invalid fire coordinates")
            candidates.append((lon, lat, day.isoformat()))
    hits = []
    if candidates:
        xs, ys = transform("EPSG:4326", grid["crs"],
                           [r[0] for r in candidates], [r[1] for r in candidates])
        for (lon, lat, day), x, y in zip(candidates, xs, ys, strict=True):
            distance = hypot(max(west - x, x - east, 0), max(south - y, y - north, 0))
            if distance <= radius_m:
                hits.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[lon, lat]),
                                 properties=dict(acquired=day, distance_m=round(distance, 2))))
    # Rows establish detections. A sparse event feed cannot prove absence.
    return dict(first=min(days).isoformat() if days else None,
                last=max(days).isoformat() if days else None, rows_in_window=len(candidates),
                observed_nearby=len(hits) if candidates else None, features=hits)


def context(review, root, polygons=None, conservation_polygons=None, indigenous_polygons=None):
    site = review["case_id"]
    grid = review["grid"]
    start, end = (date.fromisoformat(review["frames"][r]["acquired"]) for r in "AC")
    lookup = root / "gfw_alerts/site_wdpa_lookups.json"
    rows = json.loads(lookup.read_text(encoding="utf-8")).get(site, []) if lookup.exists() else []
    point = next((s for s in BRAZIL_SITES if s["site_id"] == site), None)
    w, s, e, n = review["bbox_wgs84"]
    verified = point and w <= point["lon"] <= e and s <= point["lat"] <= n
    ids = sorted({row["site_id"] for row in rows}) if verified else []
    feeds = {}
    features = []
    for path in sorted((root / "firms").glob("*South_America_7d.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            stats = fire_points(csv.DictReader(handle), grid, start, end)
        for feature in stats.pop("features"):
            feature["properties"]["feed"] = path.name
            features.append(feature)
        feeds[path.name] = dict(**stats, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    separate = separate_land_intersections(
        grid,
        conservation_polygons=conservation_polygons,
        indigenous_polygons=indigenous_polygons,
    )
    return dict(type="FeatureCollection", case_id=site, features=features,
                interval=[start.isoformat(), end.isoformat()], radius_m=1000, feeds=feeds,
                wdpa_point_ids=ids or None, protected_overlap=protected_overlap(grid, polygons),
                conservation_units=separate["conservation_units"],
                indigenous_lands=separate["indigenous_lands"],
                wdpa_source_sha256=hashlib.sha256(lookup.read_bytes()).hexdigest() if lookup.exists() else None,
                sources=["NASA FIRMS", "Global Forest Watch WDPA point lookup"],
                limits="A point match cannot establish the protected fraction. Missing feeds are unknown.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--root", type=Path, default=Path("datasets/brazil_hackathon"))
    args = parser.parse_args()
    print(json.dumps(context(json.loads(args.review.read_text(encoding="utf-8")), args.root), indent=2))
