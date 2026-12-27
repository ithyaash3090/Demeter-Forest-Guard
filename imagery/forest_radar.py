"""Verify Sentinel-1 triplets and screen steep slopes using Copernicus DEM GLO-30."""

import json
import sys
from datetime import date
from math import floor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject

from .forest_context import PC
from .forest_sources import bounds, catalog


def geometry(item):
    p = item["properties"]
    if not {"vh", "vv"} <= item["assets"].keys() or p["sar:instrument_mode"] != "IW":
        raise ValueError("Missing IW polarization")
    return (
        p["sat:relative_orbit"],
        p["sat:orbit_state"],
        p["sar:observation_direction"],
        p["sar:instrument_mode"],
    )


def verify_triplet(site, meta, items):
    if len(items) != 3 or len({item["id"] for item in items}) != 3:
        raise ValueError("Three distinct observations required")
    for frame, record, item in zip(site["frames"], meta["frames"], items, strict=True):
        acq = item["properties"]["datetime"]
        offset = abs(
            (date.fromisoformat(acq[:10]) - date.fromisoformat(frame["acquired"])).days
        )
        if (
            item["id"] != record["id"]
            or acq != record["acquired"]
            or offset != record["offset_days"]
            or offset > 24
        ):
            raise ValueError("Radar dates differ")
        if geometry(item) != (*meta["orbit"], "right", "IW"):
            raise ValueError("Radar geometry differs")
        w, s, e, n = bounds(site)
        l, b, r, t = item["bbox"]
        if l > w or b > s or r < e or t < n:
            raise ValueError("Incomplete footprint")


def risk(height):
    dy, dx = np.gradient(height, 10)
    slope = np.hypot(dx, dy)
    return (
        ~np.isfinite(height) | ~np.isfinite(slope) | (slope >= np.tan(np.deg2rad(25)))
    )


def comparable(arrays, blocked):
    ok = ~blocked
    for role in "ABC":
        for band in ("vv", "vh"):
            name = role + band
            if name not in arrays or arrays[name].shape != ok.shape:
                return None
            ok = ok & np.isfinite(arrays[name]) & (arrays[name] > 0)
    return ok if ok.any() else None


def collect(folder, site):
    meta = json.loads((folder / "radar.json").read_text())
    items = []
    for frame in meta["frames"]:
        req = requests.get(
            PC + "/stac/v1/collections/sentinel-1-rtc/items/" + frame["id"], timeout=35
        )
        req.raise_for_status()
        items.append(req.json())
    verify_triplet(site, meta, items)
    w, s, e, n = bounds(site)
    lat, lon = floor(s), floor(w)
    if floor(e) != lon or floor(n) != lat:
        raise ValueError("Need DEM mosaic")
    name = f"Copernicus_DSM_COG_10_{'S' if lat < 0 else 'N'}{abs(lat):02}_00_{'W' if lon < 0 else 'E'}{abs(lon):03}_00_DEM"
    url = f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
    epsg, x, y, size = site["grid"]
    h = np.full((size, size), np.nan, dtype="float32")
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="40"),
        rasterio.open(url) as src,
    ):
        reproject(
            rasterio.band(src, 1),
            h,
            dst_transform=rasterio.Affine(10, 0, x, 0, -10, y),
            dst_crs=f"EPSG:{epsg}",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    if not np.isfinite(h).any():
        raise ValueError("Missing DEM")
    np.save(folder / "height.npy", h)
    (folder / "geometry.json").write_text(
        json.dumps({"dem": url, "grid": site["grid"], "items": items})
    )
    print(folder, int(risk(h).sum()), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, site in catalog(root).items():
        path = root / "forest" / k
        if (path / "radar.json").exists():
            collect(path, site)
