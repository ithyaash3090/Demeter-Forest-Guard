"""Fetch licensed GFW GeoTIFF windows. Credentials never follow storage redirects."""

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import rasterio
import requests
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds

from .forest_history import tile
from .forest_sources import catalog, regions

BASE = "https://data-api.globalforestwatch.org/dataset/"
FEEDS = {"wur_radd_alerts": "10/100000", "umd_glad_landsat_alerts": "10/40000"}


def authorization():
    value = os.getenv("GFW_API_KEY")
    if not value:
        config = Path.home() / ".demeter" / "gfw.env"
        if config.is_file():
            value = next(
                (
                    s.split("=", 1)[1].strip()
                    for s in config.read_text().splitlines()
                    if s.startswith("GFW_API_KEY=")
                ),
                None,
            )
    if not value:
        raise RuntimeError("Run scripts.gfw_key privately before downloading")
    return {"x-api-key": value, "Origin": "http://localhost"}


def download(data, feed):
    meta = requests.get(BASE + feed + "/latest", timeout=30).json()["data"]
    version = meta["version"]
    url = BASE + feed + "/" + version + "/download/geotiff"
    targets = {}
    for group, box in regions(catalog(data)):
        targets.setdefault(tile(box), []).append((group, box))
    for tid, windows in targets.items():
        params = {"grid": FEEDS[feed], "tile_id": tid, "pixel_meaning": "date_conf"}
        with requests.get(
            url,
            params=params,
            headers=authorization(),
            timeout=40,
            stream=True,
            allow_redirects=False,
        ) as response:
            print(feed, version, tid, response.status_code, flush=True)
            if response.status_code == 403:
                msg = response.json().get("message", "").lower()
                print(
                    "Authorization:",
                    [
                        word
                        for word in (
                            "missing",
                            "valid",
                            "key",
                            "origin",
                            "domain",
                            "restricted",
                            "tier",
                            "permission",
                            "expired",
                            "limit",
                            "access",
                            "allowed",
                            "invalid",
                            "required",
                            "authorized",
                            "premium",
                        )
                        if word in msg
                    ],
                    flush=True,
                )
            if not response.is_redirect:
                raise RuntimeError("Expected authorized download redirect")
            href = response.headers["Location"]
        parsed = urlparse(href)
        if parsed.scheme != "https" or not (parsed.hostname or "").endswith(
            (".amazonaws.com", ".googleapis.com", ".globalforestwatch.org")
        ):
            raise ValueError("Unsupported download host")
        with (
            rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="80"
            ),
            rasterio.open(href) as src,
        ):
            if src.crs.to_epsg() != 4326:
                raise ValueError("Unexpected CRS")
            for group, box in windows:
                win = from_bounds(*box, src.transform)
                w = Window(
                    int(win.col_off),
                    int(win.row_off),
                    int(win.width) + 2,
                    int(win.height) + 2,
                )
                values = src.read(1, window=w)
                path = data / "forest" / group / (feed + ".tif")
                with rasterio.open(
                    path.with_suffix(".part"),
                    "w",
                    driver="GTiff",
                    count=1,
                    crs=src.crs,
                    transform=src.window_transform(w),
                    height=values.shape[0],
                    width=values.shape[1],
                    dtype=values.dtype,
                    compress="deflate",
                ) as dst:
                    dst.write(values, 1)
                    dst.update_tags(
                        source=url, version=version, meaning="date_conf", tile=tid
                    )
                path.with_suffix(".part").replace(path)
        (data / "forest" / (feed + ".json")).write_text(
            json.dumps({"version": version, "dataset": feed, "source": url})
        )


def decode(values, start, end):
    epoch = date(2014, 12, 31)
    day = values % 10000
    category = values // 10000
    if np.any((values != 0) & ~np.isin(category, [2, 3])):
        raise ValueError("Unrecognized GFW category")
    valid = (
        (category > 0)
        & (day >= (date.fromisoformat(start) - epoch).days)
        & (day <= (date.fromisoformat(end) - epoch).days)
    )
    dates = [
        (epoch + timedelta(days=int(d))).isoformat() for d in np.unique(day[valid])
    ]
    return valid, dates


def alerts(path, grid, start, end):
    n = grid["size"][0]
    values = np.zeros((n, n), dtype="uint16")
    with rasterio.open(path) as src:
        reproject(
            rasterio.band(src, 1),
            values,
            dst_transform=rasterio.Affine(*grid["transform"]),
            dst_crs=grid["crs"],
            src_nodata=0,
            dst_nodata=0,
        )
        version = src.tags()["version"]
    valid, dates = decode(values, start, end)
    return valid, {
        "version": version,
        "dates": dates,
        "pixels": int(valid.sum()),
        "high_pixels": int(((values // 10000 == 3) & valid).sum()),
    }


if __name__ == "__main__":
    errors = []
    for feed in FEEDS:
        try:
            download(Path(sys.argv[1]), feed)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            rasterio.errors.RasterioError,
        ) as exc:
            # Signed links must never appear in tracebacks.
            errors.append((feed, type(exc).__name__))
    if errors:
        raise SystemExit(str(errors))
