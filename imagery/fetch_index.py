"""Fetch the shared July index as small georeferenced Earth Search windows."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rasterio
import requests
from rasterio.transform import from_origin
from rasterio.warp import Resampling, transform
from rasterio.windows import from_bounds

from .align import BANDS

INDEX = Path("frontend/src/sites.json")
SEARCH = "https://earth-search.aws.element84.com/v1/search"


def match_scene(frame, features):
    expected = re.fullmatch(r"(S2[A-Z])_T(\d{2}[A-Z]{3})_(\d{8})T\d{6}_L2A", frame["stac_id"])
    if not expected or expected[3] != frame["acquired"].replace("-", ""):
        raise ValueError("Inconsistent index scene and date")
    prefix = f"{expected[1]}_{expected[2]}_{expected[3]}"
    hits = [item for item in features if re.fullmatch(prefix + r"_\d+_L2A", item["id"])
            and item["properties"]["datetime"][:10] == frame["acquired"]]
    if len(hits) != 1:
        raise ValueError(f"Expected one scene for {prefix}, got {len(hits)}")
    return hits[0]


def lookup(site, frame):
    lon, lat, day = site["longitude"], site["latitude"], frame["acquired"]
    params = dict(collections="sentinel-2-l2a", limit=100,
                  bbox=f"{lon-.001},{lat-.001},{lon+.001},{lat+.001}",
                  datetime=f"{day}T00:00:00Z/{day}T23:59:59Z")
    response = requests.get(SEARCH, params=params, timeout=45)
    response.raise_for_status()
    return match_scene(frame, response.json()["features"])


def chip(job):
    item, key, path, grid, size = job
    asset = item["assets"]["visual" if key == "rgb" else key]
    url = asset["href"]
    if not url.startswith("https://sentinel-cogs.s3.us-west-2.amazonaws.com/"):
        raise ValueError("Expected a Sentinel COG on AWS")
    epsg, affine = grid
    if path.exists():
        with rasterio.open(path) as cached:
            if (cached.tags().get("scene") == item["id"] and cached.transform == affine
                    and cached.shape == (size, size) and cached.crs.to_epsg() == epsg):
                cached.read()
                return
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="45",
                      GDAL_HTTP_MAX_RETRY="3", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open(url) as src:
            if src.crs.to_epsg() != epsg:
                raise ValueError("Scene CRS differs from the baseline")
            window = from_bounds(*rasterio.transform.array_bounds(size, size, affine), src.transform)
            if (window.col_off < 0 or window.row_off < 0 or window.col_off + window.width > src.width
                    or window.row_off + window.height > src.height):
                raise ValueError("Scene does not cover the requested footprint")
            pixels = src.read(window=window, out_shape=(src.count, size, size),
                              resampling=Resampling.nearest if key == "scl" else Resampling.bilinear)
    part = path.with_suffix(".part")
    with rasterio.open(part, "w", driver="GTiff", height=size, width=size, count=len(pixels),
                       dtype=pixels.dtype, transform=affine, crs=f"EPSG:{epsg}", compress="deflate") as dst:
        dst.write(pixels)
        dst.update_tags(scene=item["id"], source=url)
    part.replace(path)


def july_sites(index):
    """The shared index also contains sites managed by setup_datasets.py."""
    sites = {key: value for key, value in index.items() if re.fullmatch(r"BR\d{3}", key)}
    if not sites:
        raise ValueError("No July sites in the shared index")
    return sites


def download(index, root, size=256):
    if not 2 <= size <= 4096 or size % 2:
        raise ValueError("Use an even chip width from 2 to 4096")
    entries, jobs = [], []
    for key, site in july_sites(index).items():
        if (key != site["case_id"]
                or site["source"] != "Sentinel-2 L2A"
                or [f["role"] for f in site["frames"]] != list("ABC")):
            raise ValueError(f"Invalid shared site {key}")
        observations = {}
        for frame, role in zip(site["frames"], ("A_before", "B_alert", "C_clear")):
            directory = root / "sentinel2" / key / role
            directory.mkdir(parents=True, exist_ok=True)
            metadata = directory / "item.json"
            if metadata.exists():
                item = match_scene(frame, [json.loads(metadata.read_text(encoding="utf-8"))])
            else:
                item = lookup(site, frame)
                metadata.write_text(json.dumps(item, indent=2), encoding="utf-8")
            props = item["properties"]
            if not observations:
                epsg = props["proj:epsg"]
                x, y = transform("EPSG:4326", f"EPSG:{epsg}", [site["longitude"]], [site["latitude"]])
                affine = from_origin(round(x[0]/10)*10 - size*5, round(y[0]/10)*10 + size*5, 10, 10)
            jobs.extend((item, band, directory / name, (epsg, affine), size) for band, name in BANDS.items())
            observations[role] = dict(stac_id=item["id"], index_scene_id=frame["stac_id"],
                                      datetime=props["datetime"], scene_cloud_cover=props["eo:cloud_cover"])
            print(key, role, item["id"], flush=True)
        entries.append(dict(site_id=key, observations=observations))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(chip, jobs))
    target = root / "manifest.json"
    part = target.with_suffix(".part")
    part.write_text(json.dumps(dict(sites=entries), indent=2), encoding="utf-8")
    part.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    download(json.loads(INDEX.read_text(encoding="utf-8")),
             Path("datasets") / f"july_{args.size}", args.size)
