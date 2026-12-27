"""Fetch public VIIRS event tables and matched Sentinel-1 RTC windows."""

import csv
import io
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject

from .forest_sources import bounds, catalog, regions

PC = "https://planetarycomputer.microsoft.com/api"


def fires(folder, box, start, end):
    left, south, right, north = box
    sql = (
        'select latitude,longitude,alert__date,confidence__cat,"frp__MW" from data '
        f"where iso='BRA' and latitude between {south - 0.02} and {north + 0.02} "
        f"and longitude between {left - 0.02} and {right + 0.02} "
        f"and alert__date between '{start}' and '{end}' limit 5000"
    )
    url = "https://data-api.globalforestwatch.org/dataset/nasa_viirs_fire_alerts/latest/download/csv"
    session = requests.Session()
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=3, status_forcelist=(429, 502, 503, 504)
            )
        ),
    )
    r = session.get(url, params={"sql": sql}, timeout=100)
    r.raise_for_status()
    reader = csv.DictReader(io.StringIO(r.content.decode("utf-8-sig")))
    rows = list(reader)
    if not rows and not reader.fieldnames:
        count_sql = (
            "select count(*) as detections from data "
            + sql.split(" from data ")[1].split(" limit ")[0]
        )
        count = session.get(url, params={"sql": count_sql}, timeout=100)
        count.raise_for_status()
        if list(csv.DictReader(io.StringIO(count.content.decode("utf-8-sig")))) != [
            {"detections": "0"}
        ]:
            raise ValueError("Feed returned no table")
        (folder / "fire.json").write_text(
            json.dumps({"source": count.url, "start": start, "end": end, "rows": []})
        )
        return
    if len(rows) >= 5000 or "alert__date" not in (reader.fieldnames or []):
        raise ValueError("Truncated or invalid fire table")
    (folder / "fire.json").write_text(
        json.dumps({"source": r.url, "start": start, "end": end, "rows": rows})
    )
    print(folder, len(rows), flush=True)


def search(site, frame):
    day = date.fromisoformat(frame["acquired"])
    box = bounds(site)
    params = {
        "collections": "sentinel-1-rtc",
        "bbox": ",".join(map(str, box)),
        "limit": 100,
        "datetime": f"{day - timedelta(days=24)}/{day + timedelta(days=24)}",
    }
    r = requests.get(PC + "/stac/v1/search", params=params, timeout=40)
    r.raise_for_status()
    hits = {}
    for f in r.json()["features"]:
        if not {"vv", "vh"}.issubset(f["assets"]):
            continue
        b = f["bbox"]
        if b[0] > box[0] or b[1] > box[1] or b[2] < box[2] or b[3] < box[3]:
            continue
        p = f["properties"]
        delta = abs((date.fromisoformat(p["datetime"][:10]) - day).days)
        orbit = p["sat:relative_orbit"], p["sat:orbit_state"]
        if orbit not in hits or delta < hits[orbit][0]:
            hits[orbit] = (delta, f)
    return hits


def radar(folder, site):
    hits = [search(site, f) for f in site["frames"]]
    common = set.intersection(*map(set, hits))
    if not common:
        print("No matching triplet", folder, [len(h) for h in hits], flush=True)
        return
    orbit = min(sorted(common), key=lambda k: sum(h[k][0] for h in hits))
    epsg, x, y, n = site["grid"]
    summary = []
    arrays = {}
    for role, h in zip("ABC", hits):
        delta, item = h[orbit]
        summary.append(
            {
                "id": item["id"],
                "acquired": item["properties"]["datetime"],
                "offset_days": delta,
            }
        )
        for band in ("vv", "vh"):
            href = item["assets"][band]["href"]
            if not href.startswith("https://sentinel1euwestrtc.blob.core.windows.net/"):
                raise ValueError("Unexpected radar source")
            r = requests.get(PC + "/sas/v1/sign", params={"href": href}, timeout=40)
            r.raise_for_status()
            with (
                rasterio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="45"
                ),
                rasterio.open(r.json()["href"]) as src,
            ):
                arr = np.full((n, n), np.nan, dtype="float32")
                reproject(
                    rasterio.band(src, 1),
                    arr,
                    dst_crs=f"EPSG:{epsg}",
                    dst_transform=rasterio.Affine(10, 0, x, 0, -10, y),
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                arr[arr <= 0] = np.nan
                if not np.isfinite(arr).any():
                    raise ValueError("Empty radar coverage")
                arrays[role + band] = arr
    np.savez_compressed(folder / "radar.npz", **arrays)
    (folder / "radar.json").write_text(json.dumps({"orbit": orbit, "frames": summary}))
    print(folder, orbit, flush=True)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    sites = catalog(data)
    errors = []
    if sys.argv[2] == "fire":
        for group, box in regions(sites):
            if (data / "forest" / group / "fire.json").exists():
                continue
            dates = [
                f["acquired"]
                for s in sites.values()
                if s["group"] == group
                for f in s["frames"]
            ]
            try:
                fires(data / "forest" / group, box, min(dates), max(dates))
            except (
                OSError,
                ValueError,
                RuntimeError,
                KeyError,
                rasterio.errors.RasterioError,
            ) as exc:
                print(group, type(exc).__name__, flush=True)
                errors.append((group, type(exc).__name__))
    else:
        for k in sys.argv[2:]:
            try:
                radar(data / "forest" / k, sites[k])
            except (
                OSError,
                ValueError,
                RuntimeError,
                KeyError,
                rasterio.errors.RasterioError,
            ) as exc:
                errors.append((k, type(exc).__name__))
    if errors:
        raise SystemExit(str(errors))
