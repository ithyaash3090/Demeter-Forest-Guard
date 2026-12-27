"""Collect Amazon reference layers and exact-grid Sentinel windows for offline review."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import rasterio
import requests
from rasterio.warp import transform_bounds
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .fetch_index import chip, lookup, match_scene

ROOT = Path(__file__).resolve().parents[1]
LAYERS = (
    "yearly_deforestation",
    "deter_amz",
    "conservation_units_legal_amazon",
    "indigenous_area_legal_amazon",
    "no_forest",
    "accumulated_deforestation_2007",
    "hydrography",
)


def catalog(data):
    archive = json.loads((ROOT / "backend/rgb_counts.json").read_text())
    sites = {}
    for name in ("sites", "additional"):
        sites.update(json.loads((ROOT / f"frontend/src/{name}.json").read_text()))
    for key, meta in sites.items():
        if key in archive:
            row = archive[key]
            grid = row["epsg"], row["left"], row["top"], 256
        else:
            folder = "july_256" if key.startswith("BR") else "brazil_hackathon"
            with rasterio.open(
                data / folder / "sentinel2" / key / "A_before/visual_rgb.tif"
            ) as src:
                grid = src.crs.to_epsg(), src.transform.c, src.transform.f, src.width
        meta["grid"] = grid
        meta["group"] = meta["frames"][0]["stac_id"].split("_")[1].removeprefix("T")
    return sites


def bounds(site):
    epsg, x, y, n = site["grid"]
    return transform_bounds(f"EPSG:{epsg}", "EPSG:4326", x, y - 10 * n, x + 10 * n, y)


def regions(sites):
    for group in sorted({s["group"] for s in sites.values()}):
        rows = [bounds(s) for s in sites.values() if s["group"] == group]
        yield group, [fn(col) for fn, col in zip((min, min, max, max), zip(*rows))]


def collect(out, group, box, layer):
    dest = out / group / (layer + ".json")
    if dest.exists():
        return
    namespace = "deter-amz" if layer == "deter_amz" else "prodes-legal-amz"
    url = f"https://terrabrasilis.dpi.inpe.br/geoserver/{namespace}/ows"
    params = {
        "service": "WFS",
        "version": "1.0.0",
        "request": "GetFeature",
        "typeName": namespace + ":" + layer,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "bbox": ",".join(map(str, box)) + ",EPSG:4326",
        "maxFeatures": 10000,
    }
    with requests.Session() as session:
        retries = Retry(
            total=4, backoff_factor=5, status_forcelist=(429, 502, 503, 504)
        )
        session.mount("https://", HTTPAdapter(max_retries=retries))
        res = session.get(url, params=params, timeout=100)
    res.raise_for_status()
    obj = res.json()
    if (
        obj.get("totalFeatures") != len(obj["features"])
        or len(obj["features"]) >= 10000
    ):
        raise ValueError("Truncated collection")
    obj.update(source=res.url, retrieved=datetime.now(UTC).isoformat(), query_bbox=box)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    part.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf8")
    part.replace(dest)


def spectral(data, out, site, frame):
    group = site["group"]
    folder = out / group / frame["role"]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "item.json"
    if dest.exists():
        item = json.loads(dest.read_text())
    elif group in ("22MDB", "21NYB"):
        items = data.glob(
            "brazil_hackathon/sentinel2/" + site["case_id"] + "/*/item.json"
        )
        item = next(
            d
            for d in (json.loads(f.read_text()) for f in items)
            if d["id"] == frame["stac_id"]
        )
    else:
        item = lookup(site, frame)
    if site["case_id"].startswith("BR"):
        match_scene(frame, [item])
    if item["properties"]["datetime"][:10] != frame["acquired"]:
        raise ValueError("Date mismatch")
    dest.write_text(json.dumps(item))
    return item


def download(data, mode):
    sites = catalog(data)
    out = data / "forest"
    jobs = []
    if mode == "reference":
        jobs = [(collect, (out, g, b, l)) for g, b in regions(sites) for l in LAYERS]
    else:
        cache = {}
        for key, site in sites.items():
            for frame in site["frames"]:
                cache.setdefault(frame["stac_id"], (site, frame))
        jobs = [(spectral, (data, out, s, f)) for s, f in cache.values()]

    def run(job):
        fn, args = job
        try:
            return fn(*args)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            rasterio.errors.RasterioError,
        ) as exc:
            print(
                "ERROR",
                str(args[-1])[:100] if fn != chip else str(args[-1][2]),
                str(exc)[:240],
                flush=True,
            )
            return False

    with ThreadPoolExecutor(2 if mode == "reference" else 5) as pool:
        results = list(pool.map(run, jobs))
        if mode == "spectral":
            items = dict(zip(cache, results))
            jobs = []
            for key, site in sites.items():
                epsg, x, y, n = site["grid"]
                for f in site["frames"]:
                    item = items[f["stac_id"]]
                    if not item:
                        continue
                    folder = out / key / f["role"]
                    folder.mkdir(parents=True, exist_ok=True)
                    for band in ("nir", "red", "swir22", "scl"):
                        jobs.append(
                            (
                                chip,
                                (
                                    (
                                        item,
                                        band,
                                        folder / (band + ".tif"),
                                        (epsg, rasterio.Affine(10, 0, x, 0, -10, y)),
                                        n,
                                    ),
                                ),
                            )
                        )
            print("windows", len(jobs), flush=True)
            results.extend(pool.map(run, jobs))
    print("completed", len(results), "errors", results.count(False))
    if False in results:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["reference", "spectral"])
    p.add_argument("--data", type=Path, default=Path("datasets"))
    args = p.parse_args()
    download(args.data, args.mode)
