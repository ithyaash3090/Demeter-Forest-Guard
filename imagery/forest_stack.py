"""Create registered, time-bounded features. Reference labels never become model inputs."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import bounds as extent
from rasterio.features import geometry_mask
from rasterio.warp import reproject, transform_geom

from .forest_indices import optical_arrays
from .forest_sources import bounds, catalog


def baseline_rules(cover, year, start, prior, ndvi, scl):
    return {
        "nonvegetated": scl == 4,
        "low_ndvi": ndvi >= 0.55,
        "prior_loss": (year == 0) | (year >= start - 2000),
        "canopy": (cover >= 30) & (cover <= 100),
        "prior_inpe": ~prior,
    }


def baseline(cover, year, start, prior, ndvi, scl):
    rules = baseline_rules(cover, year, start, prior, ndvi, scl)
    return np.logical_and.reduce(list(rules.values()))


@lru_cache(maxsize=12)
def polygons(folder, name):
    fs = json.loads((folder / (name + ".json")).read_text())["features"]
    return [(extent(f["geometry"]), f) for f in fs if f.get("geometry")]


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def compute_stack(data, key, site):
    epsg, x, y, n = site["grid"]
    affine = rasterio.Affine(10, 0, x, 0, -10, y)
    crs = f"EPSG:{epsg}"
    box = bounds(site)
    folder = data / "forest" / key
    region = data / "forest" / site["group"]
    a, _b, c = [f["acquired"] for f in site["frames"]]
    start = int(a[:4])

    def features(name):
        return [f for bbox, f in polygons(region, name) if intersects(box, bbox)]

    def mask(rows):
        if not rows:
            return np.zeros((n, n), bool)
        return geometry_mask(
            [transform_geom("EPSG:4326", crs, r["geometry"]) for r in rows],
            (n, n),
            affine,
            invert=True,
        )

    def history(layer):
        arr = np.full((n, n), 255, dtype="uint8")
        with rasterio.open(region / (layer + ".tif")) as src:
            reproject(
                rasterio.band(src, 1),
                arr,
                dst_transform=affine,
                dst_crs=crs,
                dst_nodata=255,
            )
        return arr

    arrays, initial = optical_arrays(key, site, folder, region, affine, crs, n)
    annual = features("yearly_deforestation")
    prior = mask(
        features("accumulated_deforestation_2007")
        + features("no_forest")
        + features("hydrography")
        + [f for f in annual if f["properties"]["year"] < start]
    )
    year = history("lossyear")
    rules = {
        "invalid_a": arrays["okA"],
        **baseline_rules(
            history("treecover2000"), year, start, prior, arrays["A"][0], initial
        ),
    }
    forest = np.logical_and.reduce(list(rules.values()))

    def target(p):
        return (
            p["year"] == 2024
            and a < (p.get("image_date") or "") < c
            and p.get("def_cloud") == 0
        )

    label = mask([f for f in annual if target(f["properties"])])
    ambiguous = mask(
        [
            f
            for f in annual
            if f["properties"]["year"] >= start and not target(f["properties"])
        ]
    )
    arrays.update(forest=forest, label=label, unknown=ambiguous, history=year)
    return arrays, rules


def prepare(data, key, site):
    arrays, _ = compute_stack(data, key, site)
    forest, label, ambiguous = arrays["forest"], arrays["label"], arrays["unknown"]
    np.savez_compressed(data / "forest" / key / "stack.npz", **arrays)
    usable = forest & arrays["okB"] & arrays["okC"] & ~ambiguous
    return np.array([forest.sum(), usable.sum(), label.sum(), (usable & label).sum()])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    counts = {}
    for k, s in sorted(catalog(root).items()):
        totals = counts.setdefault(s["group"], np.zeros(4, dtype="int64"))
        totals += prepare(root, k, s)
        print(k, totals, flush=True)
    print({k: v.tolist() for k, v in counts.items()})
