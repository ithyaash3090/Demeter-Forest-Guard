"""Export aligned review outlines from candidate_AB.tif and candidate_AC.tif.

Run python -m imagery.outlines build/phase2/BR051/clear after imagery.ndvi.
A shows the B footprint for orientation only. C shows observed persistence.
Coordinates in GeoJSON are WGS84 longitude, latitude. PNGs use the source grid.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.features import shapes
from rasterio.warp import transform_geom

from .align import grid_of

LABELS = {"A": "reference_for_B", "B": "initial_candidate", "C": "persistent_candidate"}
COLORS = {"A": (60, 201, 255), "B": (255, 165, 22), "C": (230, 76, 121)}


def load_candidates(folder):
    data = {}
    metadata = {}
    for pair in ("AB", "AC"):
        with rasterio.open(folder / f"candidate_{pair}.tif") as src:
            grid = grid_of(src)
            tags = src.tags()
            if (src.count != 1 or src.dtypes != ("uint8",) or src.nodata != 255
                    or tags.get("roles") != pair):
                raise ValueError(f"Expected a tagged {pair} candidate mask with nodata 255")
            values = src.read(1)
            if not np.isin(values, [0, 1, 255]).all():
                raise ValueError("Expected 0, 1 or unknown (255)")
            data[pair] = values
            for key in ("case_id", "min_baseline", "min_drop"):
                if not tags.get(key) or metadata.setdefault(key, tags[key]) != tags[key]:
                    raise ValueError(f"Inconsistent or missing {key}")
            if metadata.setdefault("grid", grid) != grid:
                raise ValueError("Candidate grids differ")
            for key in ("scenes", "dates"):
                by_role = metadata.setdefault(key, {})
                for role, value in zip(pair, tags[key].split(","), strict=True):
                    if by_role.setdefault(role, value) != value:
                        raise ValueError("Candidate baselines differ")
    dates = metadata["dates"]
    if not dates["A"] < dates["B"] < dates["C"]:
        raise ValueError("Expected ordered dates")
    return data["AB"], data["AC"], metadata


def render(mask, role):
    """Stroke inside the region, including tile edges and interior holes."""
    height, width = mask.shape
    padded = np.pad(mask, 1, constant_values=False)
    inside = np.logical_and.reduce([padded[y:y + height, x:x + width]
                                    for y in range(3) for x in range(3)])
    pixels = np.zeros((height, width, 4), dtype="uint8")
    pixels[mask] = (*COLORS[role], 255)
    pixels[inside, 3] = 48
    return Image.fromarray(pixels)


def polygons(mask, grid, properties):
    affine = rasterio.Affine(*grid["transform"])
    features = []
    for geometry, _ in shapes(mask.astype("uint8"), mask=mask, transform=affine,
                              connectivity=4):
        feature = transform_geom(grid["crs"], "EPSG:4326", geometry)
        features.append(dict(type="Feature", properties=properties, geometry=feature))
    return dict(type="FeatureCollection", features=features, **properties)


def build_outlines(folder):
    ab, ac, meta = load_candidates(folder)
    initial = ab == 1
    visible = initial & (ac != 255)
    persistent = visible & (ac == 1)
    result = {}
    for role, mask in (("A", initial), ("B", initial), ("C", persistent)):
        dest = folder / role
        dest.mkdir(exist_ok=True)
        props = dict(role=role, meaning=LABELS[role], case_id=meta["case_id"],
                     acquired=meta["dates"][role], scene=meta["scenes"][role],
                     baseline=meta["dates"]["A"], observation=meta["dates"]["B"])
        if role == "C":
            props["unobserved_initial_pixels"] = int((initial & ~visible).sum())
        collection = polygons(mask, meta["grid"], props)
        (dest / "outline.geojson").write_text(json.dumps(collection), encoding="utf-8")
        render(mask, role).save(dest / "outline.png")
        result[role] = dict(**props, pixels=int(mask.sum()), regions=len(collection["features"]),
                            png=f"{role}/outline.png", geojson=f"{role}/outline.geojson")
    (folder / "outlines.json").write_text(json.dumps(dict(**meta, layers=result), indent=2),
                                          encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build_outlines(parser.parse_args().folder)
