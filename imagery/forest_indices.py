"""Read exact source windows and round-trip the ten-band optical export."""

import json

import numpy as np
import rasterio

from .fetch_index import match_scene


def index(a, b):
    a, b = a.astype("float32"), b.astype("float32")
    return np.divide(a - b, a + b, out=np.full_like(a, np.nan), where=(a > 0) & (b > 0))


def clear_observation(scl, ndvi, nbr):
    return np.isin(scl, [4, 5, 6]) & np.isfinite(ndvi) & np.isfinite(nbr)


def optical_arrays(key, site, folder, region, affine, crs, n):
    if [f["role"] for f in site["frames"]] != list("ABC"):
        raise ValueError("Expected A, B and C in order")
    arrays = {}
    for f in site["frames"]:
        role = f["role"]
        item = json.loads((region / role / "item.json").read_text())
        if key.startswith("BR"):
            match_scene(f, [item])
        elif (
            item["id"] != f["stac_id"]
            or item["properties"]["datetime"][:10] != f["acquired"]
        ):
            raise ValueError(f"Scene/date mismatch {key} {role}")
        if not item["properties"].get("earthsearch:boa_offset_applied"):
            raise ValueError("Unverified reflectance offset")

        def band(name, role=role, item=item):
            with rasterio.open(folder / role / (name + ".tif")) as src:
                if (
                    src.transform != affine
                    or src.shape != (n, n)
                    or src.crs != crs
                    or src.tags()["scene"] != item["id"]
                    or src.tags()["source"] != item["assets"][name]["href"]
                ):
                    raise ValueError(f"Misregistered {key} {role} {name}")
                return src.read(1)

        nir, red, swir, scl = map(band, ("nir", "red", "swir22", "scl"))
        ndvi, nbr = index(nir, red), index(nir, swir)
        valid = clear_observation(scl, ndvi, nbr)
        arrays[role] = np.stack(
            (ndvi, nbr, red / 10000, nir / 10000, swir / 10000)
        ).astype("float32")
        arrays["ok" + role] = valid
        if role == "A":
            initial = scl
    return arrays, initial


def export_indices(path, grid, stack, frames):
    """Six date-specific index bands, three validity bands and their intersection."""
    layers = {}
    valid = np.logical_and.reduce([stack["ok" + role] for role in "ABC"])
    for role in "ABC":
        for ix, name in enumerate(("NDVI", "NBR")):
            layers[role + "_" + name] = np.where(
                stack["ok" + role], stack[role][ix], np.nan
            )
    for role in "ABC":
        layers[role + "_valid"] = stack["ok" + role]
    layers["ABC_valid"] = valid
    affine = rasterio.Affine(*grid["transform"])
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid["size"][0],
        height=grid["size"][1],
        count=len(layers),
        crs=grid["crs"],
        transform=affine,
        compress="deflate",
        dtype="float32",
        nodata=np.nan,
    ) as dst:
        dst.update_tags(frames=json.dumps(frames))
        for num, (name, values) in enumerate(layers.items(), 1):
            dst.write(values.astype("float32"), num)
            dst.set_band_description(num, name)
    with rasterio.open(path) as src:
        if (
            src.transform != affine
            or src.crs != grid["crs"]
            or src.descriptions != tuple(layers)
            or not np.array_equal(
                src.read(), np.stack(list(layers.values())), equal_nan=True
            )
        ):
            raise ValueError("Index export failed verification")
