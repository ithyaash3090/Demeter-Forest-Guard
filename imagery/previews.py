"""Render cloud overlays and validity masks from an aligned Sentinel-2 index."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from .evidence import validate_sequence

CLASSES = (
    "No data", "Defective", "Dark area", "Cloud shadow", "Vegetation",
    "Bare or built", "Water", "Unclassified", "Medium cloud", "High cloud",
    "Cirrus", "Snow or ice",
)
COLORS = ("101820", "EE5599", "39334D", "766697", "19764E", "E8B973",
          "1675B5", "888F98", "CAD2D9", "FFFFFF", "9CE0F0", "E8FCFF")


def class_map(scl):
    palette = np.array([list(bytes.fromhex(color)) for color in COLORS], dtype=np.uint8)
    return palette[scl]


def classify(scl):
    # Match the team installer, including SCL 7 (unclassified).
    if np.any((scl < 0) | (scl > 11)):
        raise ValueError("Unexpected Sentinel-2 SCL class")
    return np.isin(scl, [4, 5, 6, 7]), np.isin(scl, [8, 9, 10])


def render(folder, frame):
    grid = frame["grid"]
    layers = {}
    for key, count in (("rgb", 3), ("scl", 1)):
        path = (folder / frame[key]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Layer outside case folder")
        with rasterio.open(path) as src:
            if (src.count != count or src.dtypes[0] != "uint8"
                    or not src.crs or src.crs.to_string() != grid["crs"]
                    or [src.width, src.height] != grid["size"]
                    or list(src.transform)[:6] != grid["transform"]):
                raise ValueError(f"Unexpected raster grid or format for {path}")
            layers[key] = src.read()
    scl = layers["scl"][0]
    valid, cloud = classify(scl)
    rgba = np.zeros((*scl.shape, 4), dtype=np.uint8)
    rgba[cloud] = [255, 255, 255, 175]
    outputs = dict(image=layers["rgb"].transpose(1, 2, 0), classification=class_map(scl),
                   valid=valid.astype("uint8") * 255,
                   cloud=rgba, cloud_mask=cloud.astype("uint8") * 255)
    paths = {}
    destination = folder / frame["role"]
    if destination.is_symlink() or not destination.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Preview folder is outside the case")
    destination.mkdir(exist_ok=True)
    for name, values in outputs.items():
        paths[name] = f"{frame['role']}/{name}.png"
        output = folder / paths[name]
        if output.is_symlink():
            raise ValueError("Preview cannot replace a linked file")
        Image.fromarray(values).save(output)
    counts = np.bincount(scl.ravel(), minlength=12)
    return dict(frame, **paths, scl_counts={str(i): int(n) for i, n in enumerate(counts)},
                vegetation_fraction=float(counts[4] / scl.size),
                valid_pixels=int(valid.sum()), cloud_pixels=int(cloud.sum()),
                valid_fraction=float(valid.mean()), cloud_fraction=float(cloud.mean()),
                shadow_fraction=float((scl == 3).mean()), nodata_fraction=float((scl == 0).mean()),
                unclassified_fraction=float((scl == 7).mean()))


def previews(folder):
    case = json.loads((folder / "aligned.json").read_text(encoding="utf-8"))
    validate_sequence(case["frames"])
    case["frames"] = [render(folder, f) for f in case["frames"]]
    case["overlays"] = {f["role"]: f["cloud"] for f in case["frames"]}
    case["mask_policy"] = {"valid_scl": [4, 5, 6, 7], "cloud_scl": [8, 9, 10]}
    case["scl_legend"] = [{"value": i, "label": label, "color": "#" + COLORS[i]}
                          for i, label in enumerate(CLASSES)]
    (folder / "previews.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    return case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing aligned.json")
    for frame in previews(parser.parse_args().folder)["frames"]:
        print(frame["role"], frame["acquired"], "valid", f"{frame['valid_fraction']:.2%}",
              "cloud", f"{frame['cloud_fraction']:.2%}")
