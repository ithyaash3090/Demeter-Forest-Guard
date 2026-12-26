"""Report scene visibility separately from spectral data availability.

Run python -m imagery.visibility build/phase1/BR051/clear build/phase2/BR051/clear
Each transparent PNG uses the exact source grid, packaged with its affine
transform. White marks cloud and purple marks cloud shadow in obscured.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from .align import grid_of
from .contract import verify_files
from .previews import classify


def masks(scl):
    if scl.ndim != 2 or not scl.size or scl.dtype.kind not in "ui":
        raise ValueError("Expected a nonempty integer classification raster")
    usable, cloud = classify(scl)
    shadow = scl == 3
    return dict(usable=usable, cloud=cloud, shadow=shadow,
                other=~(usable | cloud | shadow))


def stats(mask):
    count = int(mask.sum())
    return dict(pixels=count, fraction=count / mask.size)


def intersections(usable):
    if len({a.shape for a in usable.values()}) != 1:
        raise ValueError("Coverage grids differ")
    return {pair: stats(np.logical_and.reduce([usable[r] for r in pair]))
            for pair in ("AB", "AC", "BC", "ABC") if all(r in usable for r in pair)}


def save_masks(folder, layers):
    folder.mkdir(parents=True, exist_ok=True)
    overlay = np.zeros((*layers["usable"].shape, 4), dtype="uint8")
    overlay[layers["cloud"]] = (255, 255, 255, 180)
    overlay[layers["shadow"]] = (116, 65, 180, 180)
    Image.fromarray(overlay).save(folder / "obscured.png")
    for name, mask in layers.items():
        Image.fromarray(mask).save(folder / f"{name}.png")


def build_visibility(folder, output):
    if output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Write visibility layers outside the source bundle")
    case = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    verify_files(case, folder)
    grid = case["frames"][0]["grid"]
    report = dict(case_id=case["case_id"], grid=grid, frames={})
    usable = {}
    for frame in case["frames"]:
        role = frame["role"]
        with rasterio.open(folder / frame["scl"]) as src:
            if grid_of(src) != grid or src.count != 1 or src.dtypes != ("uint8",):
                raise ValueError("Unexpected scene classification grid or type")
            layers = masks(src.read(1))
        counts = {name: stats(mask) for name, mask in layers.items()}
        if (counts["usable"]["fraction"] != frame["valid_fraction"]
                or counts["cloud"]["fraction"] != frame["cloud_fraction"]):
            raise ValueError("Classification disagrees with Phase 1")
        save_masks(output / role, layers)
        usable[role] = layers["usable"]
        report["frames"][role] = dict(
            acquired=frame["acquired"], stac_id=frame["stac_id"],
            total=usable[role].size, coverage=counts,
            assets={k: f"{role}/{k}.png" for k in (*layers, "obscured")})
    report["scl_intersections"] = intersections(usable)
    (output / "visibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_visibility(args.folder, args.output)
