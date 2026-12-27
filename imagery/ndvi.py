"""Create dated NDVI and signed drop GeoTIFFs from a verified Phase 1 case.

Run python -m imagery.ndvi build/phase1/BR051/clear build/phase2/BR051/clear
Only use the team's offset-corrected Earth Search chips. Their common scale
cancels in the ratio. A positive drop means less greenness at the later date.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio import Affine

from .align import grid_of
from .contract import verify_files
from .previews import classify

MIN_BASELINE = 0.45
MIN_DROP = 0.20
MISSING = -9999


def ndvi(red, nir, scl):
    red, nir = (np.asarray(x, dtype=np.float64) for x in (red, nir))
    if red.shape != nir.shape or red.shape != scl.shape:
        raise ValueError("Band shapes differ")
    usable, _ = classify(scl)
    valid = usable & np.isfinite(red) & np.isfinite(nir) & (red > 0) & (nir > 0)
    values = np.full(red.shape, np.nan)
    values[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid])
    return values


def compare(earlier, later):
    """Unknown pixels stay unknown even if the baseline is below threshold."""
    if earlier.shape != later.shape:
        raise ValueError("NDVI shapes differ")
    drop = earlier - later
    # Preserve inclusive boundaries after floating point subtraction.
    changed = (earlier >= MIN_BASELINE) & (drop >= MIN_DROP - 1e-12)
    return drop, np.where(np.isfinite(drop), changed, 255).astype("uint8")


def read_frame(folder, frame):
    bands = []
    for name in ("red", "nir", "scl"):
        with rasterio.open(folder / frame[name]) as src:
            dtype = "uint8" if name == "scl" else "uint16"
            if src.dtypes != (dtype,) or grid_of(src) != frame["grid"]:
                raise ValueError(f"Unexpected grid or band count for {name}")
            bands.append(src.read(1, masked=True).filled(0))
    return ndvi(*bands)


def build_ndvi(folder, output):
    if output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Write NDVI layers outside the source bundle")
    case = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    verify_files(case, folder)
    frames = {f["role"]: f for f in case["frames"]}
    values = {role: read_frame(folder, frame) for role, frame in frames.items()}
    grid = frames["A"]["grid"]
    output.mkdir(parents=True, exist_ok=True)
    report = dict(case_id=case["case_id"], grid=grid, min_baseline=MIN_BASELINE,
                  min_drop=MIN_DROP, layers={})

    def write(name, roles, data, binary=False):
        valid = data != 255 if binary else np.isfinite(data)
        summary = dict(path=f"{name}.tif", roles=roles,
                       scenes=[frames[r]["stac_id"] for r in roles],
                       dates=[frames[r]["acquired"] for r in roles],
                       usable_pixels=int(valid.sum()), unknown_pixels=int((~valid).sum()),
                       nodata=255 if binary else MISSING)
        if binary:
            summary["flagged_pixels"] = int((data == 1).sum())
        elif valid.any():
            summary.update(minimum=float(data[valid].min()), maximum=float(data[valid].max()))
        report["layers"][name] = summary
        if not binary:
            data = np.where(np.isfinite(data), data, MISSING).astype("float32")
        with rasterio.open(output / f"{name}.tif", "w", driver="GTiff", count=1,
                           width=data.shape[1], height=data.shape[0], dtype=data.dtype,
                           transform=Affine(*grid["transform"]), crs=grid["crs"],
                           compress="deflate", nodata=255 if binary else MISSING) as dst:
            dst.write(data, 1)
            dst.set_band_description(1, name)
            dst.update_tags(case_id=case["case_id"], roles=roles,
                            scenes=",".join(frames[r]["stac_id"] for r in roles),
                            dates=",".join(frames[r]["acquired"] for r in roles))
            if binary:
                dst.update_tags(min_baseline=MIN_BASELINE, min_drop=MIN_DROP)

    for role, data in values.items():
        write(f"ndvi_{role}", role, data)
    for pair in ("AB", "AC", "BC"):
        drop, mask = compare(*(values[r] for r in pair))
        write(f"drop_{pair}", pair, drop)
        if pair.startswith("A"):
            write(f"candidate_{pair}", pair, mask, binary=True)
    (output / "ndvi.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                      encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_ndvi(args.folder, args.output)
