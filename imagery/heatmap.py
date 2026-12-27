"""Dated NDVI decline and boundary overlays in the native review pixel grid."""

import hashlib

import numpy as np
import rasterio
from PIL import Image

from .align import grid_of


def decline(values):
    """Fixed 0–0.6 NDVI drop scale. Transparent for missing data or no decline."""
    valid = np.isfinite(values) & (values > 0)
    amount = np.clip(np.where(valid, values, 0) / .6, 0, 1)
    palette = np.array([[255, 236, 130, 50], [255, 151, 45, 130],
                        [230, 66, 42, 180], [150, 16, 74, 210]])
    rgba = np.stack([np.interp(amount, [0, 1/3, 2/3, 1], channel)
                     for channel in palette.T], axis=-1).round().astype("uint8")
    rgba[~valid] = 0
    return Image.fromarray(rgba)


def layers(folder, dest, report):
    """Reuse the observed outlines. C decline may extend beyond the initial footprint."""
    result = {}
    for role in "ABC":
        target = dest / role
        target.mkdir(parents=True, exist_ok=True)
        boundary = f"{role}/outline.png"
        data = (folder / boundary).read_bytes()
        if hashlib.sha256(data).hexdigest() != report["sha256"][boundary]:
            raise ValueError("Unexpected boundary digest")
        with Image.open(folder / boundary) as image:
            if image.mode != "RGBA" or list(image.size) != report["grid"]["size"]:
                raise ValueError("Boundary grid mismatch")
        if dest.resolve() != folder.resolve():
            (dest / boundary).write_bytes(data)
        result[role] = dict(outline=boundary, acquired=report["frames"][role]["acquired"],
                            meaning=report["outlines"][role]["meaning"])
        if role == "A":
            continue
        pair = "A" + role
        name = f"drop_{pair}.tif"
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != report["sha256"][name]:
            raise ValueError("Unexpected decline raster digest")
        with rasterio.open(folder / name) as src:
            if (grid_of(src) != report["grid"] or src.tags().get("roles") != pair
                    or src.tags().get("case_id") != report["case_id"]):
                raise ValueError("Unexpected decline raster identity")
            values = src.read(1, masked=True).filled(np.nan)
        visible = int(np.isfinite(values).sum())
        result[role].update(observed_pixels=visible, heatmap=None)
        if visible:
            decline(values).save(target / "decline.png")
            result[role]["heatmap"] = f"{role}/decline.png"
    return dict(frames=result, scale=[0, .6], units="NDVI decrease from A",
                legend="Yellow to burgundy. Transparent means no decline or excluded. Check the validity mask.")
