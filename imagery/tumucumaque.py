"""Independently compare a historical GFC chip with three later RGB observations."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

from .align import grid_of

SITE = "tumucumaque_pa"
INDEX = Path(__file__).resolve().parents[1] / "frontend/src/sites.json"
CUTOFF = date(2024, 12, 31)


def chronology(frames, observations):
    dates = []
    for role, key, frame in zip("ABC", ("A_before", "B_alert", "C_clear"), frames, strict=True):
        obs = observations[key]
        day = date.fromisoformat(frame["acquired"])
        if (frame["role"] != role or obs["datetime"][:10] != day.isoformat()
                or frame["stac_id"] != obs["stac_id"]
                or day.strftime("%Y%m%d") not in obs["stac_id"].split("_")):
            raise ValueError(f"Unexpected acquisition for {role}")
        dates.append(day)
    a, b, c = dates
    if not CUTOFF < a < b < c or b.year != 2026 or c.year != 2026:
        raise ValueError("Expected three ordered observations after the GFC cutoff with B/C in 2026")
    return dict(days_after_cutoff=[(d - CUTOFF).days for d in dates],
                days_ab=(b - a).days, days_bc=(c - b).days)


def compare(loss, canopy, images, masks):
    """Count aligned samples. A masked value cannot become a recorded zero."""
    shape = loss.shape
    if (len(shape) != 2 or not loss.size or canopy.shape != shape
            or len(images) != 3 or len(masks) != 3
            or any(m.shape != shape or m.dtype != bool for m in masks)
            or any(i.shape != (*shape, 3) or i.dtype != np.uint8 for i in images)):
        raise ValueError("Expected registered RGB, visibility and reference layers")
    for band, maximum in ((loss, 24), (canopy, 100)):
        if not np.isin(band.compressed(), np.arange(maximum + 1)).all():
            raise ValueError("Invalid GFC code")
    known = ~np.ma.getmaskarray(loss)
    recorded = known & (loss.data > 0)
    a, b, c = masks

    def changed(image):
        # Independently reproduce the normalized Euclidean RGB threshold of 0.5.
        delta = image.astype(np.int32) - images[0]
        return 4 * (delta * delta).sum(axis=2) >= 3 * 255**2

    initial = a & b & changed(images[1])
    visible = initial & c
    persistent = visible & changed(images[2])

    def breakdown(group):
        return dict(total=int(group.sum()), unknown=int((group & ~known).sum()),
                    no_loss_code=int((group & known & ~recorded).sum()),
                    historical_loss=int((group & recorded).sum()) if (group & known).any() else None)

    return dict(tile=breakdown(np.ones(shape, bool)), usable_ab=int((a & b).sum()),
                flags=breakdown(initial), visible=breakdown(visible), persistent=breakdown(persistent),
                persistent_fraction=float(persistent.sum() / visible.sum()) if visible.any() else None,
                canopy2000_mean_pct=round(float(canopy.mean()), 2) if canopy.count() else None,
                loss_by_year={str(2000 + int(k)): int(v) for k, v in
                              zip(*np.unique(loss.data[recorded], return_counts=True))})


def audit(root):
    meta = json.loads(INDEX.read_text(encoding="utf-8"))[SITE]
    sites = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["sites"]
    site, = [s for s in sites if s["site_id"] == SITE]
    timing = chronology(meta["frames"], site["observations"])
    hashes = {}
    history = root / "hansen_gfc" / SITE
    with rasterio.open(history / "lossyear.tif") as source:
        grid = grid_of(source)
        x, y = transform("EPSG:4326", source.crs, [meta["longitude"]], [meta["latitude"]])
        cx, cy = source.transform * (source.width / 2, source.height / 2)
        if (grid["crs"] != site["crs"] or list(source.shape) != site["shape"]
                or max(abs(x[0] - cx), abs(y[0] - cy)) > 5):
            raise ValueError("Unexpected Tumucumaque footprint")

    def read(path, count=1):
        with rasterio.open(path) as src:
            if grid_of(src) != grid or src.dtypes != ("uint8",) * count:
                raise ValueError(f"Grid or type mismatch for {path}")
            band = src.read(masked=True)
        hashes[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        return band[0] if count == 1 else band.transpose(1, 2, 0)

    loss = read(history / "lossyear.tif")
    canopy = read(history / "treecover2000.tif")
    images, masks = [], []
    for key in ("A_before", "B_alert", "C_clear"):
        folder = root / "sentinel2" / SITE / key
        rgb = read(folder / "visual_rgb.tif", 3)
        scl = read(folder / "SCL.tif")
        if not np.isin(scl.compressed(), np.arange(12)).all():
            raise ValueError("Invalid classification")
        masks.append(np.isin(scl.filled(0), [4, 5, 6, 7]) & ~np.ma.getmaskarray(rgb).any(axis=2))
        images.append(rgb.data)
    result = compare(loss, canopy, images, masks)
    if (result["tile"]["historical_loss"] != site["hansen_any_loss_pixels"]
            or result["loss_by_year"].get("2024", 0) != site["hansen_2024_loss_pixels"]
            or result["canopy2000_mean_pct"] != site["hansen_mean_treecover2000_pct"]):
        raise ValueError("Local GFC values disagree with installer manifest")
    return dict(case_id=SITE, source="Hansen GFC v1.12, 10N_060W", through=CUTOFF.isoformat(),
                grid=grid, frames=meta["frames"], timing=timing, sha256=hashes, counts=result,
                limits=["Loss year zero means no recorded loss through 2024 in this local chip.",
                        "The installer did not retain a separate source coverage mask.",
                        "Resampled 10 m cells repeat coarser observations.",
                        "RGB flags cannot validate forest loss, cause or legality. Keep review open."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/brazil_hackathon"))
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
