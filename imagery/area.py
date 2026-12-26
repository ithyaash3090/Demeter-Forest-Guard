"""Projected area estimates only for verified, co-registered Phase 1 imagery."""

import math

import rasterio
from rasterio.warp import transform_bounds

from .align import grid_of
from .contract import verify_files


def verified_pixel_area(case, folder):
    """Return square metres or None. Require matching bounds and actual headers."""
    if case.get("source") != "Sentinel-2 L2A" or case.get("simulated"):
        return None
    try:
        verify_files(case, folder)
        grid = case["frames"][0]["grid"]
        # The aligned grid comes from A. B and C can be reprojected across zones.
        tile = case["frames"][0]["stac_id"].split("_")[1]
        if tile[2] not in "CDEFGHJKLMNPQRSTUVWX":
            return None
        expected = (32600 if tile[2] >= "N" else 32700) + int(tile[:2])
        if grid["crs"] != f"EPSG:{expected}":
            return None
        for frame in case["frames"]:
            for band in ("red", "nir", "scl", "rgb"):
                with rasterio.open(folder / frame[band]) as src:
                    if grid_of(src) != grid:
                        return None
                    if src.crs.linear_units_factor[1] != 1:
                        return None
                    bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                    if not all(math.isclose(a, b, abs_tol=1e-7, rel_tol=0)
                               for a, b in zip(bounds, case["bbox_wgs84"], strict=True)):
                        return None
        a, b, _, d, e, _ = grid["transform"]
        return abs(a * e - b * d)
    except (ValueError, KeyError, TypeError, OSError, rasterio.errors.RasterioError):
        return None


def hectares(pixels, pixel_area_m2):
    """Preserve the distinction between an observed zero and an unknown area."""
    if type(pixels) is not int or pixels < 0 or pixel_area_m2 != 100:
        return None
    return pixels * pixel_area_m2 / 10000
