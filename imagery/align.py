"""Align one indexed Sentinel-2 sequence onto its baseline grid."""

import argparse
import json
import re
from pathlib import Path

import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds

from .evidence import validate_sequence

BANDS = {"rgb": "visual_rgb.tif", "red": "B04_red.tif", "nir": "B08_nir.tif",
         "blue": "B02_blue.tif", "green": "B03_green.tif", "scl": "SCL.tif"}


def grid_of(src):
    t = src.transform
    epsg = src.crs.to_epsg() if src.crs else None
    if not epsg or not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        raise ValueError("Expected a projected WGS84 UTM reference")
    if (t.a, t.b, t.d, t.e) != (10, 0, 0, -10):
        raise ValueError("Expected a north-up baseline at 10 metres")
    return dict(crs=src.crs.to_string(), size=[src.width, src.height],
                transform=list(t)[:6], pixel_size_m=10)


def warp(source, target, reference, categorical=False):
    """Zero marks nodata in the installer chips. Never interpolate SCL labels."""
    with rasterio.open(source) as src:
        if not src.crs:
            raise ValueError(f"No CRS on {source}")
        if categorical and (src.count != 1 or src.dtypes != ("uint8",)):
            raise ValueError("Expected a single byte classification band")
        left, bottom, right, top = transform_bounds(src.crs, reference.crs, *src.bounds)
        r = reference.bounds
        if left >= r.right or right <= r.left or top <= r.bottom or bottom >= r.top:
            raise ValueError(f"No overlap with baseline for {source}")
        profile = dict(driver="GTiff", height=reference.height, width=reference.width,
                       count=src.count, dtype=src.dtypes[0], crs=reference.crs,
                       transform=reference.transform, nodata=0, compress="deflate")
        with rasterio.open(target, "w", **profile) as dst:
            for band in src.indexes:
                reproject(rasterio.band(src, band), rasterio.band(dst, band),
                          src_nodata=src.nodata if src.nodata is not None else 0,
                          dst_nodata=0, resampling=Resampling.nearest if categorical
                          else Resampling.bilinear)
    with rasterio.open(target) as aligned:
        if grid_of(aligned) != grid_of(reference):
            raise ValueError(f"Grid mismatch on {target}")


def align(site, root, output, cloudy=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", site):
        raise ValueError("Expected one site ID")
    catalog = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    sites = {s["site_id"]: s for s in catalog["sites"]}
    if len(sites) != len(catalog["sites"]):
        raise ValueError("Duplicate site IDs in catalog")
    if site not in sites:
        raise ValueError(f"No verified index for {site}. Available sites: {sorted(sites)}")
    observations = sites[site]["observations"]
    roles = ("A_before", "B_alert", "C_cloudy" if cloudy else "C_clear")
    for role in roles:
        if role not in observations:
            raise ValueError(f"Missing {role} for {site}. No substitute was selected.")
    base = root / "sentinel2" / site
    frames = []
    with rasterio.open(base / roles[0] / BANDS["rgb"]) as reference:
        grid = grid_of(reference)
        bounds = transform_bounds(reference.crs, "EPSG:4326", *reference.bounds)
        for letter, role in zip("ABC", roles):
            item = observations[role]
            if item["datetime"][:10].replace("-", "") not in item["stac_id"].split("_"):
                raise ValueError(f"Catalog scene date mismatch for {role}")
            frames.append(dict(role=letter, acquired=item["datetime"][:10],
                               acquired_utc=item["datetime"],
                               stac_id=item["stac_id"], grid=grid, source_role=role,
                               scene_cloud_pct=item.get("scene_cloud_cover")))
            if "index_scene_id" in item:
                frames[-1]["index_scene_id"] = item["index_scene_id"]
        validate_sequence(frames)
        for frame in frames:
            folder = output / frame["role"]
            folder.mkdir(parents=True, exist_ok=True)
            for key, filename in BANDS.items():
                src = base / frame["source_role"] / filename
                with rasterio.open(src) as layer:
                    if layer.tags().get("scene", frame["stac_id"]) != frame["stac_id"]:
                        raise ValueError(f"Scene mismatch for {src}")
                    if layer.count != (3 if key == "rgb" else 1) or layer.dtypes[0] != (
                        "uint8" if key in ("scl", "rgb") else "uint16"
                    ):
                        raise ValueError(f"Unexpected band layout for {src}")
                path = folder / filename
                if src.resolve() == path.resolve():
                    raise ValueError("Keep derived layers separate from the input")
                warp(src, path, reference, categorical=key == "scl")
                frame[key] = path.relative_to(output).as_posix()
    result = dict(case_id=site, source="Sentinel-2 L2A", version=1, alert_date=None,
                  frames=frames, followup=roles[-1], bbox_wgs84=list(bounds))
    (output / "aligned.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site")
    parser.add_argument("--root", type=Path, default=Path("datasets/brazil_hackathon"))
    parser.add_argument("--cloudy", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("build/phase1"))
    args = parser.parse_args()
    folder = args.output / args.site / ("cloudy" if args.cloudy else "clear")
    align(args.site, args.root, folder, args.cloudy)
    print(folder / "aligned.json")
