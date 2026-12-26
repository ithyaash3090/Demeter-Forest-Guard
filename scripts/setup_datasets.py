"""Dataset installer and verifier for Demeter - Forest Guard teammates.

Downloads public datasets locally into the gitignored `datasets/` folder:
- `brazil_hackathon`: GFW alerts, NASA FIRMS fire CSVs, WDPA lookups,
  Sentinel-2 L2A 10 m chips, Hansen GFC 2024 masks, and NDVI alert points.
- `Forest-Change`: Pinned Hugging Face ZIP (JimmyBrocko/Forest-Change) with SHA-256 check.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = REPO_ROOT / "datasets"

FOREST_CHANGE_URL = (
    "https://huggingface.co/datasets/JimmyBrocko/Forest-Change/resolve/"
    "e8b25bf09c85ec85633d1b1b554f7bb23e47724d/Forest-Change-dataset.zip"
)
FOREST_CHANGE_SHA256 = "424931a075f00f8cf21d4d2f622df688de559494844df4876b59bde13d3d855d"

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
GFW_API_BASE = "https://data-api.globalforestwatch.org"

FIRMS_FEED_URLS = (
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_America_7d.csv",
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_South_America_7d.csv",
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_America_7d.csv",
)

BRAZIL_SITES = (
    {
        "site_id": "para_hotspot_north",
        "description": "Para adm1=14 adm2=84 top Q4 2026 integrated alert + VIIRS fire hotspot (non-protected)",
        "lat": -1.64606,
        "lon": -56.03738,
        "utm_epsg": 32721,
        "hansen_tile": "00N_060W",
    },
    {
        "site_id": "para_hotspot_itaituba",
        "description": "Para adm1=14 adm2=104 VIIRS fire + clearing site (non-protected)",
        "lat": -4.15730,
        "lon": -55.14162,
        "utm_epsg": 32721,
        "hansen_tile": "00N_060W",
    },
    {
        "site_id": "para_hotspot_xingu",
        "description": "Para adm1=14 adm2=129 late-2026 fire site (non-protected)",
        "lat": -2.87195,
        "lon": -51.77923,
        "utm_epsg": 32722,
        "hansen_tile": "00N_060W",
    },
    {
        "site_id": "tumucumaque_pa",
        "description": "Parque do Tumucumaque (WDPA 10801) protected Indigenous Area hotspot",
        "lat": 1.50000,
        "lon": -55.00000,
        "utm_epsg": 32621,
        "hansen_tile": "10N_060W",
    },
)

CHIP_SIZE_PX = 512
PIXEL_SIZE_M = 10.0
SCL_VALID_CLASSES = (4, 5, 6, 7)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def rel_posix(path: Path) -> str:
    """Return a repository-relative POSIX path string."""
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def install_forest_change(datasets_root: Path) -> Path:
    """Download and checksum-verify Forest-Change-dataset.zip."""
    target = datasets_root / "Forest-Change" / "Forest-Change-dataset.zip"
    if target.is_file() and sha256_file(target) == FOREST_CHANGE_SHA256:
        print(f"[ok] Forest-Change already verified: {target}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(".zip.part")
    for attempt in range(5):
        try:
            with urlopen(FOREST_CHANGE_URL, timeout=90) as resp, part_path.open("wb") as out:
                for chunk in iter(lambda: resp.read(256 * 1024), b""):
                    out.write(chunk)
            if sha256_file(part_path) != FOREST_CHANGE_SHA256:
                raise ValueError("SHA-256 mismatch on downloaded Forest-Change-dataset.zip")
            part_path.replace(target)
            print(f"[ok] Downloaded Forest-Change: {target}")
            return target
        except (OSError, ValueError) as exc:
            if attempt == 4:
                raise RuntimeError("Failed to download Forest-Change-dataset.zip") from exc
            time.sleep(2**attempt)
    return target


def _stream_http(requests_mod, url: str, dest: Path, params: dict | None = None) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests_mod.get(url, params=params, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with dest.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=256 * 1024):
                if chunk:
                    out.write(chunk)
    return dest.stat().st_size


def _download_tabular_feeds(requests_mod, bundle_root: Path) -> dict:
    gfw_dir = bundle_root / "gfw_alerts"
    firms_dir = bundle_root / "firms"
    tabular_meta: dict[str, dict] = {}

    gfw_queries = {
        "brazil_adm2_integrated_alerts_2026q4.csv": (
            f"{GFW_API_BASE}/dataset/gadm__integrated_alerts__adm2_daily_alerts/latest/download/csv",
            {
                "sql": (
                    "select iso,adm1,adm2,gfw_integrated_alerts__date,"
                    "gfw_integrated_alerts__confidence,wdpa_protected_areas__iucn_cat,"
                    "alert__count,alert_area__ha "
                    "from data where iso='BRA' and gfw_integrated_alerts__date >= '2026-10-01' "
                    "order by alert_area__ha desc limit 5000"
                )
            },
        ),
        "brazil_wdpa_integrated_alerts_2026q4.csv": (
            f"{GFW_API_BASE}/dataset/wdpa_protected_areas__integrated_alerts__daily_alerts/latest/download/csv",
            {
                "sql": (
                    "select wdpa_protected_area__id,wdpa_protected_area__name,"
                    "wdpa_protected_area__iucn_cat,wdpa_protected_area__iso,"
                    "gfw_integrated_alerts__date,gfw_integrated_alerts__confidence,"
                    "alert__count,alert_area__ha "
                    "from data where wdpa_protected_area__iso='BRA' "
                    "and gfw_integrated_alerts__date >= '2026-10-01' "
                    "order by alert_area__ha desc limit 5000"
                )
            },
        ),
        "para_viirs_fire_alerts_2026q4.csv": (
            f"{GFW_API_BASE}/dataset/nasa_viirs_fire_alerts/latest/download/csv",
            {
                "sql": (
                    'select latitude,longitude,alert__date,adm1,adm2,confidence__cat,'
                    '"frp__MW","bright_ti4__K",wdpa_protected_areas__iucn_cat '
                    "from data where iso='BRA' and adm1=14 and alert__date >= '2026-10-01' "
                    "order by alert__date desc limit 5000"
                )
            },
        ),
    }

    for fname, (url, params) in gfw_queries.items():
        dest = gfw_dir / fname
        size = _stream_http(requests_mod, url, dest, params=params)
        rows = max(0, sum(1 for _ in dest.open(encoding="utf-8")) - 1)
        tabular_meta[fname] = {"path": rel_posix(dest), "bytes": size, "rows": rows}
        print(f"  [tabular] {fname}: {rows} rows")

    for url in FIRMS_FEED_URLS:
        fname = url.rsplit("/", 1)[-1]
        dest = firms_dir / fname
        size = _stream_http(requests_mod, url, dest)
        rows = max(0, sum(1 for _ in dest.open(encoding="utf-8")) - 1)
        tabular_meta[fname] = {"path": rel_posix(dest), "bytes": size, "rows": rows}
        print(f"  [tabular] {fname}: {rows} rows")

    wdpa_lookups = {}
    for site in BRAZIL_SITES:
        resp = requests_mod.get(
            f"{GFW_API_BASE}/dataset/wdpa_protected_areas/latest/features",
            params={"lat": site["lat"], "lng": site["lon"], "z": 10},
            timeout=20,
        )
        wdpa_lookups[site["site_id"]] = resp.json().get("data", []) if resp.ok else []

    wdpa_file = gfw_dir / "site_wdpa_lookups.json"
    wdpa_file.write_text(json.dumps(wdpa_lookups, indent=2), encoding="utf-8")
    tabular_meta[wdpa_file.name] = {
        "path": rel_posix(wdpa_file),
        "bytes": wdpa_file.stat().st_size,
        "rows": None,
    }
    return tabular_meta


def install_brazil_bundle(datasets_root: Path) -> Path:
    """Download the aligned Brazil Sentinel-2, GFW, FIRMS, and Hansen bundle."""
    try:
        import numpy as np
        import rasterio
        import requests
        from PIL import Image
        from rasterio.crs import CRS
        from rasterio.transform import from_origin
        from rasterio.warp import Resampling, reproject, transform as warp_transform
    except ImportError as exc:
        raise RuntimeError(
            "Missing geospatial dependencies. Install first with:\n"
            "  pip install -r requirements-datasets.txt"
        ) from exc

    bundle_root = datasets_root / "brazil_hackathon"
    bundle_root.mkdir(parents=True, exist_ok=True)
    summary: dict = {"tabular": _download_tabular_feeds(requests, bundle_root), "sites": []}

    def build_site_grid(lat: float, lon: float, epsg: int):
        dst_crs = CRS.from_epsg(epsg)
        xs, ys = warp_transform(CRS.from_epsg(4326), dst_crs, [lon], [lat])
        cx = round(xs[0] / PIXEL_SIZE_M) * PIXEL_SIZE_M
        cy = round(ys[0] / PIXEL_SIZE_M) * PIXEL_SIZE_M
        half = (CHIP_SIZE_PX * PIXEL_SIZE_M) / 2.0
        transform = from_origin(cx - half, cy + half, PIXEL_SIZE_M, PIXEL_SIZE_M)
        bx, by = warp_transform(dst_crs, CRS.from_epsg(4326), [cx - half, cx + half], [cy - half, cy + half])
        return dst_crs, transform, [min(bx), min(by), max(bx), max(by)]

    def warp_cog(url: str, dst_crs, dst_transform, out_path: Path, count: int, dtype, resampling):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(url) as src:
            dst = np.zeros((count, CHIP_SIZE_PX, CHIP_SIZE_PX), dtype=dtype)
            for idx in range(1, count + 1):
                reproject(
                    source=rasterio.band(src, idx),
                    destination=dst[idx - 1],
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=resampling,
                )
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=CHIP_SIZE_PX,
            width=CHIP_SIZE_PX,
            count=count,
            dtype=dtype,
            crs=dst_crs,
            transform=dst_transform,
            compress="deflate",
        ) as dst_ds:
            dst_ds.write(dst)
        return dst

    def find_stac_item(bbox, dt_range: str, max_cloud=None, min_cloud=None, used=()):
        resp = requests.post(
            STAC_SEARCH_URL,
            json={"collections": ["sentinel-2-l2a"], "bbox": bbox, "datetime": dt_range, "limit": 40},
            timeout=30,
        )
        resp.raise_for_status()
        matches = []
        for feat in resp.json().get("features", []):
            if feat["id"] in used:
                continue
            cc = feat["properties"].get("eo:cloud_cover", 100.0)
            if max_cloud is not None and cc > max_cloud:
                continue
            if min_cloud is not None and cc < min_cloud:
                continue
            if "scl" in feat["assets"] and "visual" in feat["assets"]:
                matches.append((cc, feat))
        if not matches:
            return None
        matches.sort(key=lambda pair: pair[0] if max_cloud is not None else -pair[0])
        return matches[0][1]

    for site in BRAZIL_SITES:
        sid = site["site_id"]
        print(f"[site] Fetching {sid}...")
        dst_crs, dst_transform, bbox = build_site_grid(site["lat"], site["lon"], site["utm_epsg"])
        hansen_dir = bundle_root / "hansen_gfc" / sid
        tile = site["hansen_tile"]
        loss_arr = warp_cog(
            f"https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/Hansen_GFC-2024-v1.12_lossyear_{tile}.tif",
            dst_crs,
            dst_transform,
            hansen_dir / "lossyear.tif",
            1,
            "uint8",
            Resampling.nearest,
        )[0]
        tc_arr = warp_cog(
            f"https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/Hansen_GFC-2024-v1.12_treecover2000_{tile}.tif",
            dst_crs,
            dst_transform,
            hansen_dir / "treecover2000.tif",
            1,
            "uint8",
            Resampling.nearest,
        )[0]

        observations = {}
        used_ids: set[str] = set()
        windows = (
            ("A_before", "2024-07-01T00:00:00Z/2025-10-31T23:59:59Z", 15.0, None),
            ("B_alert", "2026-08-15T00:00:00Z/2026-11-15T23:59:59Z", 25.0, None),
            ("C_clear", "2026-11-16T00:00:00Z/2026-12-24T23:59:59Z", 25.0, None),
            ("C_cloudy", "2026-11-15T00:00:00Z/2026-12-24T23:59:59Z", None, 65.0),
        )
        for role, dt_range, max_cc, min_cc in windows:
            item = find_stac_item(bbox, dt_range, max_cc, min_cc, used_ids)
            if item is None and role == "C_clear" and "B_alert" in observations:
                b_date = observations["B_alert"]["datetime"][:10]
                item = find_stac_item(bbox, f"{b_date}T23:59:59Z/2026-12-24T23:59:59Z", 35.0, None, used_ids)
            if item is None:
                continue
            used_ids.add(item["id"])
            role_dir = bundle_root / "sentinel2" / sid / role
            assets = item["assets"]
            vis = warp_cog(assets["visual"]["href"], dst_crs, dst_transform, role_dir / "visual_rgb.tif", 3, "uint8", Resampling.bilinear)
            warp_cog(assets["red"]["href"], dst_crs, dst_transform, role_dir / "B04_red.tif", 1, "uint16", Resampling.bilinear)
            warp_cog(assets["green"]["href"], dst_crs, dst_transform, role_dir / "B03_green.tif", 1, "uint16", Resampling.bilinear)
            warp_cog(assets["blue"]["href"], dst_crs, dst_transform, role_dir / "B02_blue.tif", 1, "uint16", Resampling.bilinear)
            warp_cog(assets["nir"]["href"], dst_crs, dst_transform, role_dir / "B08_nir.tif", 1, "uint16", Resampling.bilinear)
            scl = warp_cog(assets["scl"]["href"], dst_crs, dst_transform, role_dir / "SCL.tif", 1, "uint8", Resampling.nearest)[0]

            valid_mask = np.isin(scl, SCL_VALID_CLASSES)
            Image.fromarray(np.transpose(vis, (1, 2, 0))).save(role_dir / "visual_preview.png")
            Image.fromarray(valid_mask.astype(np.uint8) * 255).save(role_dir / "valid_mask_preview.png")
            observations[role] = {
                "stac_id": item["id"],
                "datetime": item["properties"]["datetime"],
                "scene_cloud_cover": item["properties"].get("eo:cloud_cover"),
                "chip_valid_pct": round(float(valid_mask.mean()) * 100.0, 2),
                "path": rel_posix(role_dir),
            }

        summary["sites"].append(
            {
                "site_id": sid,
                "description": site["description"],
                "center_lat": site["lat"],
                "center_lon": site["lon"],
                "bbox_wgs84": bbox,
                "crs": f"EPSG:{site['utm_epsg']}",
                "pixel_m2": PIXEL_SIZE_M * PIXEL_SIZE_M,
                "shape": [CHIP_SIZE_PX, CHIP_SIZE_PX],
                "hansen_2024_loss_pixels": int((loss_arr == 24).sum()),
                "hansen_any_loss_pixels": int((loss_arr > 0).sum()),
                "hansen_mean_treecover2000_pct": round(float(tc_arr.mean()), 2),
                "observations": observations,
            }
        )

    # Derive NDVI change candidate points
    wdpa_map = json.loads((bundle_root / "gfw_alerts" / "site_wdpa_lookups.json").read_text(encoding="utf-8"))
    fires = []
    with (bundle_root / "gfw_alerts" / "para_viirs_fire_alerts_2026q4.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            fires.append((float(row["latitude"]), float(row["longitude"]), float(row["frp__MW"])))

    alert_rows = []
    alert_idx = 1
    for site in summary["sites"]:
        sid = site["site_id"]
        s2_dir = bundle_root / "sentinel2" / sid
        obs_b = site["observations"]["B_alert"]
        obs_c = site["observations"]["C_clear"]

        with rasterio.open(s2_dir / "A_before" / "B04_red.tif") as ds:
            red_a, tfm, crs = ds.read(1).astype(np.float32), ds.transform, ds.crs
        nir_a = rasterio.open(s2_dir / "A_before" / "B08_nir.tif").read(1).astype(np.float32)
        scl_a = rasterio.open(s2_dir / "A_before" / "SCL.tif").read(1)
        red_b = rasterio.open(s2_dir / "B_alert" / "B04_red.tif").read(1).astype(np.float32)
        nir_b = rasterio.open(s2_dir / "B_alert" / "B08_nir.tif").read(1).astype(np.float32)
        scl_b = rasterio.open(s2_dir / "B_alert" / "SCL.tif").read(1)
        red_c = rasterio.open(s2_dir / "C_clear" / "B04_red.tif").read(1).astype(np.float32)
        nir_c = rasterio.open(s2_dir / "C_clear" / "B08_nir.tif").read(1).astype(np.float32)
        scl_c = rasterio.open(s2_dir / "C_clear" / "SCL.tif").read(1)
        hansen = rasterio.open(bundle_root / "hansen_gfc" / sid / "lossyear.tif").read(1)

        ndvi_a = (nir_a - red_a) / (nir_a + red_a + 1e-6)
        ndvi_b = (nir_b - red_b) / (nir_b + red_b + 1e-6)
        ndvi_c = (nir_c - red_c) / (nir_c + red_c + 1e-6)
        valid_ab = np.isin(scl_a, SCL_VALID_CLASSES) & np.isin(scl_b, SCL_VALID_CLASSES)
        valid_ac = valid_ab & np.isin(scl_c, SCL_VALID_CLASSES)
        loss_ab = valid_ab & (ndvi_a >= 0.45) & ((ndvi_a - ndvi_b) >= 0.20)
        loss_ac = valid_ac & (ndvi_a >= 0.45) & ((ndvi_a - ndvi_c) >= 0.20)
        wdpa_names = "; ".join(w.get("name", "") for w in wdpa_map.get(sid, []))

        for r0 in range(0, CHIP_SIZE_PX, 16):
            for c0 in range(0, CHIP_SIZE_PX, 16):
                patch_ab = loss_ab[r0 : r0 + 16, c0 : c0 + 16]
                cnt = int(patch_ab.sum())
                if cnt < 15:
                    continue
                patch_vac = valid_ac[r0 : r0 + 16, c0 : c0 + 16]
                patch_ac = loss_ac[r0 : r0 + 16, c0 : c0 + 16]
                valid_c = int((patch_ab & patch_vac).sum())
                pers = round(int((patch_ab & patch_ac).sum()) / valid_c, 4) if valid_c > 0 else ""
                rr, cc = np.where(patch_ab)
                ux, uy = rasterio.transform.xy(tfm, r0 + float(rr.mean()), c0 + float(cc.mean()))
                lon, lat = warp_transform(crs, CRS.from_epsg(4326), [ux], [uy])
                lat_v, lon_v = round(lat[0], 6), round(lon[0], 6)
                fire_hits = [f for f in fires if abs(f[0] - lat_v) <= 0.02 and abs(f[1] - lon_v) <= 0.02]
                alert_rows.append(
                    {
                        "alert_id": f"S2-NDVI-{alert_idx:04d}",
                        "site_id": sid,
                        "source": "Sentinel2-NDVI-Change",
                        "latitude": lat_v,
                        "longitude": lon_v,
                        "alert_date": obs_b["datetime"][:10],
                        "followup_date": obs_c["datetime"][:10],
                        "changed_pixels": cnt,
                        "area_ha": round(cnt * 0.01, 2),
                        "mean_ndvi_drop": round(
                            float((ndvi_a[r0 : r0 + 16, c0 : c0 + 16] - ndvi_b[r0 : r0 + 16, c0 : c0 + 16])[patch_ab].mean()),
                            4,
                        ),
                        "persistence_ac": pers,
                        "hansen_loss_overlap_px": int((hansen[r0 : r0 + 16, c0 : c0 + 16] > 0).sum()),
                        "nearby_viirs_fires": len(fire_hits),
                        "max_fire_frp_mw": round(max((f[2] for f in fire_hits), default=0.0), 2),
                        "wdpa_protected_area": wdpa_names,
                    }
                )
                alert_idx += 1

    alerts_csv = bundle_root / "gfw_alerts" / "site_alert_points.csv"
    with alerts_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(alert_rows[0].keys()))
        writer.writeheader()
        writer.writerows(alert_rows)

    summary["tabular"][alerts_csv.name] = {
        "path": rel_posix(alerts_csv),
        "bytes": alerts_csv.stat().st_size,
        "rows": len(alert_rows),
    }
    manifest_path = bundle_root / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Brazil dataset bundle ready: {bundle_root}")
    return manifest_path


def verify_datasets(datasets_root: Path) -> int:
    """Verify local dataset files exist and pass checksum checks."""
    required = [
        datasets_root / "brazil_hackathon" / "manifest.json",
        datasets_root / "brazil_hackathon" / "gfw_alerts" / "site_alert_points.csv",
        datasets_root / "brazil_hackathon" / "gfw_alerts" / "brazil_adm2_integrated_alerts_2026q4.csv",
        datasets_root / "brazil_hackathon" / "gfw_alerts" / "brazil_wdpa_integrated_alerts_2026q4.csv",
        datasets_root / "brazil_hackathon" / "gfw_alerts" / "para_viirs_fire_alerts_2026q4.csv",
        datasets_root / "brazil_hackathon" / "gfw_alerts" / "site_wdpa_lookups.json",
        datasets_root / "brazil_hackathon" / "firms" / "J1_VIIRS_C2_South_America_7d.csv",
        datasets_root / "brazil_hackathon" / "firms" / "J2_VIIRS_C2_South_America_7d.csv",
        datasets_root / "brazil_hackathon" / "firms" / "MODIS_C6_1_South_America_7d.csv",
        datasets_root / "Forest-Change" / "Forest-Change-dataset.zip",
    ]

    for site in BRAZIL_SITES:
        sid = site["site_id"]
        required.append(datasets_root / "brazil_hackathon" / "hansen_gfc" / sid / "lossyear.tif")
        required.append(datasets_root / "brazil_hackathon" / "hansen_gfc" / sid / "treecover2000.tif")
        for role in ("A_before", "B_alert", "C_clear", "C_cloudy"):
            required.append(datasets_root / "brazil_hackathon" / "sentinel2" / sid / role / "visual_rgb.tif")
            required.append(datasets_root / "brazil_hackathon" / "sentinel2" / sid / role / "SCL.tif")

    missing = [p for p in required if not p.is_file()]
    if missing:
        print("Missing local dataset files:", file=sys.stderr)
        for p in missing:
            print(f"  - {p}", file=sys.stderr)
        return 1

    fc_zip = datasets_root / "Forest-Change" / "Forest-Change-dataset.zip"
    if sha256_file(fc_zip) != FOREST_CHANGE_SHA256:
        print(f"Checksum mismatch for {fc_zip}", file=sys.stderr)
        return 1

    total_files = sum(1 for p in datasets_root.rglob("*") if p.is_file())
    total_mb = sum(p.stat().st_size for p in datasets_root.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[ok] Verified all datasets under {datasets_root} ({total_files} files, {total_mb:.2f} MB)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Install both Brazil bundle and Forest-Change")
    parser.add_argument("--brazil", action="store_true", help="Install Brazil hackathon dataset bundle")
    parser.add_argument("--forest-change", action="store_true", help="Install Forest-Change ZIP")
    parser.add_argument("--verify", action="store_true", help="Verify local datasets")
    parser.add_argument("--root", type=Path, default=DATASETS_ROOT, help="Target datasets folder")
    args = parser.parse_args()

    if not any((args.all, args.brazil, args.forest_change, args.verify)):
        args.all = True

    if args.all or args.forest_change:
        install_forest_change(args.root)
    if args.all or args.brazil:
        install_brazil_bundle(args.root)
    if args.verify or args.all:
        return verify_datasets(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
