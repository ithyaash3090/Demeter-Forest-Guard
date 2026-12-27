"""Copy documented, dated RGB previews into the ignored frontend evidence folder."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.compact_previews import compact_set
from scripts.july_rgb import render_july
from scripts.preview_release import publish

REPO = Path(__file__).resolve().parents[1]
SITES = REPO / "frontend" / "src" / "sites.json"
OUTPUT = REPO / "frontend" / "public" / "evidence"


def sentinel_previews(root):
    """Index the three-date Brazil sample by site and original scene ID."""
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    inputs = {}
    for row in rows:
        path = (root / PurePosixPath(row["preview_rgb"])).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"Preview outside Sentinel-2 dataset: {path}")
        grid = tuple(row[key] for key in ("epsg", "left_m", "top_m", "width_m", "height_m"))
        inputs[row["site_id"], row["scene_id"]] = (row["date"], path, grid)
    return inputs


def hotspot_previews(root):
    """Use the downloaded chip paths and shared grid recorded in its manifest."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    inputs = {}
    for site in manifest["sites"]:
        site_id = site["site_id"]
        grid = (site.get("crs"), tuple(site.get("bbox_wgs84", [])), tuple(site.get("shape", [])))
        for role, obs in site["observations"].items():
            path = root / "sentinel2" / site_id / role / "visual_preview.png"
            if root.name == "july_256" or not path.is_file():
                path = path.with_name("visual_rgb.tif")
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Source outside dataset")
            scene = obs.get("index_scene_id", obs["stac_id"])
            inputs[site_id, scene] = (obs["datetime"][:10], path, grid)
    return inputs


def stage_site(site_id, site, candidates, output, *, overlays=False, fire_csv=None, compact=False):
    """Require a matching date, scene ID and footprint across all three frames."""
    frames = site["frames"]
    if ([frame["role"] for frame in frames] != list("ABC")
            or not frames[0]["acquired"] < frames[1]["acquired"] < frames[2]["acquired"]):
        raise ValueError("Expected three ordered acquisition dates")
    matches = [candidates.get((site_id, frame["stac_id"])) for frame in frames]
    if len(frames) != 3 or any(match is None for match in matches):
        raise ValueError(f"No complete A/B/C preview series for {site_id}")
    if len({match[2] for match in matches}) != 1:
        raise ValueError(f"Preview footprints differ for {site_id}")
    for frame, (date, path, _) in zip(frames, matches):
        if date != frame["acquired"] or not path.is_file():
            raise ValueError(f"Missing or mismatched preview for {site_id} frame {frame['role']}")

    folder = output / site_id
    folder.mkdir(parents=True, exist_ok=True)
    index = {"case_id": site_id, "frames": []}
    # Validate every input before replacing a previously staged series.
    with TemporaryDirectory(dir=folder) as temp:
        pending = Path(temp)
        sizes = set()
        for frame, (_, path, _) in zip(frames, matches):
            filename = f"{frame['role']}-{frame['acquired']}.png"
            july = path.name == "visual_rgb.tif" and path.parts[-5:-3] == ("july_256", "sentinel2")
            with (render_july(path, frame) if july else Image.open(path)) as rgb:
                sizes.add(rgb.size)
                if july:
                    rgb.save(pending / filename, compress_level=3)
                elif path.suffix == ".tif":
                    rgb.convert("RGB").save(pending / filename)
                else:
                    rgb.verify()
                    copyfile(path, pending / filename)
            index["frames"].append({**frame, "layers": {"image": filename}})
        if len(sizes) != 1:
            raise ValueError(f"RGB dimensions differ for {site_id}")
        if overlays:
            from scripts.frontend_layers import add_layers
            add_layers(index, [match[1] for match in matches], pending, fire_csv, use_staged_rgb=True)
        sizes_bytes = compact_set(pending) if compact else None
        publish(pending, folder, index)
        return sizes_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=REPO / "datasets")
    parser.add_argument("--site", action="append", help="Stage a specific indexed site (repeatable)")
    parser.add_argument("--rgb-only", action="store_true", help="Skip geospatial and ML dependencies")
    parser.add_argument("--compact", action="store_true", help="Use smaller pixel-identical PNG encodings")
    args = parser.parse_args()

    sites = json.loads(SITES.read_text(encoding="utf-8"))
    chosen = args.site or list(sites)
    unknown = set(chosen) - sites.keys()
    if unknown:
        parser.error(f"unknown site ID: {', '.join(sorted(unknown))}")
    candidates = {}
    for dirname, load in (("july_256", hotspot_previews), ("brazil_hackathon", hotspot_previews),
                          ("Sentinel-2", sentinel_previews)):
        if (args.datasets / dirname / ("manifest.csv" if dirname == "Sentinel-2" else "manifest.json")).is_file():
            candidates.update(load(args.datasets / dirname))
    fire_csv = args.datasets / "brazil_hackathon/gfw_alerts/para_viirs_fire_alerts_2026q4.csv"
    before = after = 0
    for site_id in chosen:
        totals = stage_site(site_id, sites[site_id], candidates, OUTPUT, overlays=not args.rgb_only,
                            fire_csv=fire_csv, compact=args.compact)
        if totals:
            before += totals[0]
            after += totals[1]
        print(f"Staged A/B/C RGB previews for {site_id}")
    if before:
        print(f"PNG bytes {before} -> {after} ({1 - after / before:.2%} saved)")


if __name__ == "__main__":
    main()
