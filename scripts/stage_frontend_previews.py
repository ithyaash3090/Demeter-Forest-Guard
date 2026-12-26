"""Copy documented, dated RGB previews into the ignored frontend evidence folder."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
from shutil import copyfile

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
        grid = (site["crs"], tuple(site["bbox_wgs84"]), tuple(site["shape"]))
        for role, obs in site["observations"].items():
            path = root / "sentinel2" / site_id / role / "visual_preview.png"
            inputs[site_id, obs["stac_id"]] = (obs["datetime"][:10], path, grid)
    return inputs


def stage_site(site_id, site, candidates, output):
    """Require a matching date, scene ID and footprint across all three frames."""
    frames = site["frames"]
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
    for frame, (_, path, _) in zip(frames, matches):
        filename = f"{frame['role']}-{frame['acquired']}.png"
        copyfile(path, folder / filename)
        index["frames"].append({**frame, "layers": {"image": filename}})
    pending = folder / "previews.json.part"
    pending.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    pending.replace(folder / "previews.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=REPO / "datasets")
    parser.add_argument("--site", action="append", help="Stage a specific indexed site (repeatable)")
    args = parser.parse_args()

    sites = json.loads(SITES.read_text(encoding="utf-8"))
    chosen = args.site or list(sites)
    unknown = set(chosen) - sites.keys()
    if unknown:
        parser.error(f"unknown site ID: {', '.join(sorted(unknown))}")
    candidates = {}
    for dirname, load in (("Sentinel-2", sentinel_previews), ("brazil_hackathon", hotspot_previews)):
        if (args.datasets / dirname / ("manifest.csv" if dirname == "Sentinel-2" else "manifest.json")).is_file():
            candidates.update(load(args.datasets / dirname))
    for site_id in chosen:
        stage_site(site_id, sites[site_id], candidates, OUTPUT)
        print(f"Staged A/B/C RGB previews for {site_id}")


if __name__ == "__main__":
    main()
