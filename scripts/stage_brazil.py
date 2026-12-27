"""Build the additional Brazil site index and measured RGB counts from the full archive."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scripts.stage_frontend_previews import OUTPUT, SITES, sentinel_previews, stage_site


def catalogue(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["site_id"]].append(row)
    if set(groups) != {f"BR{i:03}" for i in range(1, 101)}:
        raise ValueError("Expected the complete BR001 through BR100 collection")
    for site_id, entries in sorted(groups.items()):
        entries.sort(key=lambda row: row["date"])
        if [row["date"][:7] for row in entries] != ["2023-07", "2024-07", "2025-07"]:
            raise ValueError(f"Missing or duplicate July acquisition for {site_id}")
        first = entries[0]
        if any(row[k] != first[k] for row in entries for k in (
            "latitude", "longitude", "epsg", "left_m", "top_m", "width_m", "height_m"
        )):
            raise ValueError(f"Grid mismatch for {site_id}")
        frames = [
            dict(role=role, acquired=row["date"], stac_id=row["scene_id"])
            for role, row in zip("ABC", entries, strict=True)
        ]
        yield site_id, dict(latitude=float(first["latitude"]), longitude=float(first["longitude"]),
                            frames=frames, case_id=site_id, source="Sentinel-2 L2A", version=1), first


def validity_masks(site_id, meta, inputs, row):
    from PIL import Image
    from scripts.frontend_layers import read_frame

    expected = (int(row["epsg"]), int(row["left_m"]), int(row["top_m"]))
    for frame in meta["frames"]:
        path = inputs[site_id, frame["stac_id"]][1]
        _, valid, _, (crs, affine, shape) = read_frame(path)
        if ((crs.to_epsg(), affine.c, affine.f) != expected or shape != (256, 256)
                or (affine.a, affine.e) != (10, -10)):
            raise ValueError(f"Raster disagrees with manifest for {site_id}")
        name = f"{frame['role']}-{frame['acquired']}-valid.png"
        Image.fromarray(valid).save(OUTPUT / site_id / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Full Sentinel-2 directory containing manifest.csv")
    args = parser.parse_args()
    primary = json.loads(SITES.read_text(encoding="utf-8"))
    inputs = sentinel_previews(args.archive)
    with (args.archive / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        entries = list(catalogue(csv.DictReader(handle)))
    additional, evidence = {}, {}
    for site_id, meta, row in entries:
        if site_id in primary:
            if meta != primary[site_id]:
                raise ValueError(f"Primary site metadata differs for {site_id}")
            continue
        stage_site(site_id, meta, inputs, OUTPUT, overlays=True)
        validity_masks(site_id, meta, inputs, row)
        manifest = json.loads((OUTPUT / site_id / "previews.json").read_text(encoding="utf-8"))
        for frame in manifest["frames"]:
            name = f"{frame['role']}-{frame['acquired']}-valid.png"
            manifest["sha256"][name] = hashlib.sha256((OUTPUT / site_id / name).read_bytes()).hexdigest()
        (OUTPUT / site_id / "previews.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        summary = manifest["frames"][2]["followup"]
        if summary["total"] != 256 * 256 or (row["width_m"], row["height_m"]) != ("2560", "2560"):
            raise ValueError(f"Unexpected tile dimensions for {site_id}")
        additional[site_id] = meta
        evidence[site_id] = dict(epsg=int(row["epsg"]), left=int(row["left_m"]), top=int(row["top_m"]),
                                 **summary)
        print(site_id, summary["state"], flush=True)
    if len(additional) != 97:
        raise ValueError("Expected 97 additional sites")
    for file, data in [(SITES.with_name("additional.json"), additional),
                       (SITES.parents[2] / "backend" / "rgb_counts.json", evidence)]:
        lines = [f'  "{key}": {json.dumps(value)}' for key, value in data.items()]
        file.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
