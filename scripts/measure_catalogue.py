"""Recompute display layers from the staged catalogue without inventing missing pixels."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from ml.rgb_diff import compute_rgb_diff
from scripts.frontend_layers import followup_layers, pair_counts, render_difference
from scripts.model_masks import digest
from scripts.predict_sites import inputs_for
from scripts.preview_release import publish
from scripts.stage_frontend_previews import OUTPUT, SITES, hotspot_previews, sentinel_previews


def measure(site, meta, paths, archive, output):
    sources = {} if site in archive else {site: {
        f["stac_id"]: paths[site, f["stac_id"]] for f in meta["frames"]
    }}
    manifest, images, valid, _ = inputs_for(site, meta, sources, output)
    folder = output / site
    if site in archive:
        # stage_brazil checked these archived grids against all three geotransforms.
        row = archive[site]
        grid = (row["epsg"], row["left"], row["top"], 2560, 2560)
        for frame, mask in zip(meta["frames"], valid, strict=True):
            date, _, footprint = paths[site, frame["stac_id"]]
            if (date != frame["acquired"] or tuple(map(float, footprint)) != grid
                    or mask.shape != (256, 256) or row["epsg"] // 100 not in (326, 327)
                    or not 1 <= row["epsg"] % 100 <= 60):
                raise ValueError(f"Unverified archive footprint for {site}")
    changes = []
    with TemporaryDirectory(dir=folder) as tmp:
        pending = Path(tmp)
        for i, frame in enumerate(manifest["frames"]):
            if frame.get("usable_hectares") is None or frame["usable_hectares"] != int(valid[i].sum()) / 100:
                raise ValueError(f"Unverified pixel area for {site}")
            frame["pixel_area_m2"] = 100
            layers = {k: v for k, v in frame["layers"].items() if k in ("image", "cloud", "fire")}
            for name in layers.values():
                if Path(name).name != name or digest(folder / name) != manifest["sha256"][name]:
                    raise ValueError(f"Invalid reference layer for {site}")
                copyfile(folder / name, pending / name)
            frame["layers"] = layers
            if not i:
                continue
            usable = valid[0] & valid[i]
            overlays = {}
            changed = np.zeros_like(usable)
            frame.pop("threshold", None)
            if usable.any():
                result = compute_rgb_diff(images[0].tolist(), images[i].tolist(), valid_mask=usable.tolist())
                changed = np.asarray(result.binary_mask)
                outline, heat, frame["threshold"] = render_difference(result, usable)
                overlays.update(heatmap=heat, outline=outline)
            changes.append(changed)
            frame["comparison"] = pair_counts(usable, changed)
            if i == 2:
                summary, extra = followup_layers(*valid, *changes)
                if site in archive and any(archive[site][key] != val for key, val in summary.items()):
                    raise ValueError(f"Archive counts differ for {site}")
                frame["followup"] = summary
                overlays.update(extra)
            for key, layer in overlays.items():
                name = f"{frame['role']}-{frame['acquired']}-{key}.png"
                layer.save(pending / name)
                layers[key] = name
        publish(pending, folder, manifest)
    return [f["comparison"] for f in manifest["frames"][1:]]


def refresh(datasets, output):
    paths = sentinel_previews(datasets / "Sentinel-2") | hotspot_previews(datasets / "brazil_hackathon")
    sites = json.loads(SITES.read_text(encoding="utf8"))
    sites.update(json.loads(SITES.with_name("additional.json").read_text(encoding="utf8")))
    archive = json.loads((SITES.parents[2] / "backend/rgb_counts.json").read_text(encoding="utf8"))
    for site, meta in sites.items():
        print(site, measure(site, meta, paths, archive, output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    refresh(args.datasets, args.output)
