"""Run the locally trained multiscale model once per aligned Sentinel-2 pair."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from PIL import Image
from scipy.ndimage import minimum_filter
from threadpoolctl import threadpool_limits

from ml.cpu_multiscale import FEATURES, PARAMS, WINDOWS, predict
from scripts.frontend_layers import read_frame, usable_hectares
from scripts.model_masks import INDEX, NAME, check_run, classify, digest, overlay, recount, verify_site
from scripts.stage_frontend_previews import OUTPUT, SITES, hotspot_previews, sentinel_previews


def inputs_for(site, meta, sources):
    folder = OUTPUT / site
    manifest = json.loads((folder / "previews.json").read_text(encoding="utf8"))
    if manifest["case_id"] != site:
        raise ValueError("Incorrect preview ID")
    images, usable, hashes = [], [], []
    grid = None
    for frame, info in zip(meta["frames"], manifest["frames"], strict=True):
        path = folder / f"{frame['role']}-{frame['acquired']}.png"
        if info["layers"]["image"] != path.name or any(info[k] != v for k, v in frame.items()):
            raise ValueError(f"Different input for {path}")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        if site in sources:
            date, source, _ = sources[site][frame["stac_id"]]
            original, valid, cloud, current = read_frame(source)
            if (date != frame["acquired"] or not np.array_equal(original, rgb)
                    or (grid is not None and grid != current)
                    or info["cloud_fraction"] != float(cloud.mean())):
                raise ValueError(f"Source RGB or classification mismatch for {path}")
            grid = current
            info["usable_hectares"] = usable_hectares(grid, valid)
        else:
            # stage_brazil checks the raster grid and exports SCL validity, not just cloud.
            with Image.open(path.with_stem(path.stem + "-valid")) as mask:
                if mask.mode != "1":
                    raise ValueError(f"Expected binary validity for {path}")
                valid = np.asarray(mask)
        if valid.shape != rgb.shape[:2] or float(valid.mean()) != info["usable_fraction"]:
            raise ValueError(f"Incorrect validity for {path}")
        images.append(rgb)
        usable.append(valid)
        hashes.append(digest(path))
    return manifest, images, usable, hashes


def run_site(site, meta, sources, model, threshold):
    folder = OUTPUT / site
    manifest, images, valid, hashes = inputs_for(site, meta, sources)
    masks, checksums = [], []
    for i, role in enumerate("BC", 1):
        # A cloud anywhere in the largest feature window invalidates its centre.
        support = minimum_filter(valid[0] & valid[i], size=max(WINDOWS), mode="reflect")
        changed = np.zeros_like(support)
        if support.any():
            changed = classify(predict(model, images[0], images[i]), support, threshold)
        mask = overlay(support, changed)
        output = folder / f"model-{role}.png"
        mask.save(output)
        masks.append(mask)
        checksums.append(digest(output))
    entry = dict(version=meta["version"], frames=meta["frames"], images=hashes,
                 width=masks[0].width, height=masks[0].height, counts=recount(masks), masks=checksums)
    verify_site(folder, meta, entry)
    # Use the existing optional preview digest map for browser-side alignment checks.
    manifest["sha256"] = {name: digest(folder / name) for frame in manifest["frames"]
                          for name in frame["layers"].values()}
    (folder / "previews.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return entry


def generate(directory, datasets):
    report = json.loads((directory / "report.json").read_text(encoding="utf8"))
    checkpoint = directory / "model.joblib"
    if (report["features"] != FEATURES or report["parameters"] != PARAMS
            or report["sklearn"] != sklearn.__version__ or digest(checkpoint) != report["model_sha256"]
            or report["confidence_available"] is not False):
        raise ValueError("Incompatible trained model")
    sites = json.loads(SITES.read_text(encoding="utf8"))
    paths = sentinel_previews(datasets / "Sentinel-2") | hotspot_previews(datasets / "brazil_hackathon")
    sources = {site: {f["stac_id"]: paths[site, f["stac_id"]] for f in meta["frames"]}
               for site, meta in sites.items()}
    sites.update(json.loads(SITES.with_name("additional.json").read_text(encoding="utf8")))
    index = {key: report[key] for key in ("model_sha256", "archive_sha256", "dataset_revision",
                                         "confidence_available")}
    threshold = report["validation"]["multiscale"]["threshold"]
    index.update(model=NAME, threshold=threshold, threshold_source="validation_only",
                 sites=dict.fromkeys(sites))
    check_run(index, sites)
    # Only load this project's trusted local training output.
    model = joblib.load(checkpoint)
    with threadpool_limits(limits=1):
        for site, meta in sites.items():
            entry = run_site(site, meta, sources, model, threshold)
            index["sites"][site] = entry
            print(site, entry["counts"], flush=True)
    pending = OUTPUT / (INDEX + ".tmp")
    pending.write_text(json.dumps(index, separators=(",", ":"), allow_nan=False), encoding="utf8")
    pending.replace(OUTPUT / INDEX)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("build/cpu118"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    generate(args.model, args.datasets)
