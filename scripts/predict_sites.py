"""Run the original Forest-Change v1 Siamese U-Net once per aligned Sentinel-2 pair."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.model_masks import INDEX, RUN, check_run, classify, digest, overlay, recount, verify_site
from scripts.stage_frontend_previews import OUTPUT, SITES, hotspot_previews, sentinel_previews


def inputs_for(site, meta, sources):
    from scripts.frontend_layers import read_frame, usable_hectares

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


def load_original(checkpoint):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Original P3-T4 Siamese U-Net checkpoint required at {checkpoint}")
    if digest(checkpoint) != RUN["model_sha256"]:
        raise ValueError("Checkpoint differs from the original Forest-Change v1 weights")
    from ml.compare_change_maps import load_siamese_checkpoint

    return load_siamese_checkpoint(checkpoint, device="cpu")


def predict(model, before, after):
    import torch
    from ml.calibration import PlattParameters
    from ml.evaluation import apply_platt_array

    # Match ml.cpu_benchmark's batch size, RGB scaling, layout and score precision.
    if before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3:
        raise ValueError("Expected aligned RGB inputs")
    with torch.inference_mode():
        inputs = [torch.from_numpy(image.transpose(2, 0, 1) / 255.0)
                  .to(dtype=torch.float32).unsqueeze(0).contiguous() for image in (before, after)]
        scores = model.predict_raw_score_map(*inputs)
        if tuple(scores.shape) != (1, 1, *before.shape[:2]):
            raise ValueError("Misaligned Siamese U-Net output")
        raw = scores[0, 0].cpu().numpy().astype("float64")
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("Invalid Siamese U-Net scores")
    return apply_platt_array(raw, PlattParameters(**RUN["calibration"]))


def run_site(site, meta, sources, model):
    folder = OUTPUT / site
    manifest, images, valid, hashes = inputs_for(site, meta, sources)
    masks, checksums = [], []
    for i, role in enumerate("BC", 1):
        support = valid[0] & valid[i]
        changed = np.zeros_like(support)
        if support.any():
            changed = classify(predict(model, images[0], images[i]), support, RUN["threshold"])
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


def generate(checkpoint, datasets):
    model = load_original(checkpoint)
    sites = json.loads(SITES.read_text(encoding="utf8"))
    paths = sentinel_previews(datasets / "Sentinel-2") | hotspot_previews(datasets / "brazil_hackathon")
    sources = {site: {f["stac_id"]: paths[site, f["stac_id"]] for f in meta["frames"]}
               for site, meta in sites.items()}
    sites.update(json.loads(SITES.with_name("additional.json").read_text(encoding="utf8")))
    index = dict(RUN, sites={})
    for site, meta in sites.items():
        entry = run_site(site, meta, sources, model)
        index["sites"][site] = entry
        print(site, entry["counts"], flush=True)
    check_run(index, sites)
    pending = OUTPUT / (INDEX + ".tmp")
    pending.write_text(json.dumps(index, separators=(",", ":"), allow_nan=False), encoding="utf8")
    pending.replace(OUTPUT / INDEX)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("build/ml_benchmark/siamese_p3t4.pt"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    generate(args.checkpoint, args.datasets)
