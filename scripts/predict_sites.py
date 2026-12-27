"""Run the original Forest-Change v1 Siamese U-Net once per aligned Sentinel-2 pair."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.model_masks import (
    INDEX,
    RUN,
    check_run,
    classify,
    digest,
    model_heatmap,
    overlay,
    recount,
    verify_site,
)
from scripts.stage_frontend_previews import (
    OUTPUT,
    SITES,
    hotspot_previews,
    sentinel_previews,
)


def inputs_for(site, meta, sources, output=OUTPUT):
    from scripts.frontend_layers import read_frame, usable_hectares

    folder = output / site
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
        if manifest.get("sha256", {}).get(path.name) != digest(path):
            raise ValueError(f"Unverified RGB image for {path}")
        if site in sources:
            date, source, _ = sources[site][frame["stac_id"]]
            original, valid, cloud, current = read_frame(source)
            if (date != frame["acquired"] or not np.array_equal(original, rgb)
                    or (grid is not None and grid != current)
                    or info["cloud_fraction"] != float(cloud.mean())):
                raise ValueError(f"Source RGB or classification mismatch for {path}")
            grid = current
            measured = usable_hectares(grid, valid)
            if measured is None or info.get("usable_hectares", measured) != measured:
                raise ValueError(f"Incorrect source footprint for {path}")
            info["usable_hectares"] = measured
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


def verify_grid(folder, manifest, valid, *, archived, from_rasters):
    for frame, mask in zip(manifest["frames"], valid, strict=True):
        if (frame.get("pixel_area_m2") != 100 or frame.get("usable_hectares") != int(mask.sum()) / 100
                or mask.shape != valid[0].shape):
            raise ValueError(f"Unverified 10 m footprint in {folder}")
        if archived:
            path = folder / f"{frame['role']}-{frame['acquired']}-valid.png"
            with Image.open(path) as image:
                if (mask.shape != (256, 256) or image.mode != "1" or not np.array_equal(np.asarray(image), mask)
                        or (not from_rasters and manifest["sha256"].get(path.name) != digest(path))):
                    raise ValueError(f"Restage unverified validity mask {path}")
        if frame["role"] != "A":
            pair = frame.get("comparison", {})
            if pair.get("total") != mask.size or pair.get("usable") != int((valid[0] & mask).sum()):
                raise ValueError(f"Incorrect pair coverage in {folder}")


def run_site(site, meta, sources, model, output=OUTPUT, *, archived=None):
    folder = output / site
    manifest, images, valid, hashes = inputs_for(site, meta, sources, output)
    if archived is not None:
        verify_grid(folder, manifest, valid, archived=archived, from_rasters=site in sources)
    masks, checksums, heatmaps = [], [], []
    for i, role in enumerate("BC", 1):
        support = valid[0] & valid[i]
        scores = predict(model, images[0], images[i]) if support.any() else np.zeros(support.shape)
        changed = classify(scores, support, RUN["threshold"])
        heat = folder / f"model-heat-{role}.png"
        model_heatmap(scores, support, RUN["threshold"]).save(heat)
        heatmaps.append(digest(heat))
        mask = overlay(support, changed)
        path = folder / f"model-{role}.png"
        mask.save(path)
        masks.append(mask)
        checksums.append(digest(path))
    entry = dict(version=meta["version"], frames=meta["frames"], images=hashes,
                 width=masks[0].width, height=masks[0].height, counts=recount(masks), masks=checksums, heatmaps=heatmaps)
    verify_site(folder, meta, entry)
    return entry


def catalogue():
    primary = json.loads(SITES.read_text(encoding="utf8"))
    additional = json.loads(SITES.with_name("additional.json").read_text(encoding="utf8"))
    expected = {f"BR{i:03}" for i in range(1, 101)} | {"para_hotspot_xingu", "tumucumaque_pa"}
    sites = primary | additional
    if primary.keys() & additional.keys() or sites.keys() != expected:
        raise ValueError("Expected exactly 102 distinct catalogue sites")
    for site, meta in sites.items():
        frames = meta["frames"]
        if (meta["case_id"] != site or [f["role"] for f in frames] != list("ABC")
                or not frames[0]["acquired"] < frames[1]["acquired"] < frames[2]["acquired"]):
            raise ValueError(f"Invalid dated frames for {site}")
    return sites, primary


def source_paths(datasets):
    paths = {}
    if (datasets / "Sentinel-2/manifest.csv").is_file():
        paths.update(sentinel_previews(datasets / "Sentinel-2"))
    if (datasets / "brazil_hackathon/manifest.json").is_file():
        paths.update(hotspot_previews(datasets / "brazil_hackathon"))
    return paths


def sources_for(site, meta, paths, primary):
    if site not in primary:
        originals = [paths.get((site, frame["stac_id"])) for frame in meta["frames"]]
        if not all(item and item[1].is_file() for item in originals):
            return {}
    result = {}
    for frame in meta["frames"]:
        scene = frame["stac_id"]
        if (site, scene) not in paths:
            raise FileNotFoundError(f"Missing source manifest entry for {site}/{scene}")
        result[scene] = paths[site, scene]
    return {site: result}


def generate(checkpoint, datasets, output=OUTPUT):
    model = load_original(checkpoint)
    sites, primary = catalogue()
    paths = source_paths(datasets)
    missing = [site for site in sites if not (output / site / "previews.json").is_file()]
    if missing:
        raise FileNotFoundError(f"Stage all sites before inference. Missing {len(missing)} including {missing[:3]}")
    # Never expose a stale index alongside partially regenerated overlays.
    (output / INDEX).unlink(missing_ok=True)
    index = dict(RUN, sites={})
    for site, meta in sites.items():
        sources = sources_for(site, meta, paths, primary)
        entry = run_site(site, meta, sources, model, output, archived=site not in primary)
        index["sites"][site] = entry
        print(site, entry["counts"], flush=True)
    check_run(index, sites)
    pending = output / (INDEX + ".tmp")
    pending.write_text(json.dumps(index, separators=(",", ":"), allow_nan=False), encoding="utf8")
    pending.replace(output / INDEX)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("build/ml_benchmark/siamese_p3t4.pt"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    generate(args.checkpoint, args.datasets, args.output)


if __name__ == "__main__":
    main()
