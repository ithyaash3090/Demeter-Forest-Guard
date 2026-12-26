"""Build a self-contained Phase 2 review bundle after all four imagery PRs land."""

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from PIL import Image

from backend.evidence import evaluate_raw_counts
from .area import hectares, verified_pixel_area
from .review_page import page


def summarize(ab, ac, pixel_area_m2):
    """Compute evidence from tri-state rasters. Missing follow-up cannot clear a case."""
    if ab.ndim != 2 or not ab.size or (ac is not None and ac.shape != ab.shape):
        raise ValueError("Expected aligned nonempty masks")
    if any(not np.isin(mask, [0, 1, 255]).all() for mask in (ab, ac) if mask is not None):
        raise ValueError("Invalid candidate mask")
    initial = ab == 1
    visible = persistent = None
    if ac is not None:
        visible = int((initial & (ac != 255)).sum())
        persistent = int((initial & (ac == 1)).sum())
    counts = dict(total_pixels=ab.size, usable_ab_pixels=int((ab != 255).sum()),
                  flagged=int(initial.sum()), visible=visible, persistent=persistent)
    evidence = evaluate_raw_counts(**counts, has_followup=ac is not None)
    metrics = asdict(evidence)
    metrics.pop("queue_state")  # Only the backend can rank a case.
    return dict(raw_counts=counts, metrics=metrics, pixel_area_m2=pixel_area_m2,
                flagged_hectares=hectares(counts["flagged"], pixel_area_m2),
                observed_persistent_hectares=hectares(persistent, pixel_area_m2) if visible else None)


def assemble(folder, output):
    from .ndvi import build_ndvi, MIN_BASELINE, MIN_DROP
    from .visibility import build_visibility
    from .outlines import build_outlines, load_candidates

    manifest = folder / "case.json"
    case = json.loads(manifest.read_text(encoding="utf-8"))
    spectral = build_ndvi(folder, output)
    coverage = build_visibility(folder, output)
    layers = build_outlines(output)
    ab, ac, meta = load_candidates(output)
    result = summarize(ab, ac, verified_pixel_area(case, folder))
    result.update(version=2, case_id=case["case_id"], source=case["source"],
                  alert_date=case["alert_date"], attribution=case["attribution"],
                  grid=meta["grid"], bbox_wgs84=case["bbox_wgs84"],
                  mask_policy=case["mask_policy"], confidence_available=False,
                  method=dict(index="NDVI", min_baseline=MIN_BASELINE, min_drop=MIN_DROP,
                              mask_nodata=255, float_nodata=-9999),
                  source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  frames=coverage["frames"], outlines=layers, spectral=spectral["layers"])
    for frame in case["frames"]:
        role = frame["role"]
        source = folder / frame["image"]
        with Image.open(source) as image:
            if list(image.size) != meta["grid"]["size"]:
                raise ValueError("Preview dimensions differ from the candidate grid")
        shutil.copyfile(source, output / role / "image.png")
        result["frames"][role]["assets"]["image"] = f"{role}/image.png"
    (output / "index.html").write_text(page(result), encoding="utf-8")
    result["sha256"] = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(output.rglob("*")) if p.is_file()}
    (output / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                        encoding="utf-8")
    return result


def run(folder, output):
    """Publish only complete bundles to a fresh destination."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "review"
        result = assemble(folder, staging)
        with ZipFile(staging / "review.zip", "w", ZIP_DEFLATED) as archive:
            for name in [*result["sha256"], "review.json"]:
                data = (staging / name).read_bytes()
                if name != "review.json" and hashlib.sha256(data).hexdigest() != result["sha256"][name]:
                    raise ValueError(f"Asset changed during packaging: {name}")
                info = ZipInfo(name)
                info.create_system = 3
                archive.writestr(info, data, compress_type=ZIP_DEFLATED)
        staging.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.output)["metrics"], indent=2))
