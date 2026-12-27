"""Build a self-contained Phase 2 review bundle after all four imagery PRs land."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import rasterio
from PIL import Image

from backend.models import FrameRecord, ImageryMetrics
from .align import grid_of
from .cells import summarize, write_cells
from .area import verified_pixel_area
from .review_page import page


def write_api_case(output, report):
    """Expose the same measurements to the packaged imagery importer."""
    metrics = report["metrics"]
    api_metrics = ImageryMetrics(
        state=metrics["imagery_state"],
        **{key: metrics[key] for key in ("coverage_ab", "coverage_followup", "persistence",
                                         "flagged", "visible", "persistent")})
    frames = []
    valid = {}
    for role in "ABC":
        frame = report["frames"][role]
        with rasterio.open(output / f"ndvi_{role}.tif") as src:
            if grid_of(src) != report["grid"] or src.nodata != report["method"]["float_nodata"]:
                raise ValueError(f"NDVI header mismatch at {role}")
            valid[role] = src.read_masks(1) != 0
        path = f"{role}/valid.png"
        Image.fromarray(valid[role].astype("uint8") * 255).save(output / path)
        frames.append(FrameRecord(
            role=role, acquired=frame["acquired"], stac_id=frame["stac_id"],
            grid=report["grid"], image=frame["assets"]["image"], valid=path
        ).model_dump(mode="json"))

    for role in "BC":
        with rasterio.open(output / f"candidate_A{role}.tif") as src:
            if not np.array_equal(src.read_masks(1) != 0, valid["A"] & valid[role]):
                raise ValueError(f"Candidate and spectral validity disagree at A/{role}")

    manifest = {key: report[key] for key in ("case_id", "version", "source", "alert_date",
                                             "source_manifest_sha256", "attribution", "raw_counts")}
    manifest.update(frames=frames, metrics=api_metrics.model_dump(mode="json"),
                    hectares=report["flagged_hectares"], overlays={"outline": "B/outline.png"})
    (output / "case.json").write_text(json.dumps(manifest, indent=2, allow_nan=False),
                                      encoding="utf-8")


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
    cells = write_cells(output, ab, ac, result)
    write_api_case(output, result)
    shutil.copyfile(Path(__file__).with_name("inspector.js"), output / "inspector.js")
    (output / "index.html").write_text(page(result, cells), encoding="utf-8")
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
