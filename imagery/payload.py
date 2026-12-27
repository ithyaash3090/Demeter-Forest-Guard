"""Join Phase 3 payloads to original observation times without modifying a frozen bundle.

Run python -m imagery.payload build/phase3/BR051 build/phase1/BR051/clear
to emit a JSON payload on stdout. The caller supplies the independent alert report.
"""

import argparse
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

from .contract import asset_path, verify_files


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def observation(frame, source):
    for key in ("role", "stac_id", "acquired", "grid"):
        if frame[key] != source[key]:
            raise ValueError(f"Source differs on {key}")
    stamp = datetime.fromisoformat(source["acquired_utc"])
    if stamp.utcoffset() != timedelta(0) or stamp.date().isoformat() != frame["acquired"]:
        raise ValueError("Missing UTC offset or inconsistent source date")
    return source["acquired_utc"]


def payload(bundle, original):
    report = read(bundle / "review.json")
    source_file = original / "case.json"
    source = read(source_file)
    verify_files(source, original)
    source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
    if report["source_manifest_sha256"] != source_hash:
        raise ValueError("Unexpected Phase 1 manifest")

    def checked(name):
        asset_path(name)
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle.resolve()):
            raise ValueError("External layer")
        expected = report["sha256"][name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Layer digest mismatch for {name}")
        return dict(path=name, sha256=expected)

    checked("case.json")
    case = read(bundle / "case.json")
    if (case["source_manifest_sha256"] != source_hash or case["case_id"] != source["case_id"]
            or case["case_id"] != report["case_id"] or case["raw_counts"] != report["raw_counts"]):
        raise ValueError("Inconsistent evidence identity or raw counts")
    if case["hectares"] != report["flagged_hectares"]:
        raise ValueError("Inconsistent area")
    for frame, ref in zip(case["frames"], source["frames"], strict=True):
        role = frame["role"]
        frame["acquired_utc"] = observation(frame, ref)
        layers = case["layer_index"]["frames"][role]
        if layers["acquired"] != ref["acquired"]:
            raise ValueError("Overlay acquisition mismatch")
        assets = dict(report["frames"][role]["assets"], valid=frame["valid"],
                      image=frame["image"], outline=layers["outline"])
        if layers.get("heatmap"):
            assets["heatmap"] = layers["heatmap"]
        frame["provenance"] = dict(
            assets={key: checked(name) for key, name in assets.items()},
            coverage=report["frames"][role]["coverage"],
            source_scene=ref["stac_id"], source_band_digests={
                k: source["sha256"][ref[k]] for k in ("red", "nir", "scl", "rgb")})
    case["evidence"] = dict(
        grid=report["grid"], bounds=report["bbox_wgs84"], method=report["method"],
        mask_policy=report["mask_policy"], pixel_area_m2=report["pixel_area_m2"],
        observed_persistent_hectares=report["observed_persistent_hectares"],
        context=checked(case["context_path"]), reference=checked(case["reference_path"]),
        attribution=report["attribution"])
    return case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    print(json.dumps(payload(args.bundle, args.original), indent=2, allow_nan=False))
