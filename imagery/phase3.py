"""Build all five API bundles from verified Phase 2 review directories."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .contract import asset_path

SITES = ("BR051", "BR012", "para_hotspot_xingu", "BR021", "tumucumaque_pa")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def verified_copy(folder, dest, site, entry):
    review = load(folder / "review.json")
    if review["case_id"] != site or review["version"] != 2:
        raise ValueError("Unexpected Phase 2 review identity")
    dates = [review["frames"][r]["acquired"] for r in "ABC"]
    if dates != [f["acquired"] for f in entry["frames"]]:
        raise ValueError("Review dates differ from the shared site index")
    west, south, east, north = review["bbox_wgs84"]
    if not (west <= entry["longitude"] <= east and south <= entry["latitude"] <= north):
        raise ValueError("Site outside review footprint")
    if "case.json" not in review["sha256"]:
        raise ValueError("Regenerate the Phase 2 API case before packaging")
    for name, expected in review["sha256"].items():
        asset_path(name)
        src = (folder / name).resolve()
        if not src.is_relative_to(folder.resolve()) or digest(src) != expected:
            raise ValueError(f"Asset integrity failure for {name}")
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / name)
    case = load(dest / "case.json")
    if case["case_id"] != site or case["source_manifest_sha256"] != review["source_manifest_sha256"]:
        raise ValueError("Mismatched API case")
    return review, case


def package_site(folder, dest, site, entry, root):
    from .context import context
    from .heatmap import layers
    from .reference import audit

    report, case = verified_copy(folder, dest, site, entry)
    checks = audit(folder, root / "hansen_gfc")
    if checks["counts"] != case["raw_counts"] or checks["state"] != case["metrics"]["state"]:
        raise ValueError("API evidence does not match the candidate masks")
    render = layers(folder, dest, report)
    save(dest / "context.geojson", context(report, root))
    save(dest / "reference.json", checks)
    case.update(latitude=entry["latitude"], longitude=entry["longitude"],
                layer_index=render, context_path="context.geojson", reference_path="reference.json")
    case["overlays"]["heatmap"] = render["frames"]["B"]["heatmap"]
    save(dest / "case.json", case)
    report.update(layer_index=render, parent_review_sha256=digest(folder / "review.json"))
    report["sha256"] = {p.relative_to(dest).as_posix(): digest(p)
                        for p in sorted(dest.rglob("*")) if p.is_file()}
    save(dest / "review.json", report)
    archive = dest.with_suffix(".zip")
    with ZipFile(archive, "w") as z:
        for name in ["review.json", *report["sha256"]]:
            info = ZipInfo(name)
            info.create_system = 3
            z.writestr(info, (dest / name).read_bytes(), compress_type=ZIP_DEFLATED)
    return dict(archive=archive.name, sha256=digest(archive), state=checks["state"],
                manifest=f"{site}/case.json", dates=[f["acquired"] for f in case["frames"]])


def build(source, output, root, index):
    if output.exists() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a fresh output outside the input tree")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        result = {}
        for site in SITES:
            variant = "cloudy" if site == "para_hotspot_xingu" else "clear"
            result[site] = package_site(source / site / variant, stage / site, site, index[site], root)
        save(stage / "inventory.json", result)
        stage.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("datasets/brazil_hackathon"))
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.root, load(Path("frontend/src/sites.json"))), indent=2))
