"""Stage a clean full-stack Vercel deployment using only built, approved previews."""

import hashlib
import json
import shutil
import subprocess
import sys

from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage(target: Path) -> None:
    if target.exists() and any(p.name not in {".vercel", ".gitignore"} for p in target.iterdir()):
        raise ValueError("Use an empty staging directory")
    public = target / "public"
    dist = ROOT / "frontend/dist"
    public.mkdir(parents=True)
    shutil.copyfile(dist / "index.html", public / "index.html")
    for pattern in ("*.css", "*.js", "*.woff2"):
        for asset in (dist / "assets").glob(pattern):
            (public / "assets").mkdir(exist_ok=True)
            shutil.copy(asset, public / "assets")
    sites = json.loads((ROOT / "frontend/src/sites.json").read_text(encoding="utf-8"))
    additional = json.loads((ROOT / "frontend/src/additional.json").read_text(encoding="utf-8"))
    counts = json.loads((ROOT / "backend/rgb_counts.json").read_text(encoding="utf-8"))
    sites.update(additional)
    if len(sites) != 102 or additional.keys() != counts.keys():
        raise ValueError("Incomplete site catalogue")
    for site, meta in sites.items():
        source = dist / "evidence" / site
        dest = public / "evidence" / site
        dest.mkdir(parents=True)
        manifest = json.loads((source / "previews.json").read_text(encoding="utf-8"))
        if manifest["case_id"] != site or len(manifest["frames"]) != 3:
            raise ValueError(f"Invalid preview for {site}")
        for frame, expected in zip(manifest["frames"], meta["frames"], strict=True):
            if any(frame[key] != expected[key] for key in ("role", "acquired", "stac_id")):
                raise ValueError(f"Unexpected imagery for {site}")
            if not {"cloud", "image"} <= frame["layers"].keys():
                raise ValueError(f"Missing image or cloud mask for {site}")
            if frame.get("pixel_area_m2") != 100:
                raise ValueError(f"Unverified pixel area for {site}")
            if frame["role"] != "A":
                with Image.open(source / frame["layers"]["image"]) as image:
                    total = image.width * image.height
                pair = frame.get("comparison", {})
                usable, flagged = pair.get("usable"), pair.get("flagged")
                overlays = {"outline", "heatmap"}.intersection(frame["layers"])
                if (pair.get("total") != total or type(usable) is not int
                        or not 0 <= usable <= total * min(frame["usable_fraction"], manifest["frames"][0]["usable_fraction"])
                        or (usable and (len(overlays) != 2 or frame.get("threshold") != 0.5
                                        or type(flagged) is not int or not 0 <= flagged <= usable))
                        or (not usable and (overlays or flagged is not None))):
                    raise ValueError(f"Incomplete RGB measurement for {site}/{frame['role']}")
            if site in additional:
                valid = f"{frame['role']}-{frame['acquired']}-valid.png"
                shutil.copy(source / valid, dest)
                expected_valid = manifest.get("sha256", {}).get(valid)
                if expected_valid is not None and hashlib.sha256((dest / valid).read_bytes()).hexdigest() != expected_valid:
                    raise ValueError(f"Stale validity mask for {site}/{valid}")
                if frame["role"] == "C":
                    measured = {k: v for k, v in counts[site].items() if k not in ("epsg", "left", "top")}
                    if frame.get("followup") != measured:
                        raise ValueError(f"Restage the measured evidence for {site}")
            # The hosted demo publishes only Sentinel-2 derivatives.
            fire = frame["layers"].pop("fire", None)
            if fire:
                manifest.get("sha256", {}).pop(fire, None)
            frame.pop("fire_count", None)
            for layer, filename in frame["layers"].items():
                if layer not in {"image", "cloud", "heatmap", "outline", "persistent", "below", "obscured"}:
                    raise ValueError(f"Review publication rights for {layer} before deploying")
                suffix = "" if layer == "image" else f"-{layer}"
                if filename != f"{frame['role']}-{frame['acquired']}{suffix}.png":
                    raise ValueError(f"Unexpected preview filename for {site}")
                shutil.copy(source / filename, dest)
                if "sha256" not in manifest:
                    raise ValueError(f"Missing preview checksums for {site}")
                actual = hashlib.sha256((dest / filename).read_bytes()).hexdigest()
                if manifest["sha256"].get(filename) != actual:
                    raise ValueError(f"Stale preview for {site}/{filename}")
        (dest / "previews.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Predictions are a separate, optional artifact. Reject incomplete or stale runs.
    if (dist / "evidence/model-results.json").exists():
        from scripts.model_masks import INDEX, check_run, verify_site

        index = json.loads((dist / "evidence" / INDEX).read_text(encoding="utf8"))
        check_run(index, sites)
        for site, meta in sites.items():
            dest = public / "evidence" / site
            for role in "BC":
                for name in (f"model-{role}.png", f"model-heat-{role}.png"):
                    shutil.copyfile(dist / "evidence" / site / name, dest / name)
            verify_site(dest, meta, index["sites"][site])
        shutil.copyfile(dist / "evidence" / INDEX, public / "evidence" / INDEX)
    for pattern in (
        "backend/*.py", "backend/schema.sql", "backend/forest_change_benchmark.json", "backend/rgb_counts.json",
        "ml/*.py", "ml/default_config.json", "imagery/__init__.py", "imagery/demo.py",
        "imagery/evidence.py", "frontend/src/sites.json", "frontend/src/additional.json", "api/index.py",
    ):
        for src in ROOT.glob(pattern):
            dst = target / src.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy(src, dst)
    shutil.copy(ROOT / "backend/requirements.txt", target / "requirements.txt")
    # The Vercel CLI uploads a staged directory without .git. Pass only the revision.
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()[:12]
    shutil.copy(ROOT / "scripts/stamp_deployment.mjs", target)
    config = {
        "framework": None, "buildCommand": f"node stamp_deployment.mjs {revision}", "outputDirectory": "public",
        "functions": {"api/index.py": {"includeFiles": "{backend/**,ml/**,imagery/**,frontend/src/*.json}"}},
        "headers": [{"source": "/evidence/(.*)", "headers": [
            {"key": "Cache-Control", "value": "no-cache, must-revalidate"}
        ]}],
        "rewrites": [{"source": "/api/(.*)", "destination": "/api/index"}],
    }
    (target / "vercel.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
