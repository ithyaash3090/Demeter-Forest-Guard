"""Stage a clean full-stack Vercel deployment using only built, approved previews."""

import json
import shutil
import sys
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
            # The hosted demo publishes only Sentinel-2 derivatives.
            frame["layers"].pop("fire", None)
            frame.pop("fire_count", None)
            for layer, filename in frame["layers"].items():
                if layer not in {"image", "cloud", "heatmap", "outline", "persistent", "below", "obscured"}:
                    raise ValueError(f"Review publication rights for {layer} before deploying")
                suffix = "" if layer == "image" else f"-{layer}"
                if filename != f"{frame['role']}-{frame['acquired']}{suffix}.png":
                    raise ValueError(f"Unexpected preview filename for {site}")
                shutil.copy(source / filename, dest)
        (dest / "previews.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for pattern in (
        "backend/*.py", "backend/schema.sql", "backend/forest_change_benchmark.json",
        "ml/*.py", "ml/default_config.json", "imagery/__init__.py", "imagery/demo.py",
        "imagery/evidence.py", "frontend/src/sites.json", "api/index.py",
    ):
        for src in ROOT.glob(pattern):
            dst = target / src.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy(src, dst)
    shutil.copy(ROOT / "backend/requirements.txt", target / "requirements.txt")
    config = {
        "framework": None, "buildCommand": "", "outputDirectory": "public",
        "functions": {"api/index.py": {"includeFiles": "{backend/**,ml/**,imagery/**,frontend/src/sites.json}"}},
        "rewrites": [{"source": "/api/(.*)", "destination": "/api/index"}],
    }
    (target / "vercel.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
