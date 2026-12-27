"""Replay v1 in isolation and independently check masks and hectares for all sites."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.model_masks import EXCLUDED, FLAG, INDEX, RUN, check_run, verify_site
from scripts.predict_sites import (
    catalogue,
    inputs_for,
    load_original,
    run_site,
    source_paths,
    sources_for,
)
from scripts.stage_frontend_previews import OUTPUT


def measure(folder, images, valid, entry):
    pairs, masks = {}, []
    counts = entry["counts"]
    for i, role in enumerate("BC", 1):
        support = valid[0] & valid[i]
        with Image.open(folder / f"model-{role}.png") as mask:
            alpha = np.asarray(mask.getchannel("A"))
        if not np.array_equal(alpha != EXCLUDED, support):
            raise ValueError(f"Mask shifted outside joint coverage at {folder}/{role}")
        flags = alpha == FLAG
        masks.append(flags)
        usable, n = int(support.sum()), int(flags.sum())
        if (
            usable != counts["usable_a" + role.lower()]
            or n != counts["flagged" if i == 1 else "changed_ac"]
        ):
            raise ValueError(f"Inconsistent predicted area for {folder}/{role}")
        # Large colour differences are a review cue only, never a reference label.
        delta = images[0].astype(np.int32) - images[i]
        rgb = support & (4 * np.sum(delta**2, axis=2) >= 3 * 255**2)
        pairs["A" + role] = {
            "usable": usable,
            "predicted_pixels": n if usable else None,
            "predicted_ha": n / 100 if usable else None,
            "rgb_only_pixels": int((rgb & ~flags).sum()) if usable else None,
        }
    visible = masks[0] & valid[2]
    both = visible & masks[1]
    if (
        int(visible.sum()) != counts["visible"]
        or int(both.sum()) != counts["persistent"]
    ):
        raise ValueError(f"Incorrect follow-up counts for {folder}")
    return dict(
        **pairs,
        obscured_b=int((masks[0] & ~valid[2]).sum()),
        visible_b_only=int((visible & ~masks[1]).sum()) if visible.any() else None,
        persistent_ha=int(both.sum()) / 100 if visible.any() else None,
    )


def audit(checkpoint, datasets, root, *, built=False):
    sites, primary = catalogue()
    model = load_original(checkpoint)
    paths = source_paths(datasets)
    if built:
        index = json.loads((root / INDEX).read_text(encoding="utf8"))
        check_run(index, sites)
    report = {
        "checkpoint": RUN["model_sha256"],
        "confidence_available": False,
        "expected": len(sites),
        "verified": 0,
        "built": built,
        "sites": {},
    }
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for site, meta in sites.items():
            try:
                if not (root / site / "previews.json").is_file():
                    raise FileNotFoundError("Missing staged previews")
                sources = sources_for(site, meta, paths, primary)
                folder = work / site
                shutil.copytree(
                    root / site, folder, ignore=shutil.ignore_patterns("model-*.png")
                )
                replay = run_site(
                    site, meta, sources, model, work, archived=site not in primary
                )
                if built:
                    verify_site(root / site, meta, index["sites"][site])
                    if replay != index["sites"][site]:
                        raise ValueError("Published predictions differ from CPU replay")
                _, images, valid, _ = inputs_for(site, meta, sources, work)
                row = measure(folder, images, valid, replay)
                report["sites"][site] = dict(status="verified", **row)
                report["verified"] += 1
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                report["sites"][site] = {
                    "status": "missing"
                    if isinstance(exc, FileNotFoundError)
                    else "failed",
                    "reason": str(exc),
                }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("build/ml_benchmark/siamese_p3t4.pt")
    )
    parser.add_argument(
        "--built",
        action="store_true",
        help="Also require exact parity with frontend/dist",
    )
    parser.add_argument("--report", type=Path, default=Path("build/site-audit.json"))
    args = parser.parse_args()
    root = OUTPUT.parents[1] / "dist/evidence" if args.built else OUTPUT
    result = audit(args.checkpoint, args.datasets, root, built=args.built)
    args.report.parent.mkdir(exist_ok=True, parents=True)
    with args.report.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(
        f"Verified {result['verified']}/{result['expected']} sites. See {args.report}"
    )
    return int(result["verified"] != result["expected"])


if __name__ == "__main__":
    raise SystemExit(main())
