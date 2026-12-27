"""Cross-check the Phase 2 candidate evidence against the aligned GFC 2024 chip."""

import hashlib
import json

import numpy as np
import rasterio

from backend.evidence import evaluate_raw_counts
from .align import grid_of


def check_masks(ab, ac, history=None):
    if ab.shape != ac.shape or ab.ndim != 2 or not ab.size:
        raise ValueError("Expected aligned nonempty candidate rasters")
    if not all(np.isin(a, [0, 1, 255]).all() for a in (ab, ac)):
        raise ValueError("Invalid candidate class")
    initial = ab == 1
    seen = initial & (ac != 255)
    counts = dict(total_pixels=ab.size, usable_ab_pixels=int((ab != 255).sum()),
                  flagged=int(initial.sum()), visible=int(seen.sum()),
                  persistent=int((seen & (ac == 1)).sum()))
    result = evaluate_raw_counts(**counts)
    overlap = None
    if history is not None:
        if history.shape != ab.shape or not np.isin(history, [*range(25), 255]).all():
            raise ValueError("Expected aligned Hansen loss years 0–24 or unknown")
        known = initial & (history != 255)
        overlap = dict(comparable_pixels=int(known.sum()),
                       prior_loss_pixels=int((known & (history > 0)).sum()) if known.any() else None)
    return dict(counts=counts, state=result.imagery_state, persistence=result.persistence,
                followup_coverage=result.coverage_followup, reasons=result.hold_reasons,
                historical_overlap=overlap, reference_cutoff=2024,
                interpretation="Historical association only. No recorded loss through 2024 cannot rule out later change.")


def audit(folder, reference_root):
    report = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    masks = []
    for pair in ("AB", "AC"):
        name = f"candidate_{pair}.tif"
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"][name]:
            raise ValueError("Candidate digest mismatch")
        with rasterio.open(path) as src:
            if (grid_of(src) != report["grid"] or src.tags().get("roles") != pair
                    or src.tags().get("case_id") != report["case_id"] or src.nodata != 255):
                raise ValueError("Candidate metadata mismatch")
            masks.append(src.read(1))
    site = report["case_id"]
    if not site or not site.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid site ID")
    path = reference_root / site / "lossyear.tif"
    history = digest = None
    if path.is_file():
        with rasterio.open(path) as src:
            if grid_of(src) != report["grid"] or src.dtypes != ("uint8",):
                raise ValueError("Hansen chip must already be on the evidence grid")
            history = src.read(1, masked=True).filled(255)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = check_masks(*masks, history)
    if result["counts"] != report["raw_counts"] or result["state"] != report["metrics"]["imagery_state"]:
        raise ValueError("Recomputed evidence differs from the packaged review")
    return dict(case_id=site, reference_sha256=digest, **result)
