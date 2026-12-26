"""Measure binary masks on a shared, already aligned raster grid."""

from datetime import date

from PIL import ImageChops


def validate_sequence(frames):
    """Each frame supplies its acquisition date and actual source grid metadata."""
    if [f["role"] for f in frames] != ["A", "B", "C"]:
        raise ValueError("Expected baseline A, change B and follow-up C")
    a, b, c = (date.fromisoformat(f["acquired"]) for f in frames)
    if not a < b < c:
        raise ValueError("Acquisitions must satisfy A < B < C")
    grid = frames[0]["grid"]
    if not grid["crs"] or len(grid["transform"]) != 6 or min(grid["size"]) <= 0:
        raise ValueError("Incomplete grid metadata")
    if any(f["grid"] != grid for f in frames):
        raise ValueError("Align CRS, affine transform and dimensions first")


def measure(valid_a, valid_b, valid_c, changed_ab, changed_ac):
    """Accept mode-1 masks. None means missing evidence, never a clear pixel."""
    masks = [m for m in (valid_a, valid_b, valid_c, changed_ab, changed_ac)
             if m is not None]
    if any(m.mode != "1" or m.size != masks[0].size for m in masks):
        raise ValueError("Use binary masks of the same dimensions")

    out = dict(coverage_ab=None, coverage_followup=None, persistence=None,
               flagged=None, visible=None, persistent=None, state="needs_clearer_imagery")
    if valid_a is None or valid_b is None:
        return out
    intersect = ImageChops.logical_and
    usable = intersect(valid_a, valid_b)
    total = usable.width * usable.height
    if not total:
        raise ValueError("Empty raster")
    out["coverage_ab"] = usable.histogram()[255] / total
    if changed_ab is None:
        return out
    initial = intersect(usable, changed_ab)
    out["flagged"] = initial.histogram()[255]
    if valid_c is None:
        return out
    if not out["flagged"]:
        if out["coverage_ab"] >= 0.70:
            out["state"] = "open_review"
        return out
    visible = intersect(initial, valid_c)
    out["visible"] = visible.histogram()[255]
    out["coverage_followup"] = out["visible"] / out["flagged"]
    if changed_ac is None or not out["visible"]:
        return out
    out["persistent"] = intersect(visible, changed_ac).histogram()[255]
    out["persistence"] = out["persistent"] / out["visible"]
    if min(out["coverage_ab"], out["coverage_followup"]) >= 0.70:
        out["state"] = "eligible"
    return out
