"""Validation-only inference policy search and frozen per-image decisions."""

import numpy as np
import torch
from scipy import ndimage, optimize
from scipy.special import expit, logit

from ml.siamese_unet import metrics_from_counts
from ml.siamese_v2 import align_pair, transform
from ml.validation_grid import GRID, histogram, select

# Prefixes give identity, left/right, four flips, then all square symmetries.
VIEWS = (0, 4, 2, 6, 1, 3, 5, 7)
CONNECTIVITY = np.ones((3, 3), dtype=bool)


@torch.inference_mode()
def view_scores(model, a, b, views=(1, 2, 4, 8)):
    """Compute each orientation once even when comparing all four ensembles."""
    if not views or not set(views).issubset({1, 2, 4, 8}):
        raise ValueError("Expected 1, 2, 4 or 8 views")
    total = 0
    outputs = {}
    for count, index in enumerate(VIEWS[: max(views)], 1):
        scores = model.predict_raw_score_map(transform(a, index), transform(b, index))
        total = total + transform(scores, index, inverse=True)
        if count in views:
            outputs[count] = total / count
    return outputs


def aligned_rgb(a, b):
    """Opt-in baseline, signed 5x5 differences after symmetric moment matching."""
    a, b = align_pair(a, b)
    delta = torch.nn.functional.avg_pool2d(a - b, 5, 1, 2, count_include_pad=False)
    return delta.square().mean(dim=1, keepdim=True).sqrt().clamp(0, 1)


def smooth(scores, width):
    if width not in (1, 5) or scores.ndim not in (2, 3):
        raise ValueError("Expected a 2D map or stack and a supported window")
    if width == 1:
        return scores
    return ndimage.uniform_filter(
        scores, size=(1,) * (scores.ndim - 2) + (width, width), mode="reflect"
    )


def components(scores, threshold, low_ratio, min_area):
    """Retain 8-connected low-score regions containing a high-score seed."""
    if (
        scores.ndim != 2
        or not (0 < low_ratio <= 1 and 0 <= threshold <= 1)
        or min_area < 1
    ):
        raise ValueError("Invalid map or component settings")
    seeds = scores >= np.float32(threshold)
    if low_ratio == 1 and min_area == 1:
        return seeds
    labels, count = ndimage.label(
        scores >= np.float32(threshold * low_ratio), CONNECTIVITY
    )
    keep = np.bincount(labels.ravel(), minlength=count + 1) >= min_area
    keep &= np.bincount(labels[seeds], minlength=count + 1) > 0
    keep[0] = False
    return keep[labels]


def decide(scores, policy):
    return components(
        smooth(scores, policy["width"]),
        policy["threshold"],
        policy["low_ratio"],
        policy["min_area"],
    )


def _fit_curve(hist, method):
    """Fit to all pixels via weighted bin sufficient statistics."""
    total = hist.sum(axis=0)
    used = total > 0
    if min(hist.sum(axis=1)) == 0 or used.sum() < 2:
        raise ValueError("Need two classes and distinct scores")
    x = GRID.astype(float)
    if method == "isotonic":
        fit = optimize.isotonic_regression(
            hist[1, used] / total[used], weights=total[used].astype(float)
        )
        return np.interp(x, x[used], fit.x)
    z = logit(np.clip(x, 1e-6, 1 - 1e-6))

    def nll(params):
        logits = params[0] * z + params[1]
        return float((total @ np.logaddexp(0, logits) - hist[1] @ logits) / total.sum())

    bounds = [(0.01, 100), (-30, 30) if method == "platt" else (0, 0)]
    result = optimize.minimize(nll, [1.0, 0.0], method="L-BFGS-B", bounds=bounds)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Calibration did not converge")
    return expit(result.x[0] * z + result.x[1])


def _brier(hist, curve):
    return float((hist[0] @ curve**2 + hist[1] @ (1 - curve) ** 2) / hist.sum())


def compare_calibration(groups, *, split):
    """Select by equal-group held-out Brier loss. A failed method cannot win."""
    if split != "val" or not groups or any(h.sum() <= 0 for h in groups.values()):
        raise ValueError("Calibration requires nonempty validation groups")
    pooled = sum(groups.values())
    raw = GRID.astype(float)
    losses = {"raw": float(np.mean([_brier(h, raw) for h in groups.values()]))}
    curves = {}
    for method in ("temperature", "platt", "isotonic"):
        try:
            folds = [_brier(h, _fit_curve(pooled - h, method)) for h in groups.values()]
            curve = _fit_curve(pooled, method)
            if not np.isfinite(folds).all() or not np.isfinite(curve).all():
                continue
        except (ValueError, FloatingPointError):
            continue
        losses[method] = float(np.mean(folds))
        curves[method] = curve.tolist()
    winner = min(losses, key=losses.get)
    return {"method": winner, "group_oof_brier": losses, "curve": curves.get(winner)}


def bin_scores(scores):
    """Same inclusive bins as validation, including score 1."""
    scores = np.asarray(scores, dtype=np.float32)
    if not (scores.min() >= 0 and scores.max() <= 1):
        raise ValueError("Expected finite scores in [0, 1]")
    return np.searchsorted(GRID, scores, side="right") - 1


def calibrated_scores(scores, calibration):
    """Diagnostic only. A raw fallback never produces confidence percentages."""
    if calibration["method"] == "raw":
        return None
    return np.asarray(calibration["curve"])[bin_scores(scores)]


def grouped_histograms(maps, truth, ids):
    groups = {}
    for score, label, group in zip(maps, truth, ids, strict=True):
        groups[group] = groups.get(group, 0) + histogram(score, label)
    return groups


def confusion(pred, truth):
    tn, fn, fp, tp = np.bincount(
        (2 * pred.astype(np.uint8) + truth.astype(np.uint8)).ravel(), minlength=4
    )
    return np.array([tp, fp, tn, fn], dtype=np.int64)


def _record(policy, pooled, groups):
    mean = float(np.mean([m["f1"] for m in groups.values()]))
    return {"policy": policy, "pooled": pooled, "groups": groups, "mean_group_f1": mean}


def _rank(row):
    # Equal influence for pooled pixels and the average linked group.
    return (
        row["pooled"]["f1"] + row["mean_group_f1"],
        -row["pooled"]["false_positive_rate"],
    )


def select_policy(maps, truth, ids, *, split):
    """Choose ensemble and smoothing, then compare component rules on that map."""
    if split != "val" or not maps:
        raise ValueError("Policy selection requires validation maps")
    trials = []
    for views, stack in maps.items():
        for width in (1, 5):
            groups = grouped_histograms(smooth(stack, width), truth, ids)
            result = select(groups, split=split)
            policy = {
                "views": views,
                "width": width,
                "threshold": result["threshold"],
                "low_ratio": 1.0,
                "min_area": 1,
            }
            trials.append(_record(policy, result["pooled"], result["groups"]))

    first = max(trials, key=_rank)["policy"]
    scores = smooth(maps[first["views"]], first["width"])
    for low, area in ((1.0, 32), (1.0, 96), (0.8, 1), (0.8, 32), (0.8, 96)):
        policy = dict(first, low_ratio=low, min_area=area)
        totals = {}
        for score, label, group in zip(scores, truth, ids, strict=True):
            pred = components(score, first["threshold"], low, area)
            totals[group] = totals.get(group, 0) + confusion(pred, label)
        groups = {
            k: metrics_from_counts(*v.tolist()).model_dump() for k, v in totals.items()
        }
        pooled = metrics_from_counts(*sum(totals.values()).tolist()).model_dump()
        trials.append(_record(policy, pooled, groups))
    winner = max(trials, key=_rank)
    calibration = compare_calibration(
        grouped_histograms(scores, truth, ids), split=split
    )
    return winner, trials, calibration
