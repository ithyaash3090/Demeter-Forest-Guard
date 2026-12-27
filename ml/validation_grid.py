"""Exact inclusive float32 threshold counts for Forest-Change validation."""

import numpy as np

from ml.siamese_unet import metrics_from_counts

GRID = np.linspace(0, 1, 1001, dtype=np.float32)


def histogram(scores, labels):
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels)
    if scores.shape != labels.shape or not scores.size:
        raise ValueError("Expected nonempty aligned scores and labels")
    if (
        not (scores.min() >= 0 and scores.max() <= 1)
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Expected finite unit scores and binary labels")
    idx = np.searchsorted(GRID, scores.ravel(), side="right") - 1
    bins = idx + len(GRID) * labels.ravel().astype(np.int64)
    return np.bincount(bins, minlength=2 * len(GRID)).reshape(2, -1)


def counts(hist, index):
    neg, pos = hist
    return metrics_from_counts(
        int(pos[index:].sum()),
        int(neg[index:].sum()),
        int(neg[:index].sum()),
        int(pos[:index].sum()),
    ).model_dump()


def average_precision(hist):
    """Step area under the PR curve with scores tied within each grid bin."""
    fp, tp = hist[:, ::-1].cumsum(axis=1)[:, ::-1]
    precision = tp / np.maximum(tp + fp, 1)
    return float(precision @ hist[1] / max(1, tp[0]))


def select(groups, *, split):
    """Maximize pooled F1 then prefer fewer false positives and a higher cutoff."""
    if split != "val" or not groups:
        raise ValueError("Thresholds require nonempty validation groups")
    pooled = sum(groups.values())
    fp, tp = pooled[:, ::-1].cumsum(axis=1)[:, ::-1]
    f1 = 2 * tp / np.maximum(1, tp[0] + tp + fp)
    index = len(f1) - 1 - int(f1[::-1].argmax())

    return {
        "threshold": index / 1000,
        "grid_average_precision": average_precision(pooled),
        "pooled": counts(pooled, index),
        "groups": {
            key: dict(
                **counts(hist, index), grid_average_precision=average_precision(hist)
            )
            for key, hist in groups.items()
        },
    }
