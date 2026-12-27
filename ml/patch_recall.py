"""One-to-one patch recall for fixed masks. No threshold fitting here."""

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def patch_counts(prediction, truth, *, min_iou=0.25):
    """Match as many distinct labelled patches as possible at the given IoU.

    Only overlapping component pairs enter the graph. Count splits and merges
    before the IoU filter to expose fragmentation even below the match cutoff.
    """
    if prediction.shape != truth.shape or truth.ndim != 2 or not truth.size:
        raise ValueError("Expected two aligned nonempty 2D masks")
    if not 0 < min_iou <= 1:
        raise ValueError("Expected an IoU in (0, 1]")
    structure = np.ones((3, 3), dtype=bool)
    actual, n = ndimage.label(truth, structure)
    predicted, m = ndimage.label(prediction, structure)
    sizes = np.bincount(actual.ravel(), minlength=n + 1)[1:]
    areas = np.bincount(predicted.ravel(), minlength=m + 1)[1:]
    both = (actual > 0) & (predicted > 0)
    keys = (actual[both].astype(np.int64) - 1) * m + predicted[both] - 1
    keys, overlap = np.unique(keys, return_counts=True)
    row, col = np.divmod(keys, max(1, m))
    splits = np.count_nonzero(np.bincount(row) > 1)
    merges = np.count_nonzero(np.bincount(col) > 1)
    valid = overlap >= min_iou * (sizes[row] + areas[col] - overlap)
    graph = csr_matrix((np.ones(valid.sum()), (row[valid], col[valid])), shape=(n, m))
    detected = maximum_bipartite_matching(graph, perm_type="column") >= 0
    small = sizes < 500
    return {
        "small_detected": int((detected & small).sum()),
        "small_missed": int((~detected & small).sum()),
        "large_detected": int((detected & ~small).sum()),
        "large_missed": int((~detected & ~small).sum()),
        "unmatched_predictions": int(m - detected.sum()),
        "split_labels": int(splits),
        "merged_predictions": int(merges),
    }
