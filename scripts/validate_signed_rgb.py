"""Compare raw RGB scorers on the pinned Forest-Change validation split only."""

import argparse
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile

import numpy as np
from scipy import ndimage

from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.evaluation import _open_pair_arrays, rgb_pair_scores
from ml.provenance import compute_file_sha256
from ml.release import load_release
from ml.siamese_unet import metrics_from_counts

GRID = np.arange(10001) / 10000
SCORERS = ("rgb_diff_baseline", "rgb_signed_5x5")


def small_regions(target):
    """Identify 8-connected foreground components with at most 100 pixels."""
    labels, _ = ndimage.label(target, structure=np.ones((3, 3)))
    small = np.bincount(labels.ravel()) <= 100
    small[0] = False
    return labels, np.flatnonzero(small)


class Sweep:
    """Pool counts across pairs without retaining individual images."""

    def __init__(self):
        self.hist = np.zeros((4, GRID.size), dtype=np.int64)
        self.seconds = 0.0

    def add(self, scores, target, labels, small_ids):
        # Right insertion makes an exact grid match a positive prediction.
        bins = np.searchsorted(GRID, scores, side="right") - 1
        positive = target.ravel().astype(bool)
        peaks = np.zeros(labels.max() + 1, dtype=np.int64)
        np.maximum.at(peaks, labels.ravel(), bins)
        small_pixels = np.isin(labels.ravel(), small_ids)
        for row, values in zip(self.hist, (
            bins[positive], bins[~positive], bins[small_pixels], peaks[small_ids]
        )):
            row += np.bincount(values, minlength=GRID.size)

    def result(self):
        tp, fp, small_tp, hits = self.hist[:, ::-1].cumsum(axis=1)[:, ::-1]
        f1 = 2 * tp / np.maximum(tp[0] + tp + fp, 1)
        i = int(f1.argmax())
        metrics = metrics_from_counts(
            int(tp[i]), int(fp[i]), int(fp[0] - fp[i]), int(tp[0] - tp[i])
        )
        return {
            "threshold": float(GRID[i]),
            **metrics.model_dump(),
            "small_pixels": int(small_tp[0]),
            "small_pixel_recall": float(small_tp[i] / small_tp[0]) if small_tp[0] else None,
            "small_regions": int(hits[0]),
            "small_region_recall": float(hits[i] / hits[0]) if hits[0] else None,
            "scoring_cpu_seconds": self.seconds,
        }


def compare(archive: Path):
    release = load_release()
    if compute_file_sha256(archive) != release.archive_sha256:
        raise ValueError("Forest-Change archive SHA-256 mismatch")
    manifest = load_group_isolated_forest_change_manifest(archive)
    sweeps = {name: Sweep() for name in SCORERS}
    with ZipFile(archive) as source:
        for pair in manifest.splits["val"]:
            before, after, target = _open_pair_arrays(pair, source.read)
            labels, small_ids = small_regions(target)
            for name, sweep in sweeps.items():
                start = process_time()
                scores = rgb_pair_scores(before, after, scorer=name)
                sweep.seconds += process_time() - start
                sweep.add(scores, target, labels, small_ids)
    return {
        "archive_sha256": release.archive_sha256,
        "validation_pairs": len(manifest.splits["val"]),
        "scores": {name: sweep.result() for name, sweep in sweeps.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(compare(parser.parse_args().archive), indent=2))
