"""Compare fixed v1 flip averaging on validation groups only. Never publish these masks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion

from ml.benchmark_v2 import evaluation_data
from ml.calibration import PlattParameters
from ml.evaluation import apply_platt_array
from ml.postprocess import confusion, view_scores
from ml.siamese_unet import metrics_from_counts
from scripts.model_masks import RUN
from scripts.predict_sites import load_original


def boundary(mask):
    return mask & ~binary_erosion(mask, structure=np.ones((3, 3), bool))


def compare(archive, checkpoint):
    dataset = evaluation_data(archive, "val")
    model = load_original(checkpoint)
    fit = PlattParameters(**RUN["calibration"])
    reports = {}
    for n in (1, 4):
        reports[n] = defaultdict(lambda: np.zeros(8, dtype=np.float64))
    for i, pair in enumerate(dataset.pairs):
        a, b, labels = dataset[i]
        truth = labels[0].numpy().astype(bool)
        views = view_scores(model, a[None].contiguous(), b[None].contiguous(), (1, 4))
        for n, output in views.items():
            raw = output[0, 0].numpy().astype(float)
            scores = apply_platt_array(raw, fit)
            mask = scores >= RUN["threshold"]
            edge = boundary(mask)
            target = boundary(truth)
            reports[n][pair.group_id] += [
                *confusion(mask, truth),
                (edge & target).sum(),
                edge.sum() + target.sum(),
                np.square(raw - truth).sum(),
                np.square(scores - truth).sum(),
            ]

    def summary(row):
        result = metrics_from_counts(*map(int, row[:4])).model_dump()
        return dict(
            result,
            exact_boundary_f1=2 * row[4] / row[5] if row[5] else None,
            raw_brier=row[6] / row[:4].sum(),
            platt_brier=row[7] / row[:4].sum(),
        )

    return {
        "split": "val",
        "pairs": len(dataset),
        "checkpoint": RUN["model_sha256"],
        "threshold": RUN["threshold"],
        "views": {
            n: {
                "pooled": summary(sum(rows.values())),
                "groups": {k: summary(v) for k, v in rows.items()},
            }
            for n, rows in reports.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    print(json.dumps(compare(args.archive, args.checkpoint), indent=2, allow_nan=False))
