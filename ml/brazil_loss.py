"""Experimental conversion screening. Never replaces the frozen visual model."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from imagery.forest_sources import catalog

VALIDATION = {"21LYK", "22LDN"}
TEST = {"21MXN", "20LRR"}
FEATURES = ["ndvi", "nbr", "red", "nir", "swir2"]


def split(group):
    if group in VALIDATION:
        return "validation"
    if group in TEST:
        return "test"
    return "train"


def design(d):
    support = d["forest"] & d["okB"] & d["okC"]
    a, b, c = d["A"], d["B"], d["C"]
    blocks = [a, b, c, a - b, a - c]
    # Context is confined to eligible pixels, without mixing across sites.
    weight = uniform_filter(support.astype("float32"), size=9)
    for delta in (a - b, a - c):
        avg = uniform_filter(np.where(support, delta[:2], 0), size=(1, 9, 9))
        blocks.append(avg / np.maximum(weight, 0.001))
    return np.concatenate(blocks)[:, support].T.copy(), support


def metrics(y, pred):
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "observed": int(y.size),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "area_bias_ha": (fp - fn) * 0.01,
    }


def choose(y, p):
    if not y.any() or y.all():
        raise ValueError("Validation needs both classes")
    return max(
        (i / 1000 for i in range(1, 1000)), key=lambda t: metrics(y, p >= t)["f1"]
    )


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    sites = catalog(data)
    samples = {s: [] for s in ("train", "validation", "test")}
    rng = np.random.default_rng(482)
    digest = sha256()
    for key, s in sorted(sites.items()):
        if not key.startswith("BR"):
            continue
        path = data / "forest" / key / "stack.npz"
        digest.update(key.encode() + path.read_bytes())
        with np.load(path) as d:
            x, m = design(d)
            valid = ~d["unknown"][m]
            y = d["label"][m]
            part = split(s["group"])
            if part == "train":
                # Full positives and a reproducible subset of unlabelled pixels.
                valid &= y | (rng.random(len(y)) < 0.12)
            samples[part].append((x[valid], y[valid]))
    pairs = {
        part: tuple(np.concatenate(v) for v in zip(*rows))
        for part, rows in samples.items()
    }
    model = HistGradientBoostingClassifier(
        random_state=482,
        max_leaf_nodes=15,
        max_iter=90,
        learning_rate=0.08,
        min_samples_leaf=60,
        early_stopping=False,
    )
    model.fit(*pairs["train"])
    x, y = pairs["validation"]
    threshold = choose(y, model.predict_proba(x)[:, 1])
    report = {
        "target": "INPE PRODES 2024 mapped clearing within candidate baseline forest",
        "features": FEATURES,
        "training_stack_sha256": digest.hexdigest(),
        "threshold": threshold,
        "threshold_source": "validation",
        "confidence_available": False,
        "groups": {
            s["group"]: split(s["group"])
            for k, s in sites.items()
            if k.startswith("BR")
        },
        "train_pixels": len(pairs["train"][1]),
        "train_positive": int(pairs["train"][1].sum()),
    }
    for part in ("validation", "test"):
        x, y = pairs[part]
        report[part] = metrics(y, model.predict_proba(x)[:, 1] >= threshold)
        # A comparison on exactly the same pixels. This rule has no tuned parameters.
        report[part + "_ndvi_rule"] = metrics(y, (x[:, 15] > 0.2) & (x[:, 20] > 0.2))
    file = out / "forest.joblib"
    joblib.dump(model, file)
    report["model_sha256"] = sha256(file.read_bytes()).hexdigest()
    (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    predictions = {}
    for k, s in sites.items():
        with np.load(data / "forest" / k / "stack.npz") as d:
            x, m = design(d)
            mask = np.zeros(m.shape, bool)
            if len(x):
                mask[m] = model.predict_proba(x)[:, 1] >= threshold
            np.save(out / (k + ".npy"), mask)
        predictions[k] = {
            "mask": sha256((out / (k + ".npy")).read_bytes()).hexdigest(),
            "inputs": sha256(
                (data / "forest" / k / "stack.npz").read_bytes()
            ).hexdigest(),
        }
    (out / "manifest.json").write_text(
        json.dumps(
            {"model": report["model_sha256"], "sites": predictions}, sort_keys=True
        )
    )
    print("Scored", len(sites))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]), Path(sys.argv[2]))
