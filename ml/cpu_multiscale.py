"""Optional CPU-only Forest-Change experiment. Scores are uncalibrated."""

import argparse
import json
import platform
from pathlib import Path
from time import process_time
from zipfile import ZipFile

import joblib
import numpy as np
import psutil
import scipy
import sklearn
from PIL import Image
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ml.config import default_ml_config
from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.provenance import compute_file_sha256
from ml.siamese_unet import ensure_dataset_permitted

WINDOWS = (5, 17, 49)
FEATURES = ["dr", "dg", "db", "norm", "mean_r", "mean_g", "mean_b"] + [
    f"{name}_{size}" for size in WINDOWS for name in ("mean_norm", "norm_mean")
]
SEED = 42
SAMPLES = 2000
GRID = 10000
PARAMS = {
    "max_iter": 48,
    "max_leaf_nodes": 15,
    "random_state": SEED,
    "early_stopping": False,
}


def difference(a, b):
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[-1] != 3
        or a.dtype != np.uint8
        or b.dtype != np.uint8
    ):
        raise ValueError("Expected aligned uint8 RGB images")
    return (b.astype(np.float32) - a) / 255


def features(a, b):
    delta = difference(a, b)
    norm = np.linalg.norm(delta, axis=2)
    colour = (a.astype(np.float32) + b) / 510
    planes = [*delta.transpose(2, 0, 1), norm, *colour.transpose(2, 0, 1)]
    for size in WINDOWS:
        planes.append(uniform_filter(norm, size, mode="reflect"))
        mean = uniform_filter(delta, (size, size, 1), mode="reflect")
        planes.append(np.linalg.norm(mean, axis=2))
    return np.stack(planes, axis=-1)


def predict(model, a, b, tile=256):
    """Crop away the filter halo so internal tile edges never reflect."""
    if tile <= 0 or a.shape != b.shape:
        raise ValueError("Expected aligned images and a positive tile size")
    h, w = a.shape[:2]
    result = np.empty((h, w), dtype=np.float64)
    halo = max(WINDOWS) // 2
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            top, left = max(0, y - halo), max(0, x - halo)
            region = np.s_[top : y + tile + halo, left : x + tile + halo]
            block = features(a[region], b[region])
            core = block[y - top : y - top + tile, x - left : x - left + tile]
            scores = model.predict_proba(core.reshape(-1, len(FEATURES)))[:, 1]
            result[y : y + tile, x : x + tile] = scores.reshape(core.shape[:2])
    return result


def rgb(a, b, smooth=False):
    delta = difference(a, b).astype(np.float64)
    if smooth:
        # Divide by the actual support at the outer image edges.
        support = uniform_filter(np.ones(a.shape[:2]), 5, mode="constant")
        delta = uniform_filter(delta, (5, 5, 1), mode="constant") / support[..., None]
    return np.linalg.norm(delta, axis=2) / np.sqrt(3)


def read_pair(source, pair):
    def read(name, mode):
        with source.open(name) as stream, Image.open(stream) as image:
            return np.asarray(image.convert(mode))

    a, b = read(pair.path_a, "RGB"), read(pair.path_b, "RGB")
    target = read(pair.path_label, "L") >= 128
    if target.shape != a.shape[:2]:
        raise ValueError("Label dimensions differ from image")
    return a, b, target


def sample(a, b, target, rng):
    indices = rng.choice(target.size, SAMPLES, replace=False)
    return features(a, b).reshape(-1, len(FEATURES))[indices], target.ravel()[indices]


def train(source, pairs):
    rng = np.random.default_rng(SEED)
    rows = [sample(*read_pair(source, pair), rng) for pair in pairs]
    x, y = zip(*rows)
    return HistGradientBoostingClassifier(**PARAMS).fit(
        np.concatenate(x), np.concatenate(y)
    )


def best_metrics(hist):
    fp, tp = hist[:, ::-1].cumsum(axis=1)[:, ::-1]
    positives = tp[0]
    f1 = 2 * tp / (positives + tp + fp)
    i = int(f1.argmax())
    return {
        "threshold": i / GRID,
        "f1": f1[i],
        "iou": tp[i] / (positives + fp[i]),
        "precision": tp[i] / (tp[i] + fp[i]),
        "recall": tp[i] / positives,
        "fpr": fp[i] / fp[0],
    }


def validate(source, pairs, model):
    methods = {
        "rgb": rgb,
        "smooth5": lambda a, b: rgb(a, b, True),
        "multiscale": lambda a, b: predict(model, a, b),
    }
    hist = {key: np.zeros((2, GRID + 1), dtype=np.int64) for key in methods}
    seconds = dict.fromkeys(methods, 0.0)
    for pair in pairs:
        a, b, target = read_pair(source, pair)
        for key, score in methods.items():
            start = process_time()
            scores = score(a, b)
            seconds[key] += process_time() - start
            bins = (np.clip(scores, 0, 1) * GRID).astype(np.int32)
            for label in (0, 1):
                hist[key][label] += np.bincount(
                    bins[target == label], minlength=GRID + 1
                )
    return {
        key: dict(
            **best_metrics(hist[key]), cpu_ms_per_pair=seconds[key] * 1000 / len(pairs)
        )
        for key in methods
    }


def peak_mib():
    if platform.system() == "Windows":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if platform.system() == "Darwin" else 1024
    )


def run(archive, out):
    config = default_ml_config()
    ensure_dataset_permitted(config, "Forest-Change", purpose="training")
    ensure_dataset_permitted(config, "Forest-Change", purpose="evaluation")
    lock = json.loads(Path(__file__).with_name("forest_change_v1.json").read_text())
    if compute_file_sha256(archive) != lock["archive_sha256"]:
        raise ValueError("Forest-Change archive SHA-256 mismatch")
    manifest = load_group_isolated_forest_change_manifest(archive)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "model.joblib"
    with ZipFile(archive) as source, threadpool_limits(limits=1):
        start = process_time()
        model = train(source, manifest.splits["train"])
        elapsed = process_time() - start
        joblib.dump(model, checkpoint)
        metrics = validate(source, manifest.splits["val"], joblib.load(checkpoint))
    report = {
        "archive_sha256": lock["archive_sha256"],
        "split_counts": lock["split_counts"],
        "dataset_revision": lock["dataset_revision"],
        "linked_groups": manifest.linked_groups,
        "features": FEATURES,
        "parameters": PARAMS,
        "samples_per_pair": SAMPLES,
        "seed": SEED,
        "model_sha256": compute_file_sha256(checkpoint),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "threads": 1,
        "train_cpu_seconds": elapsed,
        "peak_mib": peak_mib(),
        "validation": metrics,
        "confidence_available": False,
    }
    data = json.dumps(report, indent=2)
    (out / "report.json").write_text(data + "\n", encoding="utf-8")
    print(data)


def infer(directory, before, after, output):
    """Only load a trusted local joblib artifact from this experiment."""
    checkpoint = directory / "model.joblib"
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if (
        report["features"] != FEATURES
        or report["sklearn"] != sklearn.__version__
        or compute_file_sha256(checkpoint) != report["model_sha256"]
    ):
        raise ValueError("Model, feature order or sklearn version mismatch")
    with Image.open(before) as a, Image.open(after) as b, threadpool_limits(limits=1):
        scores = predict(
            joblib.load(checkpoint),
            np.asarray(a.convert("RGB")),
            np.asarray(b.convert("RGB")),
        )
    threshold = report["validation"]["multiscale"]["threshold"]
    np.savez_compressed(
        output,
        raw_change_score=scores,
        mask=scores >= threshold,
        threshold=threshold,
        confidence_available=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("train")
    experiment.add_argument("archive", type=Path)
    experiment.add_argument("--out", type=Path, default=Path("build/cpu118"))
    scoring = commands.add_parser("predict")
    scoring.add_argument("directory", type=Path, help="Trusted local model directory")
    scoring.add_argument("before", type=Path)
    scoring.add_argument("after", type=Path)
    scoring.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        run(args.archive, args.out)
    else:
        infer(args.directory, args.before, args.after, args.output)
