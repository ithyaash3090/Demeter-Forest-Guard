"""Build and verify change overlays for aligned Sentinel-2 review previews."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

LOCK = json.loads((Path(__file__).resolve().parents[1] / "ml/forest_change_v1.json").read_text(encoding="utf8"))
UNET = LOCK["models"]["siamese_unet_resnet34"]
RUN = dict(model=UNET["model_version"], model_sha256=UNET["checkpoint_sha256"],
           archive_sha256=LOCK["archive_sha256"], dataset_revision=LOCK["dataset_revision"],
           threshold=UNET["decision_threshold"], threshold_source=LOCK["threshold_selected_on"],
           calibration=UNET["parameters"], threshold_on_calibrated=True, confidence_available=False)
INDEX = "model-results.json"
# Alpha encodes the three states so a release can recount the displayed masks.
CLEAR, EXCLUDED, FLAG = 0, 95, 195


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def classify(scores, usable, threshold):
    if (usable.ndim != 2 or usable.dtype != bool or scores.shape != usable.shape
            or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1
            or not 0 < threshold <= 1):
        raise ValueError("Invalid score map, validity grid or threshold")
    return (scores >= threshold) & usable


def overlay(valid, changed):
    if (valid.dtype != bool or changed.dtype != bool or valid.shape != changed.shape
            or valid.ndim != 2 or (changed & ~valid).any()):
        raise ValueError("Invalid prediction mask")
    rgba = np.zeros((*valid.shape, 4), dtype=np.uint8)
    rgba[~valid] = (22, 40, 50, EXCLUDED)
    rgba[changed] = (255, 165, 0, FLAG)
    return Image.fromarray(rgba)


def model_heatmap(scores, usable, threshold):
    """Calibrated change scores on the shared grid. Red begins at the locked cutoff."""
    flagged = classify(scores, usable, threshold)
    rgba = np.zeros((*usable.shape, 4), dtype=np.uint8)
    rgba[:, :, 0] = 255
    rgba[:, :, 1] = np.ceil(220 * np.maximum(0, 1 - scores / threshold))
    # Subthreshold pixels stay faint. Keep alpha nonzero to encode valid support.
    weak = np.minimum(scores / threshold, 1.0)
    rgba[:, :, 3] = np.where(usable, 1 + np.rint(48 * weak**2), 0)
    rgba[flagged, 3] = 160 + np.rint(60 * scores[flagged])
    # One-pixel inner rim, including holes and tile edges. Never expand a flag.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(flagged, 1), (3, 3))
    rim = flagged & ~windows.all(axis=(-2, -1))
    rgba[rim, 3] = 255
    return Image.fromarray(rgba)


def recount(images):
    ab, ac = [np.asarray(image.getchannel("A")) for image in images]
    if ab.shape != ac.shape or any(not np.isin(a, [CLEAR, EXCLUDED, FLAG]).all() for a in (ab, ac)):
        raise ValueError("Invalid overlay encoding or alignment")
    initial = ab == FLAG
    visible = initial & (ac != EXCLUDED)
    return dict(total=int(ab.size), usable_ab=int((ab != EXCLUDED).sum()),
                usable_ac=int((ac != EXCLUDED).sum()), flagged=int(initial.sum()),
                changed_ac=int((ac == FLAG).sum()), visible=int(visible.sum()),
                persistent=int((visible & (ac == FLAG)).sum()))


def verify_site(folder, meta, entry):
    if entry["version"] != meta["version"] or entry["frames"] != meta["frames"]:
        raise ValueError("Different scene or evidence version")
    size = (entry["width"], entry["height"])
    for frame, expected in zip(meta["frames"], entry["images"], strict=True):
        path = folder / f"{frame['role']}-{frame['acquired']}.png"
        with Image.open(path) as image:
            if image.size != size or digest(path) != expected:
                raise ValueError(f"Stale model input {path}")
    masks = []
    for role, checksum in zip("BC", entry["masks"], strict=True):
        path = folder / f"model-{role}.png"
        with Image.open(path) as image:
            if image.size != size or image.mode != "RGBA" or digest(path) != checksum:
                raise ValueError(f"Stale model mask {path}")
            masks.append(image.copy())
    for role, mask, expected in zip("BC", masks, entry["heatmaps"], strict=True):
        path = folder / f"model-heat-{role}.png"
        with Image.open(path) as heat:
            if heat.size != size or heat.mode != "RGBA" or digest(path) != expected:
                raise ValueError(f"Stale model heatmap {path}")
            pixels = np.asarray(heat)
            valid = pixels[..., 3] > 0
            flags = np.asarray(mask.getchannel("A"))
            if (not np.array_equal(valid, flags != EXCLUDED)
                    or not np.array_equal(valid & (pixels[..., 1] == 0), flags == FLAG)):
                raise ValueError(f"Heatmap disagrees with the prediction mask for {path}")
    if recount(masks) != entry["counts"]:
        raise ValueError("Model counts differ from the published overlays")


def check_run(index, sites):
    if (any(index.get(key) != value for key, value in RUN.items())
            or index.get("confidence_available") is not False
            or index.get("threshold_on_calibrated") is not True
            or index["sites"].keys() != sites.keys()):
        raise ValueError("Expected the original Forest-Change v1 Siamese U-Net run")
