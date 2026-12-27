"""Train and select a candidate without constructing a held-out loader."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ml.config import default_ml_config
from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.evaluation import _ManifestPairDataset
from ml.provenance import compute_file_sha256
from ml.release import load_release
from ml.siamese_unet import ensure_dataset_permitted, resolve_device
from ml.siamese_v2 import DEFAULT_CROP, AugmentedPairs, SiameseV2
from ml.validation_grid import GRID, histogram, select

CLIP_NORM = 1.0
FLOOR = 0.05


class BatchBCEDiceLoss(nn.Module):
    def forward(self, logits, targets):
        logits, targets = logits.float(), targets.float()
        p = logits.sigmoid()
        dice = (2 * (p * targets).sum() + 1) / (p.sum() + targets.sum() + 1)
        return 0.5 * (F.binary_cross_entropy_with_logits(logits, targets) + (1 - dice))


class FocalTverskyLoss(nn.Module):
    """Penalize false negatives more heavily and retain BCE on empty batches."""

    def forward(self, logits, targets):
        logits, targets = logits.float(), targets.float()
        p = logits.sigmoid()
        tp = (p * targets).sum()
        fp = (p * (1 - targets)).sum()
        fn = ((1 - p) * targets).sum()
        error = 1 - (tp + 1) / (tp + 0.35 * fp + 0.65 * fn + 1)
        return 0.5 * (
            F.binary_cross_entropy_with_logits(logits, targets) + error.pow(1.33)
        )


def load_data(path, splits):
    if not splits or set(splits) - {"train", "val"}:
        raise ValueError("Only train and validation pairs are available for selection")
    release = load_release()
    if compute_file_sha256(path) != release.archive_sha256:
        raise ValueError("Forest-Change archive digest mismatch")
    cfg = default_ml_config()
    for split in splits:
        ensure_dataset_permitted(
            cfg,
            release.dataset_id,
            purpose="training" if split == "train" else "evaluation",
        )
    manifest = load_group_isolated_forest_change_manifest(path)
    if (
        manifest.counts
        != tuple(release.split_counts[k] for k in ("train", "val", "test"))
        or manifest.linked_groups != release.linked_groups
    ):
        raise ValueError("Unexpected split counts or linked groups")
    for key in ("train", "val"):
        if any(p.split != key or not p.group_id for p in manifest.splits[key]):
            raise ValueError("Invalid pair split or missing group")
    train_groups = {p.group_id for p in manifest.splits["train"]}
    if any(p.group_id in train_groups for p in manifest.splits["val"]):
        raise ValueError("Linked group crosses training and validation")
    with ZipFile(path) as source:
        return [_ManifestPairDataset(manifest.splits[k], source.read) for k in splits]


def schedule(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return FLOOR + (1 - FLOOR) * (1 + math.cos(math.pi * min(1, progress))) / 2


def optimizer_for(model, lr, steps, epochs):
    encoder, decoder = [], []
    for name, param in model.named_parameters():
        (encoder if name.startswith("encoder.") else decoder).append(param)
    opt = torch.optim.AdamW(
        [{"params": encoder, "lr": lr * 0.2}, {"params": decoder, "lr": lr}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: schedule(step, steps * epochs, steps)
    )
    return opt, scheduler


@torch.inference_mode()
def validate(model, dataset, device, batch_size):
    expected = load_release().split_counts["val"]
    if (
        len(dataset.pairs) != expected
        or len(dataset) != expected
        or any(p.split != "val" for p in dataset.pairs)
        or len({p.pair_id for p in dataset.pairs}) != expected
    ):
        raise ValueError("Expected validation pairs")
    model.eval()
    groups = {}
    ids = iter(p.group_id for p in dataset.pairs)
    for a, b, y in DataLoader(dataset, batch_size=batch_size):
        scores = model(a.to(device), b.to(device)).sigmoid().cpu().numpy()
        for score, label in zip(scores, y.numpy()):
            group = next(ids)
            groups[group] = groups.get(group, 0) + histogram(score, label)
    if next(ids, None) is not None:
        raise ValueError("Incomplete validation pass")
    return select(groups, split="val")


def checkpoint_rank(metrics):
    m = metrics["pooled"]
    return (
        m["f1"],
        m["iou"],
        metrics["grid_average_precision"],
        -m["false_positive_rate"],
    )


def train(
    archive,
    out,
    *,
    epochs=18,
    batch_size=4,
    lr=0.0006,
    seed=42,
    device="auto",
    pretrained=True,
    augment=True,
    crop_size=DEFAULT_CROP,
    jitter=True,
    align=False,
    loss="batch_dice",
    amp=True,
):
    if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive epochs, batch size and learning rate")
    device = resolve_device(device)
    amp = amp and device == "cuda"
    torch.manual_seed(seed)
    train_set, val_set = load_data(archive, ("train", "val"))
    if augment:
        train_set = AugmentedPairs(train_set, seed, size=crop_size, jitter=jitter)
    loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = SiameseV2(pretrained=pretrained, align=align).to(device)
    if device == "cuda":
        model.to(memory_format=torch.channels_last)
    opt, scheduler = optimizer_for(model, lr, len(loader), epochs)
    criterion = {"batch_dice": BatchBCEDiceLoss, "focal_tversky": FocalTverskyLoss}[
        loss
    ]()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    recipe = {
        "architecture": model.architecture,
        "pretrained": pretrained,
        "align": align,
        "augment": augment,
        "pair_recipe": train_set.recipe() if augment else None,
        "loss": loss,
        "epochs": epochs,
        "seed": seed,
        "batch_size": batch_size,
        "lr": lr,
        "encoder_lr": opt.param_groups[0]["initial_lr"],
        "decoder_lr": lr,
        "weight_decay": opt.defaults["weight_decay"],
        "warmup_steps": len(loader),
        "cosine_floor": FLOOR,
        "clip_norm": CLIP_NORM,
        "validation_pairs": len(val_set),
        "threshold_count": len(GRID),
        "amp": amp,
        "torch_version": str(torch.__version__),
        "device": device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "archive_sha256": load_release().archive_sha256,
    }
    out.mkdir(parents=True, exist_ok=False)
    print(recipe, flush=True)
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        if augment:
            train_set.epoch = epoch
        model.train()
        total = 0.0
        for a, b, y in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=amp):
                logits = model(a.to(device), b.to(device))
            value = criterion(logits, y.to(device))
            scaler.scale(value).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(
                model.parameters(), CLIP_NORM, error_if_nonfinite=not amp
            )
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            total += value.detach().item() * len(a)
        metrics = validate(model, val_set, device, batch_size)
        history.append(dict(epoch=epoch, train_loss=total / len(train_set), **metrics))
        m = metrics["pooled"]
        rank = checkpoint_rank(metrics)
        if best is None or rank > best:
            best, selected = rank, epoch
            torch.save(
                dict(
                    **recipe,
                    state_dict=model.state_dict(),
                    best_epoch=epoch,
                    raw_threshold=metrics["threshold"],
                ),
                out / "selected.pt",
            )
        print(epoch, round(total / len(train_set), 5), m, "best", selected, flush=True)
        (out / "training.json").write_text(
            json.dumps(
                {"recipe": recipe, "best_epoch": selected, "history": history},
                allow_nan=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0006)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop-size", type=int, default=DEFAULT_CROP)
    parser.add_argument(
        "--jitter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Independent illumination drift under --augment",
    )
    parser.add_argument(
        "--loss", choices=("batch_dice", "focal_tversky"), default="batch_dice"
    )
    for key in ("pretrained", "augment", "amp", "align"):
        parser.add_argument(
            "--" + key, action=argparse.BooleanOptionalAction, default=key != "align"
        )
    torch.set_num_threads(6)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
