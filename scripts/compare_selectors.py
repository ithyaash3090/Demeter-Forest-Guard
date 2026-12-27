"""Compare checkpoint selectors without building a test loader."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from ml.dataset_loader import load_group_isolated_forest_change_manifest
from ml.provenance import compute_file_sha256
from ml.release import load_release
from ml.siamese_unet import TrainingConfig, _require_torch, run_training_pipeline


def loaders(archive: Path, batch_size: int):
    _require_torch()
    from torch.utils.data import DataLoader

    from ml.evaluation import GroupedValidation, _ManifestPairDataset

    release = load_release()
    if compute_file_sha256(archive) != release.archive_sha256:
        raise ValueError("Forest-Change archive SHA-256 mismatch")
    manifest = load_group_isolated_forest_change_manifest(archive)
    with ZipFile(archive) as source:
        train = _ManifestPairDataset(manifest.splits["train"], source.read)
        val = _ManifestPairDataset(manifest.splits["val"], source.read)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(GroupedValidation(val), batch_size=batch_size),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("build/selector119"))
    args = parser.parse_args()
    config = TrainingConfig(
        selector="group_oof",
        validation_only=True,
        epochs=args.epochs,
        checkpoint_path=str(args.output / "selected.pt"),
    )
    train, val = loaders(args.archive, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=False)
    result = run_training_pipeline(train, val, train_config=config)
    if result.fallback_used:
        raise RuntimeError(result.fallback_reason)
    (args.output / "comparison.json").write_text(result.model_dump_json(indent=2))
    print(result.comparison.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
