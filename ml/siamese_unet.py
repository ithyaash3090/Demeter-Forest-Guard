"""PyTorch Siamese U-Net (shared ResNet-34 encoder) training and evaluation pipeline.

Key guardrails enforced by this module:
- Dataset permissions are checked against :class:`ml.config.MLConfig` before any
  training or evaluation run starts (e.g. ``JL1-CD-Trees`` is blocked by default).
- Outputs are uncalibrated raw change scores (``score_type="raw_change_score"``,
  ``confidence_available=False``). Probability calibration and final threshold
  selection for calibrated scores belong to the validation-only calibration step.
- The module can be imported safely in environments without PyTorch so CI and
  the mandatory RGB difference fallback remain operational.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ml.config import MLConfig, default_ml_config
from ml.provenance import InferenceProvenance, build_inference_provenance

try:
    import torch
    import torch.nn.functional as F
    from torch import nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in torch-free CI environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    from torchvision.models import ResNet34_Weights, resnet34

    TORCHVISION_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when torchvision is absent
    ResNet34_Weights = None  # type: ignore[assignment]
    resnet34 = None  # type: ignore[assignment]
    TORCHVISION_AVAILABLE = False


class BinaryChangeMetrics(BaseModel):
    """Held-out or validation binary change-detection metrics."""

    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)
    iou: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    false_positive_rate: float = Field(ge=0.0, le=1.0)


RAW_GRID = [i / 100 for i in range(1, 101)]


class GroupHistogram(BaseModel):
    """Counts indexed by the number of raw thresholds passed (inclusive)."""

    positive: list[int]
    negative: list[int]
    pairs: int = 0

    def metrics(self, index: int) -> BinaryChangeMetrics:
        cut = index + 1
        return metrics_from_counts(
            sum(self.positive[cut:]),
            sum(self.negative[cut:]),
            sum(self.negative[:cut]),
            sum(self.positive[:cut]),
        )


class ValidationFold(BaseModel):
    held_out: str
    raw_threshold: float
    metrics: BinaryChangeMetrics


class GroupValidation(BaseModel):
    histograms: dict[str, GroupHistogram]
    folds: list[ValidationFold]
    mean_f1: float
    worst_f1: float
    mean_fpr: float
    pooled_oof: BinaryChangeMetrics

    def rank(self) -> tuple[float, float, float]:
        return self.mean_f1, self.worst_f1, -self.mean_fpr


class SelectorComparison(BaseModel):
    baseline_epoch: int
    baseline_raw_threshold: float
    candidate_epoch: int
    candidate_raw_threshold: float
    candidate_pooled: BinaryChangeMetrics
    selected: Literal["pooled", "group_oof"]
    raw_grid: list[float]


def _pool(metrics: Sequence[BinaryChangeMetrics]) -> BinaryChangeMetrics:
    return metrics_from_counts(
        sum(m.tp for m in metrics),
        sum(m.fp for m in metrics),
        sum(m.tn for m in metrics),
        sum(m.fn for m in metrics),
    )


def _fit_raw_threshold(groups: Sequence[GroupHistogram], grid: list[float]):
    """Maximize pooled F1, then minimize FPR, then prefer the higher cutoff."""

    def candidate(index: int):
        pooled = _pool([group.metrics(index) for group in groups])
        return grid[index], pooled

    return max(
        map(candidate, range(len(grid))),
        key=lambda row: (row[1].f1, -row[1].false_positive_rate, row[0]),
    )


def score_validation_groups(
    groups: dict[str, GroupHistogram], grid: list[float]
) -> GroupValidation:
    if len(groups) != 5 or any(not name or h.pairs < 1 for name, h in groups.items()):
        raise ValueError("Expected five nonempty validation groups")
    if not grid or grid != sorted(set(grid)) or any(not 0 <= t <= 1 for t in grid):
        raise ValueError("Expected increasing raw thresholds in [0, 1]")
    for h in groups.values():
        for bins in (h.positive, h.negative):
            if len(bins) != len(grid) + 1 or min(bins) < 0:
                raise ValueError("Invalid score histogram")
    folds = []
    for held_out in sorted(groups):
        fit = [h for name, h in groups.items() if name != held_out]
        threshold, _ = _fit_raw_threshold(fit, grid)
        folds.append(
            ValidationFold(
                held_out=held_out,
                raw_threshold=threshold,
                metrics=groups[held_out].metrics(grid.index(threshold)),
            )
        )
    scores = [fold.metrics for fold in folds]
    return GroupValidation(
        histograms=groups,
        folds=folds,
        mean_f1=sum(m.f1 for m in scores) / len(scores),
        worst_f1=min(m.f1 for m in scores),
        mean_fpr=sum(m.false_positive_rate for m in scores) / len(scores),
        pooled_oof=_pool(scores),
    )


def _cache_batch(groups, batch, probs, truth, grid):
    ids = batch.get("group_id") if isinstance(batch, dict) else None
    if not isinstance(ids, (list, tuple)) or len(ids) != len(probs):
        raise ValueError("Supply one validation group_id per image pair")
    edges = probs.new_tensor(grid)
    bins = torch.bucketize(probs.contiguous(), edges, right=True).cpu()
    truth = truth.cpu()
    size = len(grid) + 1
    for name, indices, labels in zip(ids, bins, truth):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Missing validation group_id")
        hist = groups.setdefault(
            name, GroupHistogram(positive=[0] * size, negative=[0] * size)
        )
        hist.pairs += 1
        for counts, mask in ((hist.positive, labels), (hist.negative, ~labels)):
            added = torch.bincount(indices[mask], minlength=size).tolist()
            for i, count in enumerate(added):
                counts[i] += count


class TrainingConfig(BaseModel):
    """Hyperparameters for Siamese U-Net training and evaluation."""

    selector: Literal["pooled", "group_oof"] = "pooled"
    validation_only: bool = False
    epochs: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    dice_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    pos_weight: float | None = Field(default=None, gt=0.0)
    seed: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"
    architecture: Literal["siamese_unet_resnet34", "siamese_unet_v2"] = "siamese_unet_resnet34"
    pretrained_encoder: bool = False
    checkpoint_path: str | None = None


class EpochMetrics(BaseModel):
    """Per-epoch training and validation summary."""

    epoch: int = Field(ge=1)
    train_loss: float = Field(ge=0.0)
    val_loss: float = Field(ge=0.0)
    val_metrics: BinaryChangeMetrics
    group_validation: GroupValidation | None = None


class PipelineResult(BaseModel):
    """Structured output contract for a Siamese U-Net pipeline run."""

    model_name: Literal["siamese_unet_resnet34", "rgb_diff_baseline"] = (
        "siamese_unet_resnet34"
    )
    dataset_id: str = Field(min_length=1)
    score_type: Literal["raw_change_score"] = "raw_change_score"
    confidence_available: Literal[False] = False
    decision_threshold: float = Field(ge=0.0, le=1.0)
    threshold_selected_on: Literal["validation_only", "baseline_heuristic"] = (
        "baseline_heuristic"
    )
    device: str = Field(min_length=1)
    shared_weights: bool = True
    fallback_used: bool = False
    fallback_reason: str | None = None
    comparison: SelectorComparison | None = None
    history: list[EpochMetrics] = Field(default_factory=list)
    best_epoch: int | None = Field(default=None, ge=1)
    eval_metrics: BinaryChangeMetrics | None = None
    checkpoint_path: str | None = None
    provenance: InferenceProvenance | None = None


def _safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0.0 else numerator / denominator


def metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> BinaryChangeMetrics:
    """Compute IoU, precision, recall, F1, and FPR from confusion-matrix counts."""
    if min(tp, fp, tn, fn) < 0:
        raise ValueError("Confusion-matrix counts must be non-negative")
    return BinaryChangeMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        iou=round(_safe_div(tp, tp + fp + fn), 6),
        precision=round(_safe_div(tp, tp + fp), 6),
        recall=round(_safe_div(tp, tp + fn), 6),
        f1=round(_safe_div(2 * tp, (2 * tp) + fp + fn), 6),
        false_positive_rate=round(_safe_div(fp, fp + tn), 6),
    )


def compute_binary_metrics(
    predictions: Sequence[Sequence[bool | int]],
    targets: Sequence[Sequence[bool | int]],
) -> BinaryChangeMetrics:
    """Compute binary change-detection metrics for 2D boolean/int grids."""
    if not predictions or not targets:
        raise ValueError("predictions and targets must not be empty")
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have matching row counts")

    tp = fp = tn = fn = 0
    for row_idx, (pred_row, tgt_row) in enumerate(zip(predictions, targets)):
        if len(pred_row) != len(tgt_row):
            raise ValueError(
                f"Row {row_idx} width mismatch: pred={len(pred_row)}, target={len(tgt_row)}"
            )
        for p_val, t_val in zip(pred_row, tgt_row):
            pred = bool(p_val)
            tgt = bool(t_val)
            if pred and tgt:
                tp += 1
            elif pred and not tgt:
                fp += 1
            elif not pred and tgt:
                fn += 1
            else:
                tn += 1
    return metrics_from_counts(tp, fp, tn, fn)


def ensure_dataset_permitted(
    ml_config: MLConfig,
    dataset_id: str,
    *,
    purpose: Literal["training", "evaluation"] = "training",
) -> None:
    """Verify dataset permission record allows the requested pipeline stage."""
    by_id = {record.dataset_id: record for record in ml_config.dataset_permissions}
    record = by_id.get(dataset_id)
    if record is None:
        raise PermissionError(
            f"Dataset '{dataset_id}' is not listed in ml_config.dataset_permissions"
        )
    if purpose == "training" and not record.permitted_for_training:
        raise PermissionError(
            f"Dataset '{dataset_id}' is not permitted for training "
            f"(license: {record.license})"
        )
    if purpose == "evaluation" and not record.permitted_for_evaluation:
        raise PermissionError(
            f"Dataset '{dataset_id}' is not permitted for evaluation "
            f"(license: {record.license})"
        )


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is required for SiameseUNetResNet34. "
            "Use the RGB difference fallback (ml.rgb_diff.compute_rgb_diff) instead."
        )


def resolve_device(requested: Literal["auto", "cpu", "cuda"] = "auto") -> str:
    """Resolve execution device safely for PyTorch runs."""
    _require_torch()
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but not available")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if TORCH_AVAILABLE:

    class _ConvBlock(nn.Module):
        """Double 3x3 convolution block used in the U-Net decoder."""

        def __init__(self, in_channels: int, out_channels: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class _DecoderStage(nn.Module):
        """Upsample, concatenate skip features, and refine."""

        def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
            super().__init__()
            self.conv = _ConvBlock(in_channels + skip_channels, out_channels)

        def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            return self.conv(x)

    class ResNet34Encoder(nn.Module):
        """Shared ResNet-34 feature extractor exposing multi-scale U-Net skips."""

        def __init__(
            self,
            *,
            in_channels: int = 3,
            pretrained: bool = False,
        ) -> None:
            super().__init__()
            if not TORCHVISION_AVAILABLE:
                raise RuntimeError(
                    "torchvision is required to instantiate the ResNet-34 encoder."
                )
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            backbone = resnet34(weights=weights)
            if in_channels != 3:
                old_conv = backbone.conv1
                new_conv = nn.Conv2d(
                    in_channels,
                    old_conv.out_channels,
                    kernel_size=old_conv.kernel_size,
                    stride=old_conv.stride,
                    padding=old_conv.padding,
                    bias=old_conv.bias is not None,
                )
                backbone.conv1 = new_conv

            self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
            self.maxpool = backbone.maxpool
            self.layer1 = backbone.layer1  # 64 ch, H/4
            self.layer2 = backbone.layer2  # 128 ch, H/8
            self.layer3 = backbone.layer3  # 256 ch, H/16
            self.layer4 = backbone.layer4  # 512 ch, H/32

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            c1 = self.stem(x)       # (B, 64, H/2, W/2)
            p1 = self.maxpool(c1)   # (B, 64, H/4, W/4)
            c2 = self.layer1(p1)    # (B, 64, H/4, W/4)
            c3 = self.layer2(c2)    # (B, 128, H/8, W/8)
            c4 = self.layer3(c3)    # (B, 256, H/16, W/16)
            c5 = self.layer4(c4)    # (B, 512, H/32, W/32)
            return c1, c2, c3, c4, c5

    class SiameseUNetResNet34(nn.Module):
        """Siamese U-Net with a shared ResNet-34 encoder for bi-temporal change detection.

        Feature maps from ``before`` and ``after`` images are fused via absolute
        difference ``|f_after - f_before|`` at every scale so the architecture is
        weight-shared and symmetric across input pairs.
        """

        def __init__(
            self,
            *,
            in_channels: int = 3,
            pretrained_encoder: bool = False,
        ) -> None:
            super().__init__()
            if in_channels < 1:
                raise ValueError(f"in_channels must be >= 1, got {in_channels}")
            self.in_channels = in_channels
            self.shared_weights = True
            self.encoder = ResNet34Encoder(
                in_channels=in_channels,
                pretrained=pretrained_encoder,
            )

            self.dec4 = _DecoderStage(512, 256, 256)
            self.dec3 = _DecoderStage(256, 128, 128)
            self.dec2 = _DecoderStage(128, 64, 64)
            self.dec1 = _DecoderStage(64, 64, 64)
            self.head = nn.Sequential(
                _ConvBlock(64, 32),
                nn.Conv2d(32, 1, kernel_size=1),
            )

        def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
            """Return raw change logits of shape ``(B, 1, H, W)``."""
            if before.shape != after.shape:
                raise ValueError(
                    f"Misaligned tensors: before={tuple(before.shape)}, "
                    f"after={tuple(after.shape)}"
                )
            if before.ndim != 4 or before.shape[1] != self.in_channels:
                raise ValueError(
                    f"Expected (B, {self.in_channels}, H, W) tensors, "
                    f"got {tuple(before.shape)}"
                )

            input_hw = before.shape[-2:]
            feats_a = self.encoder(before)
            feats_b = self.encoder(after)
            d1, d2, d3, d4, d5 = (torch.abs(fb - fa) for fa, fb in zip(feats_a, feats_b))

            x = self.dec4(d5, d4)
            x = self.dec3(x, d3)
            x = self.dec2(x, d2)
            x = self.dec1(x, d1)
            if x.shape[-2:] != input_hw:
                x = F.interpolate(x, size=input_hw, mode="bilinear", align_corners=False)
            return self.head(x)

        @torch.no_grad()
        def predict_raw_score_map(
            self, before: torch.Tensor, after: torch.Tensor
        ) -> torch.Tensor:
            """Return uncalibrated raw change scores in ``[0, 1]`` (not confidence)."""
            was_training = self.training
            self.eval()
            try:
                return torch.sigmoid(self.forward(before, after))
            finally:
                if was_training:
                    self.train()

    class BCEDiceLoss(nn.Module):
        """Combined binary cross-entropy and soft Dice loss for change masks."""

        def __init__(
            self,
            *,
            dice_weight: float = 0.5,
            pos_weight: float | None = None,
            smooth: float = 1.0,
        ) -> None:
            super().__init__()
            if not (0.0 <= dice_weight <= 1.0):
                raise ValueError(f"dice_weight must be in [0, 1], got {dice_weight}")
            self.dice_weight = dice_weight
            self.smooth = smooth
            pw_tensor = None if pos_weight is None else torch.tensor([pos_weight])
            self.bce = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            targets_f = targets.float()
            if self.bce.pos_weight is not None and self.bce.pos_weight.device != logits.device:
                self.bce.pos_weight = self.bce.pos_weight.to(logits.device)
            bce_loss = self.bce(logits, targets_f)
            if self.dice_weight == 0.0:
                return bce_loss
            probs = torch.sigmoid(logits)
            dims = (1, 2, 3) if probs.ndim == 4 else tuple(range(probs.ndim))
            intersection = (probs * targets_f).sum(dim=dims)
            denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
            dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
            dice_loss = 1.0 - dice.mean()
            return (1.0 - self.dice_weight) * bce_loss + self.dice_weight * dice_loss

    def _unpack_batch(
        batch: Any, device: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(batch, dict):
            before, after, mask = batch["before"], batch["after"], batch["mask"]
        else:
            before, after, mask = batch
        before = before.to(device=device, dtype=torch.float32)
        after = after.to(device=device, dtype=torch.float32)
        mask = mask.to(device=device, dtype=torch.float32)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        return before, after, mask

    def train_one_epoch(
        model: SiameseUNetResNet34,
        loader: Any,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str,
    ) -> float:
        """Run one training epoch and return mean batch loss."""
        model.train()
        total_loss = 0.0
        batches = 0
        for batch in loader:
            before, after, mask = _unpack_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(before, after)
            loss = criterion(logits, mask)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item())
            batches += 1
        if batches == 0:
            raise ValueError("Training loader produced zero batches")
        return round(total_loss / batches, 6)

    @torch.no_grad()
    def evaluate_model(
        model: SiameseUNetResNet34,
        loader: Any,
        criterion: nn.Module,
        device: str,
        *,
        decision_threshold: float = 0.5,
        group_cache: dict[str, GroupHistogram] | None = None,
    ) -> tuple[float, BinaryChangeMetrics]:
        """Evaluate model loss and pixel-level confusion metrics on a loader."""
        if not (0.0 <= decision_threshold <= 1.0):
            raise ValueError(
                f"decision_threshold must be in [0, 1], got {decision_threshold}"
            )
        model.eval()
        total_loss = 0.0
        batches = 0
        tp = fp = tn = fn = 0
        for batch in loader:
            before, after, mask = _unpack_batch(batch, device)
            logits = model(before, after)
            loss = criterion(logits, mask)
            total_loss += float(loss.detach().cpu().item())
            batches += 1

            probs = torch.sigmoid(logits)
            preds = probs >= decision_threshold
            truth = mask >= 0.5
            if group_cache is not None:
                _cache_batch(group_cache, batch, probs, truth, RAW_GRID)
            tp += int((preds & truth).sum().item())
            fp += int((preds & ~truth).sum().item())
            fn += int((~preds & truth).sum().item())
            tn += int((~preds & ~truth).sum().item())

        if batches == 0:
            raise ValueError("Evaluation loader produced zero batches")
        avg_loss = round(total_loss / batches, 6)
        return avg_loss, metrics_from_counts(tp, fp, tn, fn)

else:  # pragma: no cover - fallback stubs when PyTorch is absent

    class SiameseUNetResNet34:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


def _select_best_state_rank(metrics: BinaryChangeMetrics) -> tuple[float, float, float]:
    return (metrics.f1, metrics.iou, -metrics.false_positive_rate)


def compare_selectors(
    history: list[EpochMetrics], baseline_threshold: float
) -> SelectorComparison:
    """Both epoch rankings use the same validation pass. Exact ties keep the first epoch."""
    if not history or any(row.group_validation is None for row in history):
        raise ValueError("Group validation is required for every epoch")

    def composition(row):
        return {
            name: (h.pairs, sum(h.positive), sum(h.negative))
            for name, h in row.group_validation.histograms.items()
        }

    expected = composition(history[0])
    if any(composition(row) != expected for row in history):
        raise ValueError("Validation groups or label counts changed across epochs")
    baseline = max(history, key=lambda row: _select_best_state_rank(row.val_metrics))
    candidate = max(history, key=lambda row: row.group_validation.rank())
    grid = RAW_GRID
    cutoff, pooled = _fit_raw_threshold(
        list(candidate.group_validation.histograms.values()), grid
    )
    improved = candidate.group_validation.mean_f1 > baseline.group_validation.mean_f1
    return SelectorComparison(
        baseline_epoch=baseline.epoch,
        baseline_raw_threshold=baseline_threshold,
        candidate_epoch=candidate.epoch,
        candidate_raw_threshold=cutoff,
        candidate_pooled=pooled,
        selected="group_oof" if improved else "pooled",
        raw_grid=grid,
    )


def run_training_pipeline(
    train_loader: Any,
    val_loader: Any,
    *,
    ml_config: MLConfig | None = None,
    train_config: TrainingConfig | None = None,
    test_loader: Any | None = None,
    dataset_id: str | None = None,
) -> PipelineResult:
    """Run permission-checked Siamese U-Net training, validation, and evaluation.

    If ``torch`` is unavailable and ``ml_config.model.rgb_fallback_enabled`` is
    ``True``, returns a fallback :class:`PipelineResult` pointing callers to the
    RGB difference baseline rather than crashing.
    """
    cfg = ml_config or default_ml_config()
    tcfg = train_config or TrainingConfig()
    if tcfg.validation_only:
        test_loader = None
    target_dataset = dataset_id or cfg.primary_split.dataset_id

    ensure_dataset_permitted(cfg, target_dataset, purpose="training")
    if test_loader is not None:
        ensure_dataset_permitted(cfg, target_dataset, purpose="evaluation")

    primary_record = next(
        (r for r in cfg.dataset_permissions if r.dataset_id == target_dataset),
        None,
    )
    dataset_revision = primary_record.pinned_revision if primary_record else None

    if not TORCH_AVAILABLE or not TORCHVISION_AVAILABLE:
        if cfg.model.rgb_fallback_enabled:
            missing = "PyTorch" if not TORCH_AVAILABLE else "torchvision"
            fallback_reason = (
                f"{missing} unavailable; use ml.rgb_diff.compute_rgb_diff fallback."
            )
            fallback_provenance = build_inference_provenance(
                model_name="rgb_diff_baseline",
                decision_threshold=tcfg.decision_threshold,
                threshold_selected_on="baseline_heuristic",
                calibration_method=cfg.calibration.calibration_method,
                calibration_fitted_on=cfg.calibration.calibration_fitted_on,
                score_type="raw_change_score",
                confidence_available=False,
                fallback_used=True,
                fallback_reason=fallback_reason,
                dataset_id=target_dataset,
                dataset_revision=dataset_revision,
            )
            return PipelineResult(
                model_name="rgb_diff_baseline",
                dataset_id=target_dataset,
                score_type="raw_change_score",
                confidence_available=False,
                decision_threshold=tcfg.decision_threshold,
                threshold_selected_on="baseline_heuristic",
                device="cpu",
                shared_weights=False,
                fallback_used=True,
                fallback_reason=fallback_reason,
                provenance=fallback_provenance,
            )
        _require_torch()

    device = resolve_device(tcfg.device)
    _set_seed(tcfg.seed)

    metadata = {"architecture": tcfg.architecture}
    if tcfg.architecture == "siamese_unet_v2":
        from ml.siamese_v2 import SiameseV2

        if cfg.model.input_channels != 3:
            raise ValueError("Siamese v2 requires RGB input")
        model = SiameseV2(pretrained=tcfg.pretrained_encoder).to(device)
        metadata.update(align=model.align, model_version=model.model_version)
    else:
        model = SiameseUNetResNet34(
            in_channels=cfg.model.input_channels,
            pretrained_encoder=tcfg.pretrained_encoder,
        ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.learning_rate,
        weight_decay=tcfg.weight_decay,
    )
    criterion = BCEDiceLoss(
        dice_weight=tcfg.dice_weight,
        pos_weight=tcfg.pos_weight,
    )

    history: list[EpochMetrics] = []
    best_epoch: int | None = None
    best_rank: tuple[float, float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    candidate_state = None
    candidate_rank = None
    for epoch in range(1, tcfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        cache = {} if tcfg.selector == "group_oof" else None
        val_loss, val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            decision_threshold=tcfg.decision_threshold,
            group_cache=cache,
        )
        grouped = score_validation_groups(cache, RAW_GRID) if cache is not None else None
        if grouped and (candidate_rank is None or grouped.rank() > candidate_rank):
            candidate_rank = grouped.rank()
            candidate_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        history.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_metrics=val_metrics,
                group_validation=grouped,
            )
        )
        rank = _select_best_state_rank(val_metrics)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    comparison = None
    threshold = tcfg.decision_threshold
    source = "baseline_heuristic"
    if tcfg.selector == "group_oof":
        comparison = compare_selectors(history, threshold)
        if comparison.selected == "group_oof":
            best_epoch = comparison.candidate_epoch
            best_state = candidate_state
            threshold = comparison.candidate_raw_threshold
            source = "validation_only"

    if best_state is not None:
        model.load_state_dict(best_state)

    saved_checkpoint: str | None = None
    if tcfg.checkpoint_path is not None and best_state is not None:
        ckpt_path = Path(tcfg.checkpoint_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": "siamese_unet_resnet34",
                "dataset_id": target_dataset,
                "best_epoch": best_epoch,
                "decision_threshold": threshold,
                "threshold_selected_on": source,
                "score_type": "raw_change_score",
                "confidence_available": False,
                **metadata,
                "state_dict": best_state,
            },
            ckpt_path,
        )
        saved_checkpoint = str(ckpt_path)

    eval_metrics: BinaryChangeMetrics | None = None
    if test_loader is not None:
        _, eval_metrics = evaluate_model(
            model,
            test_loader,
            criterion,
            device,
            decision_threshold=threshold,
        )

    provenance = build_inference_provenance(
        model_name="siamese_unet_resnet34",
        encoder=cfg.model.encoder,
        model_version=metadata.get("model_version"),
        checkpoint_path=saved_checkpoint,
        decision_threshold=threshold,
        threshold_selected_on=source,
        threshold_selection_criterion="pooled raw F1" if source == "validation_only" else None,
        threshold_reference_split="val" if source == "validation_only" else None,
        calibration_method="none",
        calibration_fitted_on="none",
        score_type="raw_change_score",
        confidence_available=False,
        dataset_id=target_dataset,
        dataset_revision=dataset_revision,
    )

    return PipelineResult(
        model_name="siamese_unet_resnet34",
        dataset_id=target_dataset,
        score_type="raw_change_score",
        confidence_available=False,
        decision_threshold=threshold,
        threshold_selected_on=source,
        device=device,
        shared_weights=True,
        fallback_used=False,
        history=history,
        comparison=comparison,
        best_epoch=best_epoch,
        eval_metrics=eval_metrics,
        checkpoint_path=saved_checkpoint,
        provenance=provenance,
    )
