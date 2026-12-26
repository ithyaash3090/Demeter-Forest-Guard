"""Validation-only threshold selection and probability calibration (Phase 3 Task 1).

This module implements:
- Validation-only decision threshold selection over raw change scores or
  calibrated probabilities (defaulting to F1, with optional IoU, Youden's J,
  and maximum false-positive-rate constraints).
- Probability calibration fitted strictly on validation data using pure-Python
  Platt scaling, temperature scaling, or PAVA isotonic regression.
- Automatic uncalibrated fallback whenever calibration is disabled, lacks
  enough samples or both classes, is non-monotonic, or fails to improve
  validation calibration quality.

All guardrails match ``ml.config.ThresholdAndCalibrationConfig`` and
``ml.change_map_contract.ChangeMapContract``: uncalibrated runs always report
``score_type="raw_change_score"`` and ``confidence_available=False``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ml.config import ThresholdAndCalibrationConfig
from ml.siamese_unet import BinaryChangeMetrics, metrics_from_counts

CalibrationMethod = Literal["none", "platt", "isotonic", "temperature"]
ThresholdObjective = Literal["f1", "iou", "youden_j"]
SplitLabel = Literal["train", "val", "test"]

_PROB_EPS = 1e-6
_LOG_LOSS_EPS = 1e-7
_GOLDEN_RATIO_INV = (math.sqrt(5.0) - 1.0) / 2.0


class ReliabilityBin(BaseModel):
    """Summary statistics for a single reliability-diagram probability bin."""

    bin_lower: float = Field(ge=0.0, le=1.0)
    bin_upper: float = Field(ge=0.0, le=1.0)
    count: int = Field(ge=0)
    mean_predicted: float | None = Field(default=None, ge=0.0, le=1.0)
    empirical_positive_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class CalibrationMetrics(BaseModel):
    """Proper scoring rules and reliability statistics for change scores."""

    sample_count: int = Field(ge=1)
    positive_count: int = Field(ge=0)
    negative_count: int = Field(ge=0)
    brier_score: float = Field(ge=0.0, le=1.0)
    log_loss: float = Field(ge=0.0)
    ece: float = Field(ge=0.0, le=1.0)
    n_bins: int = Field(ge=1)
    reliability_bins: list[ReliabilityBin] = Field(default_factory=list)


class PlattParameters(BaseModel):
    """Fitted Platt scaling parameters: ``sigmoid(slope * logit(s) + intercept)``."""

    method: Literal["platt"] = "platt"
    slope: float = Field(gt=0.0)
    intercept: float


class TemperatureParameters(BaseModel):
    """Fitted temperature scaling parameter: ``sigmoid(logit(s) / temperature)``."""

    method: Literal["temperature"] = "temperature"
    temperature: float = Field(gt=0.0)


class IsotonicParameters(BaseModel):
    """Monotonic piecewise-linear knots produced by PAVA isotonic regression."""

    method: Literal["isotonic"] = "isotonic"
    x_thresholds: list[float] = Field(min_length=1)
    y_values: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_monotonic_knots(self) -> IsotonicParameters:
        if len(self.x_thresholds) != len(self.y_values):
            raise ValueError("x_thresholds and y_values must have equal length")
        for idx in range(1, len(self.x_thresholds)):
            if self.x_thresholds[idx] < self.x_thresholds[idx - 1]:
                raise ValueError("x_thresholds must be non-decreasing")
            if self.y_values[idx] < self.y_values[idx - 1]:
                raise ValueError("y_values must be non-decreasing")
        return self


CalibrationParameters = PlattParameters | TemperatureParameters | IsotonicParameters


class ThresholdSelectionResult(BaseModel):
    """Result of selecting a decision threshold strictly on validation data."""

    decision_threshold: float = Field(ge=0.0, le=1.0)
    threshold_selected_on: Literal["validation_only"] = "validation_only"
    objective: ThresholdObjective
    objective_value: float
    max_fpr: float | None = Field(default=None, ge=0.0, le=1.0)
    metrics: BinaryChangeMetrics
    candidates_evaluated: int = Field(ge=1)
    sample_count: int = Field(ge=1)


class CalibrationResult(BaseModel):
    """Fitted validation-only calibration result or explicit uncalibrated fallback."""

    score_type: Literal["raw_change_score", "calibrated_probability"]
    confidence_available: bool
    calibration_method: CalibrationMethod
    calibration_fitted_on: Literal["none", "validation_only"]
    requested_method: CalibrationMethod
    fallback_used: bool
    fallback_reason: str | None = None
    parameters: CalibrationParameters | None = None
    raw_metrics: CalibrationMetrics | None = None
    calibrated_metrics: CalibrationMetrics | None = None
    brier_improvement: float | None = None
    log_loss_improvement: float | None = None
    ece_improvement: float | None = None
    sample_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_guardrails(self) -> CalibrationResult:
        if self.confidence_available:
            if self.score_type != "calibrated_probability":
                raise ValueError(
                    "confidence_available=True requires score_type='calibrated_probability'"
                )
            if self.calibration_method == "none":
                raise ValueError("confidence_available=True requires a calibration method")
            if self.calibration_fitted_on != "validation_only":
                raise ValueError(
                    "Calibrated confidence must be fitted on validation_only data"
                )
            if self.parameters is None or self.fallback_used:
                raise ValueError(
                    "Calibrated result must include fitted parameters and fallback_used=False"
                )
        else:
            if self.score_type != "raw_change_score":
                raise ValueError(
                    "Uncalibrated fallback must report score_type='raw_change_score'"
                )
            if self.calibration_method != "none" or self.calibration_fitted_on != "none":
                raise ValueError(
                    "Uncalibrated fallback must set calibration_method='none' and "
                    "calibration_fitted_on='none'"
                )
            if not self.fallback_reason or not self.fallback_reason.strip():
                raise ValueError("Uncalibrated fallback requires a non-empty fallback_reason")
        return self


class ValidationCalibrationReport(BaseModel):
    """Combined Phase 3 Task 1 output ready for ML config and downstream handoff."""

    split_used: Literal["val"] = "val"
    threshold_on_calibrated: bool
    calibration: CalibrationResult
    threshold: ThresholdSelectionResult

    def to_ml_calibration_config(self) -> ThresholdAndCalibrationConfig:
        """Convert this report into the shared ``ThresholdAndCalibrationConfig``."""
        return ThresholdAndCalibrationConfig(
            score_type=self.calibration.score_type,
            decision_threshold=self.threshold.decision_threshold,
            threshold_selected_on=self.threshold.threshold_selected_on,
            calibration_method=self.calibration.calibration_method,
            calibration_fitted_on=self.calibration.calibration_fitted_on,
            confidence_available=self.calibration.confidence_available,
        )


def _ensure_validation_split(split: str, operation: str) -> None:
    if split != "val":
        raise ValueError(
            f"{operation} must use validation data only (split='val'), got {split!r}"
        )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return low if value < low else (high if value > high else value)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def _logit(prob: float, eps: float = _PROB_EPS) -> float:
    p = _clamp(prob, eps, 1.0 - eps)
    return math.log(p / (1.0 - p))


def _validate_and_filter_pairs(
    scores: Sequence[float],
    targets: Sequence[bool | int],
    valid_mask: Sequence[bool] | None = None,
) -> tuple[list[float], list[int]]:
    if len(scores) != len(targets):
        raise ValueError(
            f"scores and targets must have equal length, got {len(scores)} and {len(targets)}"
        )
    if valid_mask is not None and len(valid_mask) != len(scores):
        raise ValueError(
            f"valid_mask must match scores length {len(scores)}, got {len(valid_mask)}"
        )

    filtered_scores: list[float] = []
    filtered_targets: list[int] = []
    for idx, (raw_score, raw_target) in enumerate(zip(scores, targets)):
        if valid_mask is not None and not valid_mask[idx]:
            continue
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score encountered at index {idx}: {raw_score!r}")
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"Score at index {idx} must be in [0.0, 1.0], got {score}")
        if isinstance(raw_target, bool):
            label = 1 if raw_target else 0
        elif raw_target in (0, 1):
            label = int(raw_target)
        else:
            raise ValueError(
                f"Target at index {idx} must be binary (bool, 0, or 1), got {raw_target!r}"
            )
        filtered_scores.append(score)
        filtered_targets.append(label)
    return filtered_scores, filtered_targets


def flatten_score_and_target_grids(
    score_map: Sequence[Sequence[float]],
    target_mask: Sequence[Sequence[bool | int]],
    valid_mask: Sequence[Sequence[bool]] | None = None,
) -> tuple[list[float], list[int]]:
    """Flatten aligned 2D score/target grids into 1D vectors, excluding invalid pixels."""
    if not score_map or not target_mask:
        raise ValueError("score_map and target_mask must not be empty")
    height = len(score_map)
    width = len(score_map[0])
    if width == 0 or len(target_mask) != height:
        raise ValueError("score_map and target_mask must share non-empty dimensions")
    if valid_mask is not None and len(valid_mask) != height:
        raise ValueError("valid_mask row count must match score_map height")

    flat_scores: list[float] = []
    flat_targets: list[int] = []
    for row_idx in range(height):
        s_row = score_map[row_idx]
        t_row = target_mask[row_idx]
        v_row = None if valid_mask is None else valid_mask[row_idx]
        if len(s_row) != width or len(t_row) != width:
            raise ValueError(f"Row {row_idx} width mismatch against expected width {width}")
        if v_row is not None and len(v_row) != width:
            raise ValueError(f"valid_mask row {row_idx} width mismatch against {width}")
        s_part, t_part = _validate_and_filter_pairs(s_row, t_row, v_row)
        flat_scores.extend(s_part)
        flat_targets.extend(t_part)
    return flat_scores, flat_targets


def compute_calibration_metrics(
    scores: Sequence[float],
    targets: Sequence[bool | int],
    *,
    n_bins: int = 10,
    valid_mask: Sequence[bool] | None = None,
) -> CalibrationMetrics:
    """Compute Brier score, log-loss, ECE, and reliability bins on binary targets."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    probs, labels = _validate_and_filter_pairs(scores, targets, valid_mask)
    count = len(probs)
    if count == 0:
        raise ValueError("Cannot compute calibration metrics on zero valid samples")

    brier_sum = 0.0
    loss_sum = 0.0
    pos_count = 0
    bin_counts = [0] * n_bins
    bin_pred_sum = [0.0] * n_bins
    bin_pos_sum = [0] * n_bins

    for prob, label in zip(probs, labels):
        diff = prob - label
        brier_sum += diff * diff
        clipped = _clamp(prob, _LOG_LOSS_EPS, 1.0 - _LOG_LOSS_EPS)
        loss_sum -= label * math.log(clipped) + (1 - label) * math.log(1.0 - clipped)
        pos_count += label

        bin_idx = min(n_bins - 1, int(prob * n_bins))
        bin_counts[bin_idx] += 1
        bin_pred_sum[bin_idx] += prob
        bin_pos_sum[bin_idx] += label

    ece = 0.0
    bins: list[ReliabilityBin] = []
    for idx in range(n_bins):
        lower = round(idx / n_bins, 6)
        upper = round((idx + 1) / n_bins, 6)
        b_count = bin_counts[idx]
        if b_count == 0:
            bins.append(
                ReliabilityBin(
                    bin_lower=lower,
                    bin_upper=upper,
                    count=0,
                    mean_predicted=None,
                    empirical_positive_rate=None,
                )
            )
            continue
        mean_pred = bin_pred_sum[idx] / b_count
        emp_rate = bin_pos_sum[idx] / b_count
        ece += (b_count / count) * abs(mean_pred - emp_rate)
        bins.append(
            ReliabilityBin(
                bin_lower=lower,
                bin_upper=upper,
                count=b_count,
                mean_predicted=round(_clamp(mean_pred), 6),
                empirical_positive_rate=round(_clamp(emp_rate), 6),
            )
        )

    return CalibrationMetrics(
        sample_count=count,
        positive_count=pos_count,
        negative_count=count - pos_count,
        brier_score=round(brier_sum / count, 6),
        log_loss=round(loss_sum / count, 6),
        ece=round(_clamp(ece), 6),
        n_bins=n_bins,
        reliability_bins=bins,
    )


def _objective_value(metrics: BinaryChangeMetrics, objective: ThresholdObjective) -> float:
    if objective == "f1":
        return metrics.f1
    if objective == "iou":
        return metrics.iou
    return round(metrics.recall - metrics.false_positive_rate, 6)


def select_validation_threshold(
    scores: Sequence[float],
    targets: Sequence[bool | int],
    *,
    split: SplitLabel = "val",
    objective: ThresholdObjective = "f1",
    candidate_thresholds: Sequence[float] | None = None,
    max_fpr: float | None = None,
    valid_mask: Sequence[bool] | None = None,
) -> ThresholdSelectionResult:
    """Select an optimal decision threshold strictly on validation data.

    Tie-breaking is deterministic: maximize ``objective``, then IoU, then
    minimize false-positive rate, then prefer the threshold closest to ``0.5``
    (breaking exact midpoint ties in favor of the higher threshold).
    """
    _ensure_validation_split(split, "Threshold selection")
    if max_fpr is not None and not (0.0 <= max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in [0.0, 1.0], got {max_fpr}")

    probs, labels = _validate_and_filter_pairs(scores, targets, valid_mask)
    if not probs:
        raise ValueError("Cannot select threshold on zero valid validation samples")

    candidates = (
        [round(step / 100.0, 2) for step in range(101)]
        if candidate_thresholds is None
        else list(candidate_thresholds)
    )
    if not candidates:
        raise ValueError("candidate_thresholds must not be empty")
    for thresh in candidates:
        if not math.isfinite(thresh) or not (0.0 <= thresh <= 1.0):
            raise ValueError(
                f"Candidate threshold must be finite and in [0.0, 1.0], got {thresh!r}"
            )

    best_rank: tuple[float, float, float, float, float] | None = None
    best_threshold: float | None = None
    best_metrics: BinaryChangeMetrics | None = None
    best_objective = 0.0

    for thresh in candidates:
        tp = fp = tn = fn = 0
        for prob, label in zip(probs, labels):
            pred = prob >= thresh
            if pred and label == 1:
                tp += 1
            elif pred and label == 0:
                fp += 1
            elif not pred and label == 1:
                fn += 1
            else:
                tn += 1
        metrics = metrics_from_counts(tp, fp, tn, fn)
        if max_fpr is not None and metrics.false_positive_rate > max_fpr:
            continue

        obj_val = _objective_value(metrics, objective)
        rank = (
            obj_val,
            metrics.iou,
            -metrics.false_positive_rate,
            -abs(thresh - 0.5),
            thresh,
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_threshold = round(float(thresh), 6)
            best_metrics = metrics
            best_objective = obj_val

    if best_threshold is None or best_metrics is None:
        raise ValueError(
            f"No candidate threshold satisfied max_fpr={max_fpr!r} on validation data"
        )

    return ThresholdSelectionResult(
        decision_threshold=best_threshold,
        threshold_selected_on="validation_only",
        objective=objective,
        objective_value=round(best_objective, 6),
        max_fpr=max_fpr,
        metrics=best_metrics,
        candidates_evaluated=len(candidates),
        sample_count=len(probs),
    )


def _platt_loss(
    logits: Sequence[float],
    smooth_targets: Sequence[float],
    slope: float,
    intercept: float,
    l2_reg: float,
) -> float:
    total = 0.0
    for x, t in zip(logits, smooth_targets):
        z = (slope * x) + intercept
        if z >= 0.0:
            softplus = z + math.log1p(math.exp(-z))
        else:
            softplus = math.log1p(math.exp(z))
        total += softplus - (t * z)
    return total + (0.5 * l2_reg * (slope - 1.0) * (slope - 1.0))


def _fit_platt_parameters(
    scores: Sequence[float],
    targets: Sequence[int],
    *,
    max_iter: int = 50,
    l2_reg: float = 1e-3,
) -> PlattParameters:
    logits = [_logit(s) for s in scores]
    pos = sum(targets)
    neg = len(targets) - pos
    hi_target = (pos + 1.0) / (pos + 2.0)
    lo_target = 1.0 / (neg + 2.0)
    smooth_targets = [hi_target if y == 1 else lo_target for y in targets]

    slope = 1.0
    intercept = 0.0
    current_loss = _platt_loss(logits, smooth_targets, slope, intercept, l2_reg)

    for _ in range(max_iter):
        g_a = l2_reg * (slope - 1.0)
        g_b = 0.0
        h_aa = l2_reg
        h_ab = 0.0
        h_bb = 1e-6

        for x, t in zip(logits, smooth_targets):
            q = _sigmoid((slope * x) + intercept)
            diff = q - t
            w = max(q * (1.0 - q), 1e-9)
            g_a += diff * x
            g_b += diff
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w

        det = (h_aa * h_bb) - (h_ab * h_ab)
        if abs(det) < 1e-12:
            break

        step_a = ((h_bb * g_a) - (h_ab * g_b)) / det
        step_b = ((-h_ab * g_a) + (h_aa * g_b)) / det
        if max(abs(step_a), abs(step_b)) < 1e-7:
            break

        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            cand_a = slope - (alpha * step_a)
            cand_b = intercept - (alpha * step_b)
            cand_loss = _platt_loss(logits, smooth_targets, cand_a, cand_b, l2_reg)
            if math.isfinite(cand_loss) and cand_loss < current_loss:
                slope = cand_a
                intercept = cand_b
                current_loss = cand_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    if not math.isfinite(slope) or not math.isfinite(intercept):
        raise ValueError("Platt scaling produced non-finite parameters")
    if slope <= 0.0:
        raise ValueError(
            f"Platt scaling fitted non-positive slope ({slope:.6f}); raw scores are not monotonically aligned"
        )
    return PlattParameters(slope=round(slope, 8), intercept=round(intercept, 8))


def _fit_temperature_parameters(
    scores: Sequence[float],
    targets: Sequence[int],
    *,
    log_temp_bounds: tuple[float, float] = (-3.0, 3.0),
    max_iter: int = 60,
) -> TemperatureParameters:
    logits = [_logit(s) for s in scores]

    def nll(log_temp: float) -> float:
        inv_t = math.exp(-log_temp)
        total = 0.0
        for x, y in zip(logits, targets):
            z = x * inv_t
            if z >= 0.0:
                softplus = z + math.log1p(math.exp(-z))
            else:
                softplus = math.log1p(math.exp(z))
            total += softplus - (y * z)
        return total

    low, high = log_temp_bounds
    c = high - _GOLDEN_RATIO_INV * (high - low)
    d = low + _GOLDEN_RATIO_INV * (high - low)
    fc = nll(c)
    fd = nll(d)

    for _ in range(max_iter):
        if fc < fd:
            high = d
            d = c
            fd = fc
            c = high - _GOLDEN_RATIO_INV * (high - low)
            fc = nll(c)
        else:
            low = c
            c = d
            fc = fd
            d = low + _GOLDEN_RATIO_INV * (high - low)
            fd = nll(d)

    best_log_t = 0.5 * (low + high)
    if nll(0.0) <= nll(best_log_t):
        best_log_t = 0.0
    temp = math.exp(best_log_t)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("Temperature scaling produced an invalid temperature")
    return TemperatureParameters(temperature=round(temp, 8))


def _fit_isotonic_parameters(
    scores: Sequence[float],
    targets: Sequence[int],
) -> IsotonicParameters:
    pairs = sorted(zip(scores, targets), key=lambda item: item[0])
    # Pool ties first: [x_min, x_max, sum_y, count]
    blocks: list[list[float]] = []
    for score, label in pairs:
        if blocks and score == blocks[-1][1]:
            blocks[-1][2] += float(label)
            blocks[-1][3] += 1.0
        else:
            blocks.append([score, score, float(label), 1.0])

        # Pool Adjacent Violators for non-decreasing probability
        while len(blocks) >= 2:
            prev_mean = blocks[-2][2] / blocks[-2][3]
            curr_mean = blocks[-1][2] / blocks[-1][3]
            if prev_mean <= curr_mean:
                break
            merged = [
                blocks[-2][0],
                blocks[-1][1],
                blocks[-2][2] + blocks[-1][2],
                blocks[-2][3] + blocks[-1][3],
            ]
            blocks.pop()
            blocks[-1] = merged

    x_thresholds = [round(0.5 * (b[0] + b[1]), 8) for b in blocks]
    y_values = [round(_clamp(b[2] / b[3]), 8) for b in blocks]
    return IsotonicParameters(x_thresholds=x_thresholds, y_values=y_values)


def _eval_parameters(score: float, params: CalibrationParameters) -> float:
    clamped = _clamp(score)
    if isinstance(params, PlattParameters):
        return _clamp(_sigmoid((params.slope * _logit(clamped)) + params.intercept))
    if isinstance(params, TemperatureParameters):
        return _clamp(_sigmoid(_logit(clamped) / params.temperature))

    xs = params.x_thresholds
    ys = params.y_values
    if clamped <= xs[0]:
        return ys[0]
    if clamped >= xs[-1]:
        return ys[-1]
    idx = bisect.bisect_right(xs, clamped)
    x0, x1 = xs[idx - 1], xs[idx]
    y0, y1 = ys[idx - 1], ys[idx]
    if x1 == x0:
        return y1
    ratio = (clamped - x0) / (x1 - x0)
    return _clamp(y0 + ratio * (y1 - y0))


def _uncalibrated_fallback(
    *,
    requested_method: CalibrationMethod,
    reason: str,
    sample_count: int,
    raw_metrics: CalibrationMetrics | None,
) -> CalibrationResult:
    return CalibrationResult(
        score_type="raw_change_score",
        confidence_available=False,
        calibration_method="none",
        calibration_fitted_on="none",
        requested_method=requested_method,
        fallback_used=True,
        fallback_reason=reason,
        parameters=None,
        raw_metrics=raw_metrics,
        calibrated_metrics=None,
        brier_improvement=None,
        log_loss_improvement=None,
        ece_improvement=None,
        sample_count=sample_count,
    )


def fit_probability_calibration(
    scores: Sequence[float],
    targets: Sequence[bool | int],
    *,
    split: SplitLabel = "val",
    method: CalibrationMethod = "platt",
    min_samples: int = 20,
    n_bins: int = 10,
    require_improvement: bool = True,
    min_improvement: float = 1e-5,
    allow_fallback: bool = True,
    valid_mask: Sequence[bool] | None = None,
) -> CalibrationResult:
    """Fit probability calibration strictly on validation data or fall back safely."""
    _ensure_validation_split(split, "Calibration fitting")
    if min_samples < 2:
        raise ValueError(f"min_samples must be >= 2, got {min_samples}")
    if min_improvement < 0.0:
        raise ValueError(f"min_improvement must be >= 0.0, got {min_improvement}")

    probs, labels = _validate_and_filter_pairs(scores, targets, valid_mask)
    raw_metrics = (
        compute_calibration_metrics(probs, labels, n_bins=n_bins) if probs else None
    )

    def _fail_or_fallback(reason: str) -> CalibrationResult:
        if allow_fallback:
            return _uncalibrated_fallback(
                requested_method=method,
                reason=reason,
                sample_count=len(probs),
                raw_metrics=raw_metrics,
            )
        raise ValueError(reason)

    if method == "none":
        return _uncalibrated_fallback(
            requested_method="none",
            reason="Calibration disabled (method='none'); reporting raw change score only.",
            sample_count=len(probs),
            raw_metrics=raw_metrics,
        )

    if len(probs) < min_samples:
        return _fail_or_fallback(
            f"Insufficient validation samples ({len(probs)} < {min_samples}); "
            "using raw change score fallback."
        )

    pos_count = sum(labels)
    neg_count = len(labels) - pos_count
    if pos_count == 0 or neg_count == 0:
        return _fail_or_fallback(
            "Validation split contains only a single class; "
            "cannot fit probability calibration."
        )

    try:
        if method == "platt":
            params: CalibrationParameters = _fit_platt_parameters(probs, labels)
        elif method == "temperature":
            params = _fit_temperature_parameters(probs, labels)
        else:
            params = _fit_isotonic_parameters(probs, labels)
    except ValueError as exc:
        return _fail_or_fallback(f"{exc}; using raw change score fallback.")

    cal_scores = [_eval_parameters(s, params) for s in probs]
    cal_metrics = compute_calibration_metrics(cal_scores, labels, n_bins=n_bins)
    assert raw_metrics is not None

    brier_delta = round(raw_metrics.brier_score - cal_metrics.brier_score, 6)
    loss_delta = round(raw_metrics.log_loss - cal_metrics.log_loss, 6)
    ece_delta = round(raw_metrics.ece - cal_metrics.ece, 6)

    if require_improvement:
        meaningful_gain = (
            brier_delta > min_improvement or loss_delta > min_improvement
        )
        degraded = brier_delta < -1e-4 or loss_delta < -1e-3
        if not meaningful_gain or degraded:
            return _fail_or_fallback(
                f"Fitted '{method}' calibration did not improve validation fit "
                f"(brier_delta={brier_delta:+.6f}, log_loss_delta={loss_delta:+.6f}); "
                "using raw change score fallback."
            )

    return CalibrationResult(
        score_type="calibrated_probability",
        confidence_available=True,
        calibration_method=method,
        calibration_fitted_on="validation_only",
        requested_method=method,
        fallback_used=False,
        fallback_reason=None,
        parameters=params,
        raw_metrics=raw_metrics,
        calibrated_metrics=cal_metrics,
        brier_improvement=brier_delta,
        log_loss_improvement=loss_delta,
        ece_improvement=ece_delta,
        sample_count=len(probs),
    )


def apply_calibration(
    scores: Sequence[float],
    calibration: CalibrationResult,
) -> list[float]:
    """Apply a fitted calibrator to raw scores, or return clamped raw scores on fallback."""
    if not calibration.confidence_available or calibration.parameters is None:
        return [round(_clamp(float(s)), 6) for s in scores]
    params = calibration.parameters
    return [round(_eval_parameters(float(s), params), 6) for s in scores]


def apply_calibration_grid(
    score_map: Sequence[Sequence[float]],
    calibration: CalibrationResult,
    *,
    valid_mask: Sequence[Sequence[bool]] | None = None,
) -> list[list[float]]:
    """Apply a fitted calibrator to a 2D score map, leaving invalid pixels unchanged."""
    if not score_map:
        raise ValueError("score_map must not be empty")
    height = len(score_map)
    width = len(score_map[0])
    if valid_mask is not None and len(valid_mask) != height:
        raise ValueError("valid_mask row count must match score_map height")

    output: list[list[float]] = []
    use_cal = calibration.confidence_available and calibration.parameters is not None
    params = calibration.parameters

    for row_idx in range(height):
        row = score_map[row_idx]
        if len(row) != width:
            raise ValueError(f"Row {row_idx} width mismatch against expected width {width}")
        v_row = None if valid_mask is None else valid_mask[row_idx]
        if v_row is not None and len(v_row) != width:
            raise ValueError(f"valid_mask row {row_idx} width mismatch against {width}")
        out_row: list[float] = []
        for col_idx, raw_val in enumerate(row):
            clamped = _clamp(float(raw_val))
            is_valid = True if v_row is None else bool(v_row[col_idx])
            if use_cal and params is not None and is_valid:
                out_row.append(round(_eval_parameters(clamped, params), 6))
            else:
                out_row.append(round(clamped, 6))
        output.append(out_row)
    return output


def run_validation_calibration_pipeline(
    val_scores: Sequence[float],
    val_targets: Sequence[bool | int],
    *,
    split: SplitLabel = "val",
    calibration_method: CalibrationMethod = "platt",
    threshold_objective: ThresholdObjective = "f1",
    candidate_thresholds: Sequence[float] | None = None,
    max_fpr: float | None = None,
    min_samples: int = 20,
    n_bins: int = 10,
    require_improvement: bool = True,
    min_improvement: float = 1e-5,
    allow_fallback: bool = True,
    threshold_on_calibrated: bool = True,
    valid_mask: Sequence[bool] | None = None,
) -> ValidationCalibrationReport:
    """Fit calibration (or fallback) and select a validation-only threshold."""
    _ensure_validation_split(split, "Validation calibration pipeline")
    cal_result = fit_probability_calibration(
        val_scores,
        val_targets,
        split=split,
        method=calibration_method,
        min_samples=min_samples,
        n_bins=n_bins,
        require_improvement=require_improvement,
        min_improvement=min_improvement,
        allow_fallback=allow_fallback,
        valid_mask=valid_mask,
    )

    use_calibrated = threshold_on_calibrated and cal_result.confidence_available
    if use_calibrated:
        filtered_scores, filtered_targets = _validate_and_filter_pairs(
            val_scores, val_targets, valid_mask
        )
        threshold_scores = apply_calibration(filtered_scores, cal_result)
        threshold_targets: Sequence[bool | int] = filtered_targets
        threshold_mask: Sequence[bool] | None = None
    else:
        threshold_scores = list(val_scores)
        threshold_targets = val_targets
        threshold_mask = valid_mask

    threshold_result = select_validation_threshold(
        threshold_scores,
        threshold_targets,
        split=split,
        objective=threshold_objective,
        candidate_thresholds=candidate_thresholds,
        max_fpr=max_fpr,
        valid_mask=threshold_mask,
    )

    return ValidationCalibrationReport(
        split_used="val",
        threshold_on_calibrated=use_calibrated,
        calibration=cal_result,
        threshold=threshold_result,
    )
