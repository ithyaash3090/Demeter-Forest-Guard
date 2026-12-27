"""Expanded-site Siamese U-Net vs. RGB-diff consistency analyzer.

Compares score distributions, binary/continuous agreement rates, and
``confidence_available`` flags across expanded monitoring sites while enforcing
non-extrapolation guardrails so unlabelled Brazilian sites never emit calibrated
accuracy claims.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence
import numpy as np


_BRAZIL_REGION_TOKENS = ("brazil", "brasil", "amazon", "cerrado", "parana", "mato_grosso")

NON_EXTRAPOLATION_DISCLAIMER = (
    "Non-extrapolation guardrail: Unlabelled Brazilian Sentinel-2 sites have no "
    "ground-truth labels; calibrated accuracy claims (IoU, precision, recall, F1, "
    "or accuracy) are strictly disallowed and Forest-Change benchmark accuracy "
    "cannot be extrapolated to these sites."
)


def is_brazilian_region(region: str) -> bool:
    """Return True if the region identifier refers to a Brazilian site."""
    normalized = region.strip().lower().replace("-", "_").replace(" ", "_")
    return any(token in normalized for token in _BRAZIL_REGION_TOKENS)


@dataclass(frozen=True)
class SiteConsistencyInput:
    """Input scores and metadata for a single expanded-site comparison."""

    site_id: str
    region: str
    has_ground_truth_labels: bool
    siamese_scores: np.ndarray
    rgb_diff_scores: np.ndarray
    siamese_confidence_available: bool = False
    rgb_diff_confidence_available: bool = False
    threshold: float = 0.5


@dataclass(frozen=True)
class ScoreDistributionStats:
    """Summary statistics for a model's change-score distribution."""

    mean: float
    std: float
    min: float
    p25: float
    median: float
    p75: float
    max: float
    positive_rate: float


@dataclass(frozen=True)
class AgreementMetrics:
    """Agreement and divergence metrics between Siamese U-Net and RGB-diff."""

    binary_agreement_rate: float
    positive_agreement_rate: float
    disagreement_rate: float
    mean_abs_score_diff: float
    pearson_correlation: float | None


@dataclass(frozen=True)
class SiteConsistencyReport:
    """Consistency analysis report for a single expanded site."""

    site_id: str
    region: str
    has_ground_truth_labels: bool
    is_brazilian_site: bool
    calibrated_accuracy_claim_allowed: bool
    calibrated_accuracy_status: str
    siamese_confidence_available: bool
    rgb_diff_confidence_available: bool
    threshold: float
    sample_count: int
    siamese_distribution: ScoreDistributionStats
    rgb_diff_distribution: ScoreDistributionStats
    agreement: AgreementMetrics
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ExpandedSiteConsistencySummary:
    """Aggregated consistency summary across all expanded sites."""

    site_count: int
    unlabelled_brazilian_site_count: int
    calibrated_accuracy_claims_emitted: int
    mean_binary_agreement_rate: float
    mean_abs_score_diff: float
    sites: tuple[SiteConsistencyReport, ...]
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-compatible dictionary."""
        return asdict(self)


def _validate_scores(name: str, arr: np.ndarray) -> np.ndarray:
    """Validate and flatten a score array."""
    scores = np.asarray(arr, dtype=np.float64)
    if scores.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{name} must contain only finite values.")
    return scores.ravel()


def _compute_distribution(scores: np.ndarray, threshold: float) -> ScoreDistributionStats:
    """Compute distribution summary statistics for a 1D score array."""
    return ScoreDistributionStats(
        mean=float(np.mean(scores)),
        std=float(np.std(scores)),
        min=float(np.min(scores)),
        p25=float(np.percentile(scores, 25)),
        median=float(np.percentile(scores, 50)),
        p75=float(np.percentile(scores, 75)),
        max=float(np.max(scores)),
        positive_rate=float(np.mean(scores >= threshold)),
    )


def _compute_agreement(
    siamese: np.ndarray,
    rgb_diff: np.ndarray,
    threshold: float,
) -> AgreementMetrics:
    """Compute binary and continuous agreement metrics between two score arrays."""
    s_pos = siamese >= threshold
    r_pos = rgb_diff >= threshold
    binary_agreement = float(np.mean(s_pos == r_pos))
    positive_agreement = float(np.mean(s_pos & r_pos))
    mean_abs_diff = float(np.mean(np.abs(siamese - rgb_diff)))

    if float(np.std(siamese)) == 0.0 or float(np.std(rgb_diff)) == 0.0:
        corr: float | None = None
    else:
        corr = float(np.corrcoef(siamese, rgb_diff)[0, 1])

    return AgreementMetrics(
        binary_agreement_rate=binary_agreement,
        positive_agreement_rate=positive_agreement,
        disagreement_rate=1.0 - binary_agreement,
        mean_abs_score_diff=mean_abs_diff,
        pearson_correlation=corr,
    )


def analyze_site_consistency(site_input: SiteConsistencyInput) -> SiteConsistencyReport:
    """Analyze Siamese U-Net vs. RGB-diff consistency for a single site.

    Enforces non-extrapolation guardrails: unlabelled sites (and specifically
    unlabelled Brazilian sites) never emit calibrated accuracy claims.
    """
    if not site_input.site_id.strip():
        raise ValueError("site_id must be a non-empty string.")
    if not (0.0 <= site_input.threshold <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0.")

    siamese = _validate_scores("siamese_scores", site_input.siamese_scores)
    rgb_diff = _validate_scores("rgb_diff_scores", site_input.rgb_diff_scores)
    if siamese.shape != rgb_diff.shape:
        raise ValueError(
            f"Score shape mismatch for site {site_input.site_id}: "
            f"{siamese.shape} vs {rgb_diff.shape}."
        )

    brazilian = is_brazilian_region(site_input.region)
    if not site_input.has_ground_truth_labels:
        claim_allowed = False
        status = (
            "disallowed_unlabelled_brazilian_site"
            if brazilian
            else "disallowed_unlabelled_site"
        )
    else:
        claim_allowed = True
        status = "allowed_labelled_site"

    return SiteConsistencyReport(
        site_id=site_input.site_id,
        region=site_input.region,
        has_ground_truth_labels=site_input.has_ground_truth_labels,
        is_brazilian_site=brazilian,
        calibrated_accuracy_claim_allowed=claim_allowed,
        calibrated_accuracy_status=status,
        siamese_confidence_available=bool(site_input.siamese_confidence_available),
        rgb_diff_confidence_available=bool(site_input.rgb_diff_confidence_available),
        threshold=float(site_input.threshold),
        sample_count=int(siamese.size),
        siamese_distribution=_compute_distribution(siamese, site_input.threshold),
        rgb_diff_distribution=_compute_distribution(rgb_diff, site_input.threshold),
        agreement=_compute_agreement(siamese, rgb_diff, site_input.threshold),
        disclaimer=NON_EXTRAPOLATION_DISCLAIMER,
    )


def analyze_expanded_sites(
    site_inputs: Sequence[SiteConsistencyInput],
) -> ExpandedSiteConsistencySummary:
    """Analyze consistency across a sequence of expanded monitoring sites."""
    if not site_inputs:
        raise ValueError("site_inputs must not be empty.")

    reports = tuple(analyze_site_consistency(item) for item in site_inputs)
    unlabelled_brazilian = sum(
        1 for r in reports if r.is_brazilian_site and not r.has_ground_truth_labels
    )
    mean_agreement = float(np.mean([r.agreement.binary_agreement_rate for r in reports]))
    mean_abs_diff = float(np.mean([r.agreement.mean_abs_score_diff for r in reports]))

    return ExpandedSiteConsistencySummary(
        site_count=len(reports),
        unlabelled_brazilian_site_count=unlabelled_brazilian,
        calibrated_accuracy_claims_emitted=0,
        mean_binary_agreement_rate=mean_agreement,
        mean_abs_score_diff=mean_abs_diff,
        sites=reports,
        disclaimer=NON_EXTRAPOLATION_DISCLAIMER,
    )


def format_consistency_markdown(summary: ExpandedSiteConsistencySummary) -> str:
    """Format an expanded-site consistency summary as a Markdown report."""
    lines = [
        "### Expanded-Site Consistency Report (Siamese U-Net vs. RGB-diff)",
        "",
        f"- **Sites analyzed:** {summary.site_count}",
        f"- **Unlabelled Brazilian sites:** {summary.unlabelled_brazilian_site_count}",
        f"- **Mean binary agreement:** {summary.mean_binary_agreement_rate:.4f}",
        f"- **Mean |score diff|:** {summary.mean_abs_score_diff:.4f}",
        "",
        "| Site | Region | Labels | Siamese Conf | RGB-diff Conf | Agreement | Mean |Diff| | Accuracy Claim |",
        "| --- | --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for site in summary.sites:
        lines.append(
            f"| `{site.site_id}` | `{site.region}` | "
            f"{'Yes' if site.has_ground_truth_labels else 'No'} | "
            f"{'Yes' if site.siamese_confidence_available else 'No'} | "
            f"{'Yes' if site.rgb_diff_confidence_available else 'No'} | "
            f"{site.agreement.binary_agreement_rate:.4f} | "
            f"{site.agreement.mean_abs_score_diff:.4f} | "
            f"`{site.calibrated_accuracy_status}` |"
        )
    lines.extend(["", f"> {summary.disclaimer}"])
    return "\n".join(lines)
