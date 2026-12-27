# Blinded Forest-Specificity Validation & Small-Clearing Audit (`#158`)

This document describes the schema, adjudication workflow, external licensed reference controls, and `#148` small-clearing audit hooks implemented in [blinded_validation.py](blinded_validation.py) and tested in [test_blinded_validation.py](../tests/test_blinded_validation.py).

See also [DATASET_PERMISSIONS.md](DATASET_PERMISSIONS.md), [MODEL_CARD.md](MODEL_CARD.md), [patch_recall.py](patch_recall.py), and [rgb_diff.py](rgb_diff.py).

## 1. External Licensed Reference Input Contract

`ExternalReferenceInput` records metadata for external licensed validation inputs (such as licensed very-high-resolution optical imagery, MapBiomas/PRODES cross-references, or partner field plots) without storing private datasets or model weights in Git:

| Field | Requirement | Guardrail |
| --- | --- | --- |
| `reference_id`, `source_provider`, `license_name`, `license_reference`, `attribution` | Non-blank provenance and license citation | Rejects missing attribution or blank license metadata |
| `permitted_for_validation` | Must be `True` | Blocks unpermitted reference inputs from entering adjudication |
| `private_data_excluded_from_git` | Must be `True` | Ensures private imagery, plot polygons, and weights remain outside Git |
| `source_dates`, `acquisition_window_start`, `acquisition_window_end` | Non-empty sorted dates within declared acquisition window | Preserves temporal comparability with Sentinel-2 A/B/C dates |
| `archive_sha256` | Optional 64-character lowercase hex digest | Verifies local archive integrity without committing raw files |
| `missing_inputs`, `limitations` | Explicit lists of missing dates, bands, plots, or spatial scale gaps | Defaults to explicit scale-difference notice if no custom limitation is supplied |
| `no_illegality_inference` | Fixed `True` | Rejects legal or illegality claims in metadata and notes |

## 2. Blinded Second-Review Protocol

`build_blinded_review_packet` prepares each case for independent second review while isolating primary outputs:

- **Stripped fields:** `primary_prediction`, `primary_reviewer_verdict`, `model_scores`, `priority_rank`, and `legal_conclusion` are removed before creating `BlindedReviewPacket`.
- **Opaque token:** `make_blinded_token(case_id, review_round, salt=...)` generates a deterministic `bv-<16hex>` identifier, keeping internal site IDs and rank positions out of the second-reviewer view while preserving a separate `BlindedProtocolMapping` for adjudication.
- **Reviewer separation:** `BlindedReviewPair` requires `primary.role == "primary"`, `second.role == "blinded_second"`, `second.blinded_to_primary is True`, and distinct `reviewer_id` values.
- **RGB fallback preservation:** Packets always set `rgb_fallback_available: True` and interpretations track `rgb_fallback_reviewed`.

## 3. Crop, Burn, Regrowth & Low-Cloud Adjudication Tracker

`AdjudicationTracker` requires coverage reporting across the four specificity strata (`REQUIRED_SPECIFICITY_STRATA`):

1. `seasonal_crop` — phenological or harvest changes that mimic canopy loss in optical RGB.
2. `burn` — fire scars where scorched vegetation can trigger false-positive clearing masks.
3. `regrowth` — secondary succession and fluctuating herbaceous/shrub cover.
4. `low_cloud_visibility` — cloud, haze, or shadow reducing usable follow-up visibility below `70%` (`0.70`).

### Adjudication & Uncertainty Rules

- **Agreement:** When primary and blinded second reviewers assign the same `interpretation_label` without `uncertain` or `low_cloud_visibility` triggers, `auto_adjudicate_agreed_or_hold` records `agreed_without_adjudication`.
- **Disagreement:** Differing labels require an explicit `AdjudicationRecord` with `resolved_by_adjudication` (by an independent `adjudicator_id` distinct from both reviewers) or `unresolved_uncertain`.
- **Uncertain & low-cloud holds:** Any interpretation marked `uncertain`, labeled `"uncertain"`, or flagged with `visibility_ok=False` requires a non-blank `uncertainty_reason`. Cases with `low_cloud_visibility` or `< 70%` usable coverage cannot be resolved as `"forest_loss"` or `"no_change"` and retain `held_low_cloud_visibility` or `unresolved_uncertain` status.
- **Inter-rater reliability:** `compute_cohens_kappa` reports unweighted Cohen's $\kappa$ alongside raw agreement rate and a primary-vs-second confusion matrix, returning `None` when empty or degenerate ($p_e = 1.0$).

## 4. Small-Clearing Audit Hooks Alongside `#148`

`AdjudicationTracker.audit_small_clearing` integrates directly with [patch_recall.py](patch_recall.py) (`patch_counts`, 8-connected components, `small < 500` pixels, `min_iou = 0.25`) to connect component-level detection behavior with blinded confounder strata:

- **Confirmed forest loss:** Tracks `small_detected`, `small_missed`, `small_clearing_recall`, `split_labels`, and `merged_predictions`.
- **Confounder strata (`seasonal_crop`, `burn`, `regrowth`):** Tracks `unmatched_predictions` (`confounder_unmatched_predictions` when zero true clearing components exist) to expose false-positive small patches on non-clearing land cover.
- **Mandatory RGB fallback comparison:** Accepts an optional `rgb_fallback_mask` (or precomputed RGB `#148` counts) and flags `rgb_fallback_differs_on_small_clearings` when primary and RGB fallback component counts diverge.
- **Uncalibrated score contract:** All reports enforce `confidence_available = False`, `score_type = "raw_change_score"`, `rgb_fallback_preserved = True`, and `inference_of_illegality = False`.

## 5. Reproducible Checks & CLI Usage

Run the blinded validation tests and `#148` patch-recall tests from the repository root:

```sh
python -m unittest tests.test_blinded_validation tests.test_patch_recall -v
```

To validate a JSON bundle of licensed references, blinded review pairs, adjudications, and precomputed `#148` patch counts from the command line:

```sh
python -m ml.blinded_validation path/to/bundle.json --output-json build/blinded_report.json --output-markdown build/blinded_report.md
```

Keep raw external reference imagery, field coordinates, and model weights outside Git.
