# Brazil PRODES Geographic-Holdout Detector (Issue #157)

This track implements a dedicated Brazil forest-loss splitting, training, and
evaluation pipeline in [prodes_holdouts.py](prodes_holdouts.py) and
[prodes_pipeline.py](prodes_pipeline.py), plus the CLI entrypoint
[evaluate_prodes_holdouts.py](../scripts/evaluate_prodes_holdouts.py).

## 1. Separation from `v1` and `#143–#148`

- **Independent track (`brazil_prodes_holdout_v1`):** Kept strictly separate
  from the frozen `Forest-Change` v1 release ([forest_change_v1.json](forest_change_v1.json))
  and the `#143–#148` v2 benchmark experiments ([forest_change_v2.json](forest_change_v2.json)).
- **No API or UI promotion without external validation:** Scores produced here
  always report `score_type="raw_change_score"` and `confidence_available=False`.
- **No inference of illegality:** Pixel-level detections indicate forest-cover
  change candidates within baseline forest only and never establish illegality.

## 2. External PRODES Label Requirement & Missing Inputs

- **External labels required for real training:** Real training requires
  externally supplied **INPE PRODES Amazon** annual clearing masks (aligned to
  the Sentinel-2 grid) alongside attribution and reference epoch metadata, kept
  outside Git (under ignored `datasets/` or external storage).
- **What is currently bundled:** The 102 indexed Brazilian sites in
  [sites.json](../frontend/src/sites.json) and [additional.json](../frontend/src/additional.json)
  provide Sentinel-2 L2A acquisition metadata (`July 2023 / 2024 / 2025` for
  `BR001–BR100`, plus `2025–2026` scenes for `para_hotspot_xingu` and
  `tumucumaque_pa`), and local datasets provide Hansen GFC `treecover2000` /
  `lossyear` (cutoff **2024**). **Real INPE PRODES training labels are not
  bundled in Git or `setup_datasets.py`.**
- Attempting real training without external PRODES labels raises
  `ExternalProdesLabelsRequiredError` instead of fabricating labels from RGB
  previews or Hansen GFC alone.

## 3. Source Dates, Exclusions & Limitations

| Rule | Implementation | Limitation / Rationale |
| --- | --- | --- |
| **Baseline forest restriction** | `compute_prodes_eligible_masks` & [forest_baseline.py](../imagery/forest_baseline.py) | Restricts training loss (`MaskedBCEDiceLoss`) and metrics strictly to baseline forest (`treecover >= 30%`, excluding water `SCL=6` and non-forest). |
| **Prior-loss exclusion** | `hansen_lossyear < baseline_year` or `prodes_prior_clearing` | Excludes older clearings so the model is not trained or scored on historical disturbance. Hansen GFC cutoff is **2024**. |
| **Uncertain date exclusion** | `validate_sample_temporal_integrity` | Excludes any sample with `date_uncertain=True`, missing/malformed dates, or `frame_a_date >= frame_b_date`. |
| **No future features** | `feature_date <= target_cutoff_date` | Rejects predictors acquired after the target clearing cutoff (e.g., 2025/2026 frames when predicting 2024 clearing). |
| **Regions separated before sampling** | `split_prodes_regions` -> `sample_patches_within_split` | Groups samples by MGRS tile / spatial grid cell and splits whole regions into `train`/`val`/`test` **before** sampling patches or pixels, with optional cross-split `min_buffer_km` checks. |
| **Validation-only threshold** | `select_threshold_validation_only` | Selects decision thresholds (`f1` or `f1_area_balanced`) on `val` regions only; held-out `test` regions are scored once. |
| **Mandatory RGB fallback** | `score_rgb_baseline_sample` ([rgb_diff.py](rgb_diff.py)) | Preserves a dependency-light RGB baseline and automatic fallback if PyTorch or model weights are unavailable. |

## 4. Metrics Reported

Held-out evaluation reports pooled and per-region metrics strictly inside
eligible baseline forest:

- `precision`, `recall`, `f1`, `iou`, `false_positive_rate`
- `area_bias_pixels` (`predicted_positive - reference_positive`)
- `relative_area_bias` and `abs_relative_area_bias`
- `area_ratio` (`predicted_positive / reference_positive`)
- `predicted_area_ha`, `reference_area_ha`, `area_bias_ha` (left `None` whenever `pixel_size_m` is unknown or unreliable)
- Side-by-side comparison against the RGB visual baseline (`visual_baseline_metrics` and `delta_vs_visual_baseline`).

## 5. Reproducible Commands

Audit the 102-site Brazilian catalogue and verify region grouping and external-label status:

```sh
python -m scripts.evaluate_prodes_holdouts audit-catalogue
```

Run a reproducible synthetic smoke evaluation (explicitly tagged as synthetic fixtures) or RGB fallback run:

```sh
python -m scripts.evaluate_prodes_holdouts train-eval --allow-synthetic-smoke --epochs 2
python -m scripts.evaluate_prodes_holdouts train-eval --allow-synthetic-smoke --rgb-fallback
```

Run unit tests covering region isolation, temporal/future-feature exclusions, prior-loss masking, area bias, external-label enforcement, RGB fallback, and pipeline roundtrip:

```sh
python -m unittest tests/test_prodes_holdouts.py -v
```
