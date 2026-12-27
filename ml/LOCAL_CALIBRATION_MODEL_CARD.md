# Demeter - Forest Guard Local Calibration & Release-Gate Model Card

- **Model ID:** `siamese_unet_resnet34` (`siamese-unet-resnet34-1.0.0`)
- **Immutable Card SHA-256:** `6ce1d95a5f76deb36ad9e829065a97ae7089c9a21e0d71400b09a491780ed34f`
- **Provenance ID:** `prov-5c698ee7892b24e9`
- **Release Gate Passed:** `False`
- **Case Confidence Enabled:** `False`
- **Calibration Method / Fit Split:** `none` / `none`
- **Decision Threshold / Selection:** `0.17` / `baseline_heuristic`
- **RGB Fallback Preserved:** `True`

## 1. Release Gate Summary

Independent unseen-region/season test has not been executed on licensed local reference data; calibrated case confidence is disabled and RGB fallback is active.

| Gate Check | Status | Observed | Expected |
| --- | --- | --- | --- |
| `independent_test_required` | BLOCKED | samples=0, pixels=0 | samples>=2, pixels>=40 |
| `rgb_fallback_preserved` | PASS | rgb_fallback_enabled=True | rgb_fallback_enabled=True |

## 2. Uncertainty & Source Dates

- **Evaluated Samples:** 0 (valid pixels: 0, excluded pixels: 0)
- **Source Date Range:** 2023-07-12 to 2026-10-25 (4 distinct dates)
- **Mean Usable Fraction:** n/a (low-visibility < 70%: 0)
- **Missing Inputs:** `{"licensed_local_reference_labels": 1}`

## 3. Error Slices

No independent test error slices recorded; release gate blocked.

## 4. Fallback Policy & Guardrails

- **Non-Illegality Notice:** Change scores, calibrated probabilities, and RGB baselines indicate physical or spectral surface differences only; they never establish illegality, which requires independent external evidence.
- **Private Data & Weights:** Private field annotations, raw satellite scenes, and binary model weights are excluded from Git artifacts; only aggregate metrics, calibration parameters, and provenance digests are published.

| Trigger ID | Condition | Action | Queue State |
| --- | --- | --- | --- |
| `untested_region_or_season` | Target region or season lacks a passing independent held-out test. | Suppress calibrated probability; emit change_score_only with RGB fallback available. | `open_review` |
| `release_gate_failed` | Calibration or detection release gate failed or was not executed. | Disable case confidence globally; fall back to raw change score. | `open_review` |
| `low_usable_visibility` | Usable observation fraction < 0.70 or follow-up C missing. | Route case to needs_clearer_imagery and disable calibrated confidence. | `needs_clearer_imagery` |
| `missing_required_inputs_or_weights` | Primary model weights unavailable or required spectral/reference inputs missing. | Fall back to rgb_diff_baseline raw change score and log missing_inputs. | `open_review` |
| `empty_change_mask` | Predicted binary change mask is empty on clear imagery. | Never auto-dismiss; keep case in open_review because empty masks cannot rule out loss. | `open_review` |

## 5. Dataset Boundaries & Limitations

- Forest-Change (MIT) benchmarks cannot establish accuracy in Brazil.
- Sentinel-2 L2A (Copernicus 2023-2026) and GFW/PRODES references remain separate.
- Private field data and weights are kept out of Git.
- No field-verified Brazilian ground-truth labels are committed to the repository.
- Independent unseen-region/season validation must pass before enabling case confidence.
- Change scores, calibrated probabilities, and RGB baselines indicate physical or spectral surface differences only; they never establish illegality, which requires independent external evidence.
