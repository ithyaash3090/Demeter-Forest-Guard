# ML Demo Talking Points: Siamese U-Net vs. RGB Diff & Evaluation Caveats

This document summarizes the key technical talking points for **[P7-T2]** during the live 5-minute demo walkthrough and Q&A.

## 1. Why Compare Siamese U-Net Against RGB Differencing?

- **RGB differencing (`ml/rgb_diff.py`)** is a lightweight, deterministic baseline that flags pixel-level spectral/brightness changes between before/after RGB composites. It is fast and requires no learned weights, but it is sensitive to illumination shifts, seasonal phenology, and cloud/shadow artifacts.
- **Siamese U-Net (`ml/siamese_unet.py`)** uses a shared ResNet-34 encoder over paired before/after imagery to learn spatial-contextual change representations, reducing false positives from minor alignment or lighting differences.
- **Consistent contract (`ml/change_map_contract.py`)**: Both detectors emit the exact same change-map schema and grid dimensions, allowing downstream clustering (`ml/cluster_patches.py`) and triage scoring to consume either without pipeline changes.

## 2. Evaluation Discipline & Leakage Prevention

- **Zero-leakage group splits (`ml/dataset_loader.py`)**: The 25 linked image groups in the Forest-Change dataset are kept intact across train/validation/test splits so overlapping or temporally linked scenes never leak across evaluation boundaries.
- **Held-out metrics**: Model evaluation (`ml/evaluation.py`) reports IoU, precision, recall, F1, and false positive rate (FPR) strictly on the held-out test split, with CPU-vs-eval parity diagnostics (`scripts/verify_ml_pipeline.py`) verifying reproducible inference.

## 3. Calibration & Uncalibrated Score Guardrails

- **Probability calibration (`ml/calibration.py`, `ml/confidence.py`)**: Raw model logits are calibrated before being surfaced as confidence scores.
- **Guardrails**: Uncalibrated scores are explicitly blocked from being presented as calibrated probabilities, and threshold mismatches or edge cases are caught in unit tests.

## 4. Key Evaluation Caveats to State Clearly

- **No label extrapolation on expanded sites (`ml/site_consistency.py`)**: When running on additional Sentinel-2 sites beyond the labeled Forest-Change test split, we report Siamese U-Net vs. RGB-diff consistency rather than fabricating ground-truth accuracy metrics.
- **Scope & resolution limits (`ml/MODEL_CARD.md`, `ml/DATASET_PERMISSIONS.md`)**: Predictions are a triage aid for human-in-the-loop foresters, not autonomous enforcement; Sentinel-2 10 m resolution and cloud cover constrain minimum detectable clearing size.
- **Measured CPU runtime (`ml/CPU_BENCHMARK.md`)**: All latency and memory figures cited in the demo come from measured CPU-only benchmark runs rather than GPU estimates.
