# Demeter - Forest Guard Model Card

This model card documents the machine-learning and baseline change-detection models in **Demeter - Forest Guard**, their CPU runtime benchmarks, dataset license boundaries, citations, scope limits, and AI assistance disclosure.

See also:
- [Local Calibration & Release-Gate Model Card](LOCAL_CALIBRATION_MODEL_CARD.md)
- [Dataset Permissions & Scope Audit](DATASET_PERMISSIONS.md)
- [Blinded Validation & Small-Clearing Audit](BLINDED_VALIDATION.md)
- [Forest-Change CPU Benchmark](CPU_BENCHMARK.md)
- [Project README](../README.md#evidence-and-limits)

## 1. Model Overview

The hosted reviewer accepts only the original P3-T4 Siamese U-Net checkpoint and the validation fit pinned in [forest_change_v1.json](forest_change_v1.json). The viewer shows imagery alone when the verified run is unavailable. The [multiscale CPU experiment](CPU_MULTISCALE.md) is excluded from deployment. [Reproduction and scope](../README.md#reproduce-the-trained-predictions).

The separate frozen benchmark compares two change-detection approaches for paired imagery:

| Model | Implementation | Role | Threshold (Val-only) |
| --- | --- | --- | ---: |
| **Siamese U-Net (ResNet-34)** | [siamese_unet.py](siamese_unet.py) | Primary learned change-score model | `0.17` |
| **RGB Difference Baseline** | [rgb_diff.py](rgb_diff.py) | Lightweight baseline and mandatory fallback | `0.16` |

- **Calibration & Score Contract:** Raw RGB difference or uncalibrated model outputs must set `confidence_available: false` and `score_type: "raw_change_score"` in [config.py](config.py). Probability calibration (`platt`, `isotonic`, or `temperature`) and decision thresholds may only be marked `confidence_available: true` when fitted on `validation_only` data.
- **Mandatory Fallback:** `rgb_fallback_enabled` must remain `True` so case review stays operational if PyTorch model training or weights are unavailable.

## 2. CPU Runtime & Held-Out Benchmark Metrics

Measured on an Intel Core i7-14700HX (Python 3.11.9, NumPy 2.4.6, PyTorch 2.6.0, 20 CPU threads) across the 53 held-out `Forest-Change` test pairs (12,211,200 pixels total; 278,900 labeled change pixels). Full reproduction steps and per-pair breakdowns are in [CPU_BENCHMARK.md](CPU_BENCHMARK.md).

| Model | Mean ms | Median ms | p95 ms | False positive pixels | False negative pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RGB difference** | 4.83 | 4.71 | 6.23 | 231,273 | 219,846 |
| **Siamese U-Net, ResNet-34** | 262.26 | 233.55 | 335.98 | 126,509 | 212,042 |

- **Operational takeaway:** The Siamese U-Net produced fewer false-positive pixels than RGB difference, but missed 212,042 of 278,900 labeled change pixels and produced 3 test pairs with zero overlap with the label. Reviewers should inspect missed changes even when the predicted change area is small.

### V2 candidate decision

The [paired v2 evaluation](V2_BENCHMARK.md) recorded higher precision but
lower held-out recall and F1. Twelve pairs had zero overlap and the CPU
replay differed on 23 pixels. Keep v1 for the benchmark in handovers.

## 3. Dataset License Boundaries & Citations

| Source | License / Terms | Usage & Separation Boundary |
| --- | --- | --- |
| **Forest-Change** (`JimmyBrocko/Forest-Change`, `arXiv:2601.14637`, `arXiv:2601.04497`) | **MIT** | Pinned revision `e8b25bf09c85ec85633d1b1b554f7bb23e47724d`. 25 linked groups kept intact across 232 train / 49 val / 53 test pairs (334 total) to prevent photo leakage. See [DATASET_PERMISSIONS.md](DATASET_PERMISSIONS.md). |
| **JL1-CD-Trees** (`JimmyBrocko/JL1-CD-Trees`, derived from `circleLZY/JL1-CD`, `arXiv:2502.13407`) | **MIT** (upstream open-source academic/research) | Disabled by default in [default_config.json](default_config.json) and not downloaded by [setup_datasets.py](../scripts/setup_datasets.py). Must be kept strictly separate from `Forest-Change` and Brazilian triage evaluation because its labels cover broader sub-meter tree and urban changes. |
| **Copernicus Sentinel-2 L2A** ([AWS Open Data](https://registry.opendata.aws/sentinel-2-l2a-cogs/), [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a)) | Modified Copernicus Sentinel data (2023–2026) | Used for the 100-site Brazil sample (300 observations in July 2023, 2024, 2025) and follow-up imagery (e.g., Xingu and Tumucumaque). |
| **Global Forest Watch (GFW)** ([Integrated Deforestation Alerts](https://data.globalforestwatch.org/datasets/gfw::integrated-deforestation-alerts/about)) | GFW data terms | Referenced for alert context; kept distinct from the 845 Sentinel-2 NDVI candidate points and simulated UI reports. |

## 4. Scope Limits & Intended Use

- **No field-verified ground truth in Brazil:** The 100-site Brazil sample (300 observations) and the 845 NDVI candidate points have no field-verified loss labels or verified field outcomes.
- **No cross-domain accuracy claim:** Held-out `Forest-Change` benchmark metrics cannot establish accuracy at Brazilian Sentinel-2 sites.
- **Simulated triage queue:** The API retains simulated alert records and reviews. The reviewer groups sites from predicted masks and image coverage. Neither establishes field outcomes.

## 5. AI Assistance Disclosure

The team used ChatGPT, Codex, and AI coding assistants to help with research, planning, documentation, frontend development, ML evaluation tooling, and tests. All model outputs, benchmark numbers, and license boundaries were verified against repository artifacts.
