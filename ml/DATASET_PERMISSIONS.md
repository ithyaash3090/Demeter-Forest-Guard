# ML Dataset Permissions & Scope Audit (`P1-T1`)

This document records the Phase 1 Task 1 (`P1-T1`) audit of dataset licenses, split boundaries, and permitted use for the machine-learning and calibration track of **Demeter - Forest Guard**. See [MODEL_CARD.md](MODEL_CARD.md), [CPU_BENCHMARK.md](CPU_BENCHMARK.md), [README.md](../README.md#evidence-and-limits), and [ROADMAP.md](../ROADMAP.md) for team context.

## 1. `Forest-Change` (`JimmyBrocko/Forest-Change`)

| Field | Audited Value |
| --- | --- |
| **Source** | `https://huggingface.co/datasets/JimmyBrocko/Forest-Change` |
| **Pinned Revision** | `e8b25bf09c85ec85633d1b1b554f7bb23e47724d` (see [setup_datasets.py](../scripts/setup_datasets.py)) |
| **Archive SHA-256** | `424931a075f00f8cf21d4d2f622df688de559494844df4876b59bde13d3d855d` |
| **Declared License** | **MIT** (`cardData.license: mit` on Hugging Face; `arXiv:2601.14637`, `arXiv:2601.04497`) |
| **Split Structure** | **25 linked groups** across **232 train / 49 validation / 53 test** pairs (334 pairs total) |
| **Permitted Use** | Permitted for model training, validation-only threshold/calibration fitting, and held-out benchmark reporting under MIT terms. |
| **Leakage & Scope Guardrails** | All 25 linked groups must stay intact across splits so no photograph crosses train/val/test. Held-out benchmark metrics cannot establish accuracy at Brazilian Sentinel-2 sites. |

## 2. `JL1-CD-Trees` (`JimmyBrocko/JL1-CD-Trees`)

| Field | Audited Value |
| --- | --- |
| **Source** | `https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees` (derived from `circleLZY/JL1-CD`, `arXiv:2502.13407`) |
| **Declared License** | **MIT** on Hugging Face (`cardData.license: mit`); upstream `circleLZY/JL1-CD` / `MTKD-CD` is released for open-source academic/research use. |
| **Default Bundle Status** | **Not** downloaded by [setup_datasets.py](../scripts/setup_datasets.py) and **disabled** in [default_config.json](default_config.json). |
| **Separation Rule** | Must be kept strictly separate from `Forest-Change` splits and Brazilian triage evaluation because its labels cover broader sub-meter tree and urban changes rather than forest-cover alerts. |
| **Condition for Future Use** | Any auxiliary experiment using `JL1-CD-Trees` must preserve upstream attribution to `circleLZY/JL1-CD` and verify terms before non-research redistribution. |

## 3. Calibration & Score Presentation Contract

- **No uncalibrated confidence:** Raw RGB difference or uncalibrated model outputs must set `confidence_available: false` and `score_type: "raw_change_score"` in [config.py](config.py).
- **Validation-only fitting:** Decision thresholds and probability calibration (`platt`, `isotonic`, or `temperature`) may only be marked `confidence_available: true` when fitted on `validation_only` data.
- **Mandatory RGB fallback:** `rgb_fallback_enabled` must remain `True` so case review stays operational if PyTorch model training or weights are unavailable.

## 4. External Licensed Reference Inputs (`#158`)

- See [BLINDED_VALIDATION.md](BLINDED_VALIDATION.md) and [blinded_validation.py](blinded_validation.py) for the blinded second-review schema, external licensed reference validation (`permitted_for_validation`, `private_data_excluded_from_git`, `source_dates`, `missing_inputs`, `limitations`), crop/burn/regrowth/low-cloud adjudication tracking, and `#148` small-clearing audit hooks.
