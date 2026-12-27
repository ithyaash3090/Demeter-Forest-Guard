# Forest-Change v2 experiment

The benchmark uses the [pinned Forest-Change archive](DATASET_PERMISSIONS.md).
The existing API, handovers and review thresholds continue to use the frozen
[v1 release](forest_change_v1.json). Neither experiment establishes accuracy at
Brazilian sites. Missed change remains possible even when the mask is empty.

## Keep v1 as the default

The [locked comparison](forest_change_v2.json) covers 53 held-out pairs and
12,211,200 pixels. Just 2.28% of pixels changed. The gain in pixel accuracy
comes with 70,977 fewer false positives and 13,101 more missed change pixels.
F1 and recall both regressed. We did not retune after seeing the test results.

| Model | F1 | IoU | Precision | Recall | FPR | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen v1 | 0.283121 | 0.164904 | 0.345800 | 0.239677 | 0.010598 | 0.972278 |
| Candidate v2 | 0.276943 | 0.160728 | 0.492035 | 0.192703 | 0.004650 | 0.977018 |

The candidate uses 23,358,537 parameters compared with 24,521,697 in v1.
On eight CPU threads v2 took 2,868 ms per pair at the median and 3,663 ms at
p95 for eight views and the decision mask, excluding decoding. This run on a
shared laptop measures the cost of this configuration. The CPU replay differed
from CUDA on **23 pixels across 18 pairs**. Exact mask parity failed.

| Linked group | Pairs | v1 CPU F1 | v2 CUDA F1 | v1 CPU recall | v2 CUDA recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| group_01 | 25 | 0.183711 | 0.147220 | 0.121526 | 0.084877 |
| group_07 | 18 | 0.278173 | 0.330951 | 0.264296 | 0.254757 |
| group_17 | 10 | 0.369829 | 0.327058 | 0.347141 | 0.244157 |

The v1 CPU replay used the original Platt parameters and cutoff and reproduced
the [published CPU counts](CPU_BENCHMARK.md). It differs slightly from frozen
v1, which remains the reference in the first table.

We labelled 8-connected components separately per pair and matched as many
prediction and label pairs as possible at IoU ≥ 0.25, using each component at
most once. A split or merge means there was positive overlap with multiple
components before applying that cutoff. Components are image regions and
need not correspond to individual real-world events.

| Diagnostic | v1 CPU | v2 CUDA |
| --- | ---: | ---: |
| Matched labels below 500 pixels, of 807 | 203 | 136 |
| Matched larger labels, of 124 | 38 | 36 |
| Unmatched predictions | 966 | 355 |
| Labels split across predictions | 26 | 22 |
| Predictions merging labels | 19 | 13 |
| Pairs with zero overlap | 3 | 12 |

Only three independent photograph groups contribute test labels. Before a
new release, evaluate a recall constraint and patch-level selection within
training and validation groups, then obtain independent labelled groups for
confirmation. The current test set has already informed this diagnosis.

## Validation decisions

We used two 18-epoch training runs with the same seed (42), pretrained ResNet-34,
384-pixel crops, paired transforms, AdamW, warmup, cosine decay, clipping and CUDA
mixed precision on an RTX 5060 Laptop GPU. The objective was the only planned
difference. Training used 232 pairs. The threshold search used all 11,289,600
pixels from 49 validation pairs. The 25 image-hash groups stay intact.

| Training objective | Epoch | Raw threshold | F1 | Grid average precision |
| --- | ---: | ---: | ---: | ---: |
| BCE and batch Dice | 15 | 0.411 | 0.559853 | 0.561786 |
| BCE and focal Tversky | 14 | 0.632 | 0.553426 | 0.549568 |

We selected the higher pooled validation F1. For each view count and smoothing
window, 1,001 inclusive cutoffs cover [0, 1] at 0.001 intervals. Ties prefer
the higher cutoff. Each view is inverted before averaging. We rank the resulting
policies by the sum of pooled and equal-group F1, then lower pooled FPR.
The small single-view difference from the training table reflects checkpoint
replay with a different tensor layout.

| Views | Window | Pooled F1 | Mean group F1 |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.559846 | 0.562327 |
| 2 | 1 | 0.564370 | 0.565129 |
| 4 | 1 | 0.564119 | 0.566829 |
| 8 | 1 | 0.565757 | 0.565829 |
| 8 | 5 | 0.563464 | 0.568022 |

The winning map used eight views and a raw cutoff of 0.372. At that cutoff we
tested 8-connected region filtering at areas of 1, 32 and 96 pixels, with and
without hysteresis down to 80% of the cutoff. The unfiltered mask won.
Validation group F1 ranged from 0.228288 to 0.773464. The optional RGB baseline
with symmetric channel alignment and signed 5×5 averaging scored 0.377592.
The [earlier signed baseline](SIGNED_RGB_VALIDATION.md) remains available.

For calibration diagnostics we fit weighted score bins on four validation groups
and scored the fifth, rotating through every group. Mean Brier loss was 0.015393
raw, 0.015550 with temperature scaling, 0.014176 with Platt scaling and 0.013810
with isotonic regression. The selected isotonic mapping was refit on validation.
These comparisons share the selected model and inference settings. They measure
calibration conditional on those choices. The binary mask uses raw scores and
the API gets no new confidence percentages. Degenerate fits fall back to raw.

## Reproduce the comparison

Install the backend and ML requirements. Use the training command from
[the rare-change branch](https://github.com/ithyaash3090/Demeter-Forest-Guard/tree/feature/dwaragesh/rare-change-144)
for the first two commands. The lock command reads the resulting
`selected.pt` and `training.json` files. It verifies the archive, selected
epoch and checkpoint metadata. Use fresh output directories and keep the
original v1 checkpoint available locally. All weights stay outside Git.

```sh
python -m ml.train_v2 datasets/Forest-Change/Forest-Change-dataset.zip build/dice --device cuda
python -m ml.train_v2 datasets/Forest-Change/Forest-Change-dataset.zip build/focal --device cuda --loss focal_tversky
python -m scripts.evaluate_forest_change v2 lock datasets/Forest-Change/Forest-Change-dataset.zip build/locked build/dice build/focal --device cuda
```

Use the selected run directory and the printed lock SHA-256 in the next command.
The example assumes Dice won. The lock records the split, checkpoint digests,
transform settings, fitted curve and patch matching rule before reading test masks.
The test command creates an exclusive start marker. It refuses to score again
in that directory. CUDA retraining can produce different weights and rankings.

```sh
python -m scripts.evaluate_forest_change v2 test datasets/Forest-Change/Forest-Change-dataset.zip build/dice/selected.pt build/ml_benchmark/siamese_p3t4.pt build/locked --digest LOCK_SHA256
python -m ml.audit_v2 build/locked/forest_change_v2.json --evidence build/locked
python -m unittest discover -s tests -p test_inference_v2.py -v
python -m unittest discover -s tests -p test_patch_recall.py -v
```

For an individual pair, `compute_siamese_change_map` accepts `tta_views=1`,
`2`, `4` or `8`. Its provenance records the ensemble size when averaging.
Supply the checkpoint, the raw threshold and the threshold source explicitly
when replaying a benchmark. Keep the existing RGB fallback for review.

