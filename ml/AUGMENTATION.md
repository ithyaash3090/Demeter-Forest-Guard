# Forest-Change training augmentation (issue #120)

Run from the repository root with the ML dependencies and the [pinned archive](DATASET_PERMISSIONS.md).

```sh
python -m ml.augmentation datasets/Forest-Change/Forest-Change-dataset.zip
python -m unittest discover -s tests -p test_augmentation.py -v
```

The command checks the release digest, dataset permissions and group isolation. It writes
`build/augmentation.json` with validation counts, metrics and deltas. Only train and
validation datasets are constructed. The manifest uses image hashes for split isolation.
The 53 test pairs remain reserved for the team's final comparison. No checkpoints are saved.

## Protocol

- Reset seed 42 for each randomly initialized shared ResNet-34 Siamese U-Net and its
  separate shuffle generator. Train once through all 232 pairs in 17 groups, batch size 4,
  AdamW with learning rate and weight decay both 0.0001, equal BCE and Dice weights.
- For this CPU screen, resize training RGB to 128 × 128 with antialiased bilinear
  interpolation and masks with nearest-exact sampling in every arm. Keep all 49 validation
  pairs at 480 × 480. This short run measures relative differences under one seed.
- Compare unchanged training pairs with uniform identity, horizontal flip, vertical flip
  or 180° rotation. The third arm repeats the same geometry and shares a contrast factor
  from [0.9, 1.1] around 0.5 and brightness offset from [−0.05, 0.05] across both dates.
  Clip RGB to [0, 1]. Apply only spatial operations to the mask.
- Use the last epoch and a fixed raw score cutoff of 0.5 for every arm. Scores are
  uncalibrated. Compute F1 after pooling pixels within each group, then average groups
  equally. Require mean group F1 gain ≥ 0.02 and pooled FPR increase ≤ 0.002 versus
  no augmentation. These validation results cannot establish performance in Brazil.

The local CUDA kernel smoke test failed on sm_120 with PyTorch 2.6.0+cu124.
All arms used CPU explicitly with eight threads, Python 3.11 and torchvision 0.21.0+cu124.

## Validation results

| Arm | Mean group F1 | Change | Pooled FPR change | Meets both targets |
|---|---:|---:|---:|---|
| None | 0.444530 | +0.000000 | +0.000000 | Reference |
| Geometry | 0.428189 | -0.016340 | +0.004840 | No |
| Geometry + colour | 0.460301 | +0.015771 | -0.027948 | No |

| Arm | Pixels | F1 | IoU | Precision | Recall | FPR |
|---|---|---:|---:|---:|---:|---:|
| None | Pooled | 0.321934 | 0.191848 | 0.217832 | 0.616617 | 0.055283 |
| None | group_08 | 0.078840 | 0.041038 | 0.043050 | 0.467554 | 0.054349 |
| None | group_11 | 0.285844 | 0.166755 | 0.201713 | 0.490367 | 0.089995 |
| None | group_22 | 0.670747 | 0.504604 | 0.583885 | 0.787969 | 0.016968 |
| None | group_23 | 0.580396 | 0.408843 | 0.435125 | 0.871281 | 0.031091 |
| None | group_25 | 0.606823 | 0.435568 | 0.461734 | 0.884873 | 0.026559 |
| Geometry | Pooled | 0.272711 | 0.157884 | 0.182641 | 0.538055 | 0.060123 |
| Geometry | group_08 | 0.043145 | 0.022048 | 0.022799 | 0.401085 | 0.089899 |
| Geometry | group_11 | 0.265835 | 0.153293 | 0.213928 | 0.351001 | 0.059810 |
| Geometry | group_22 | 0.652350 | 0.484065 | 0.549938 | 0.801633 | 0.019823 |
| Geometry | group_23 | 0.583532 | 0.411962 | 0.435860 | 0.882540 | 0.031399 |
| Geometry | group_25 | 0.596086 | 0.424589 | 0.447018 | 0.894315 | 0.028484 |
| Geometry + colour | Pooled | 0.359492 | 0.219135 | 0.295426 | 0.459039 | 0.027335 |
| Geometry + colour | group_08 | 0.069191 | 0.035835 | 0.039060 | 0.302679 | 0.038939 |
| Geometry + colour | group_11 | 0.295437 | 0.173321 | 0.353433 | 0.253792 | 0.021531 |
| Geometry + colour | group_22 | 0.677915 | 0.512762 | 0.636665 | 0.724880 | 0.012500 |
| Geometry + colour | group_23 | 0.612741 | 0.441692 | 0.474780 | 0.863720 | 0.026264 |
| Geometry + colour | group_25 | 0.646222 | 0.477347 | 0.518002 | 0.858798 | 0.020575 |

Neither arm met both targets. Geometry plus colour improved F1 in four of five groups
and reduced false positives from 608,918 to 301,087, but missed the mean F1 gain
by 0.004229. Pooled recall fell from 0.616617 to 0.459039. Keep the release unchanged
and leave the test comparison pending. Deltas use unrounded counts.

## Checks

All seven focused tests passed, covering marker alignment, binary labels, shared
colour, repeatability, validation bytes, split and digest guards, unequal group
sizes and both acceptance gates. The full suite run passed (334 tests, two skipped)
before the last two focused tests were added. The release audit and Ruff checks on
both Python files passed. Group confusion counts sum to the pooled counts and
11,289,600 validation pixels in each arm.
