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
