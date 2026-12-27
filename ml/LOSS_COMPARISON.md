# Forest-Change loss comparison (#121)

[Validation results by linked group](loss_comparison.json) include confusion counts, thresholds and false-positive pixels per pair. The release remains frozen. The 53 test pairs are reserved for one comparison after candidate lock.

## Reproduction

Run from the repository root with PyTorch, torchvision, Pillow, NumPy and the project dependencies installed.

```sh
python -m ml.loss_trials datasets/Forest-Change/Forest-Change-dataset.zip
python -m unittest discover -s tests -p test_loss_trials.py -v
```

The command checks the release archive SHA-256, reconstructs the existing 25 linked groups from image hashes and writes `build/loss_comparison.json`. Only training and validation labels enter the experiment.

Each run resets seed 42 and uses the same shuffled 232 training pairs, Siamese U-Net with a shared ResNet-34 initialized from scratch, AdamW, no augmentation and the final checkpoint after one epoch. This short CPU experiment uses 128×128 area-resampled training images and nearest-neighbor masks. All 49 validation pairs retain their original resolution. Compare these runs with each other only. A longer training schedule may change the ranking.

The baseline mixes BCE and Dice equally. The two weighted runs change only the positive BCE weight. The unweighted mining run pools selected pixels within each training batch for BCE and Dice. It keeps all positives, up to three highest-loss negatives per positive, and a seeded 1% sample of the remaining background rounded up. An empty mask still contributes background when the whole batch is empty.

For each run, the lowest raw score threshold satisfying the pooled 0.012 false-positive rate ceiling maximizes validation recall. Scores tied across the budget boundary are excluded together. Each group uses the same threshold as its pooled run, so individual group rates may exceed the ceiling. Raw scores carry no calibrated confidence. A candidate must gain at least 0.04 absolute recall without losing F1. Otherwise retain baseline BCE plus Dice.

## Validation results

| Loss | Recall | Precision | F1 | IoU | FPR | FP pixels/pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BCE + Dice | 0.365453 | 0.431952 | 0.395930 | 0.246828 | 0.012000 | 2697.43 |
| Positive weight 2 | 0.375031 | 0.438310 | 0.404209 | 0.253297 | 0.012000 | 2697.43 |
| Positive weight 4 | 0.381801 | 0.442720 | 0.410010 | 0.257870 | 0.012000 | 2697.43 |
| Hard negatives | 0.400385 | 0.454478 | 0.425720 | 0.270422 | 0.012000 | 2697.41 |

The largest recall gain was 0.0349 (hard negative).
No candidate met both criteria. Keep the original BCE plus Dice loss.

The focused tests cover deterministic sampling, finite gradients on empty and all-positive masks, disabled mining at evaluation, tied thresholds, candidate selection, archive rejection and group totals.
