# Multiscale pair training (#145)

Run from the repository root with the [pinned Forest-Change ZIP](DATASET_PERMISSIONS.md).
The [v2 training guide](RARE_CHANGE.md) covers dependencies and model selection.
Use a fresh output directory for each run.

```sh
python -m ml.train_v2 datasets/Forest-Change/Forest-Change-dataset.zip build/joint --seed 42 --crop-size 384 --augment --jitter --no-align
python -m scripts.check_pair_training datasets/Forest-Change/Forest-Change-dataset.zip --align
python -m unittest discover -s tests -p test_pair_training.py -v
```

## Input contract

The loader decodes both dates as RGB floats in [0, 1] and the mask as binary.
Only the 232 training pairs enter `AugmentedPairs`. A private RNG keyed by seed,
epoch and sample index makes the draws independent of loader order. The trainer
sets the epoch before each pass.

1. Draw a square of either 384 pixels or the shorter image side (480 pixels)
   with equal probability. Draw the location uniformly. Apply one of the eight
   square symmetries to the same crop in both dates and the mask.
2. Keep the 384 crop at native scale. Resize the larger view to 384 using
   antialiased bilinear RGB and nearest-exact mask sampling.
3. Swap the two dates with probability 0.5. The change mask is undirected.
4. For each date independently, draw contrast and gamma from [0.92, 1.08] and
   brightness from [−0.025, 0.025]. Apply contrast around 0.5, add brightness,
   clip to [0, 1] and raise to gamma. All channels within one date share the draw.

Training and inference both accept unnormalized RGB. With `--align` the model
moves each date toward the pair's average channel means and standard deviations
before clipping. A 0.02 standard deviation floor protects flat channels. This
operation is symmetric and uses only the current pair. Restore the saved
`align` setting at inference. The model normalizes the concatenated dates once
with ImageNet statistics immediately before the encoder. The edge branch
retains RGB units. Validation stays at 480 × 480 with no dataset transforms.

## Joint recipe results

The existing [18-epoch training record](rare_change_validation.json) used
the pretrained v2 encoder, batch BCE/Dice, batch size 4, seed 42, CUDA AMP,
the default multiscale recipe and alignment off. Selection used all 49 validation
pairs. The CPU replay below used the same selected weights, epoch 15 and fixed
raw cutoff 0.411, with batch size 2. The cutoff is uncalibrated.

| Validation pass | F1 | IoU | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| Original CUDA training log | 0.559853 | 0.388747 | 0.603550 | 0.522057 | 0.008562 |
| CPU replay, Torch 2.6.0 | 0.559858 | 0.388752 | 0.603482 | 0.522115 | 0.008566 |

The CPU replay counted 143,592 TP, 94,347 FP, 10,920,233 TN and 131,428 FN.
Small backend differences can move scores across the cutoff. The 53 test
pairs were excluded from scoring. No frozen weights or release metrics changed.

## Isolated comparisons

No isolated effect is claimed. The one-epoch 128-pixel trial in #120 also
differed in architecture, initialization, schedule and threshold selection.
To isolate illumination drift, repeat the first command with a fresh destination
and `--no-jitter`, keeping all other settings fixed. This preserves the sampled
geometry and swaps. To isolate moment alignment, change only `--no-align` to
`--align`. New logs and checkpoints store the effective `pair_recipe`.

The CPU smoke check uses two optimizer steps on the same two pairs with different
epoch seeds and random initialization. It checks finite losses, native-size
date-symmetric inference and SHA-256 equality of all 49 decoded validation
triples before and after training. It does not estimate accuracy.
