# Rare-change training for Forest-Change (#144)

The opt-in v2 trainer leaves v1 defaults and release artifacts unchanged.
Use the pinned Forest-Change ZIP and a fresh output directory for each run.
Install the ML dependencies and make the torchvision ResNet-34 pretrained
weights available locally or allow their initial download.

```sh
python -m ml.train_v2 datasets/Forest-Change/Forest-Change-dataset.zip build/dice --device cuda
python -m ml.train_v2 datasets/Forest-Change/Forest-Change-dataset.zip build/focal --device cuda --loss focal_tversky
```

Use --no-amp for full precision or --device cpu for CPU training.
Both objectives average BCE with a batch-wide overlap loss in float32.
Focal Tversky uses FP weight 0.35, FN weight 0.65 and exponent 1.33.
BCE keeps a gradient on empty masks. AdamW warms up for one epoch to
0.00012 for the encoder and 0.0006 elsewhere, then follows cosine decay
to 5% of peak. The unscaled gradient norm is clipped to 1. Seed 42
controls initialization, shuffling and paired augmentation. GPU kernels
can still introduce variation.

Training uses 232 pairs. Every epoch evaluates all 49 validation pairs
at native resolution. Inclusive float32 cutoffs span 0 to 1 in steps of
0.001. Highest pooled F1 wins, with the highest cutoff breaking ties.
Each linked group uses that same cutoff. Grid average precision sums
precision times recall increments, grouping scores in the same bin.
Epochs rank by reported F1, IoU, grid average precision and lower FPR,
retaining the first exact tie. Test labels are excluded.

Each run writes training.json with the recipe and epoch metrics and
selected.pt with the winning weights, recipe, epoch and raw cutoff.
Keep these outputs local. The [validation summary](rare_change_validation.json)
records the existing 18-epoch pretrained batch Dice run and the SHA-256
of its selected checkpoint. Reloading epoch 15 reproduced the pooled
and group counts on all 49 pairs at raw cutoff 0.411. F1 was 0.559853,
IoU 0.388747, grid average precision 0.561786 and FPR 0.008562.
Group F1 ranged from 0.216069 to 0.770503. These validation results
do not estimate held-out performance or accuracy at Brazilian sites.
The cutoff is a raw model score and does not convey calibrated confidence.

## Verify a saved run

Use the same device, PyTorch version and batch size as the original run.
This command checks the full epoch log and loads the saved weights offline.

```sh
python -m scripts.replay_training datasets/Forest-Change/Forest-Change-dataset.zip build/dice --device cuda
```

The verifier checks the epoch ranking, group totals, population sizes,
thresholds and recipe before rerunning the 1,001 cutoffs on validation only.
It prints the checkpoint SHA-256 and the winning metrics. The comparison
is exact. A different execution backend can change boundary scores enough
to fail this check. Use the full training.json and selected.pt files from
the run directory. The published summary omits nonwinning group details.

## Matched 18-epoch runs

Both runs used the same pretrained initialization, augmentation, seed,
optimizer, schedule and validation pairs. Only the loss changed. The
[focal Tversky summary](focal_tversky_validation.json) includes each epoch
and the five group results for the selected checkpoint. CUDA replay
reproduced both winning thresholds and their validation counts.

| BCE paired with | Epoch | Raw cutoff | F1 | IoU | Grid AP | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Batch Dice | 15 | 0.411 | 0.559853 | 0.388747 | 0.561786 | 0.008562 |
| Focal Tversky | 14 | 0.632 | 0.553426 | 0.382577 | 0.549568 | 0.009163 |

These two runs share a single seed. The validation difference alone does
not establish that one loss generalizes better. The v1 release stays frozen.
