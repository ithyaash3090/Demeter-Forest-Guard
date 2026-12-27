# Optional CPU detector for Forest-Change

Use the multiscale model for offline review when an extra 1.36 CPU seconds
per pair is acceptable. It gained 0.05252 pixel F1 over smoothed RGB at
about 31 times the scoring cost. Keep RGB for interactive previews.
These validation results do not establish accuracy on Brazilian scenes.

## Reproduce with Python 3.11 in a fresh virtual environment

Use the [pinned archive and permission record](DATASET_PERMISSIONS.md).
Run from the repository root.

```sh
python -m pip install -r ml/requirements-cpu.txt
python -m ml.cpu_multiscale train datasets/Forest-Change/Forest-Change-dataset.zip
python -m unittest discover -s tests -p test_cpu_multiscale.py -v
python -m ml.cpu_multiscale predict build/cpu118 before.png after.png build/scores.npz
```

Supply aligned RGB images in chronological order. Only load locally trusted
joblib files, which can execute code. The model and report stay in the
output directory. The report records the archive and model digests, feature
order, settings, library versions and validation thresholds. The NPZ holds
a full-resolution raw_change_score, mask, threshold and confidence_available
flag. Raw scores are uncalibrated and must never be shown as confidence percentages.

## Validation run

| Method | Threshold | F1 | IoU | Precision | Recall | FPR | CPU ms/pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain RGB | 0.1248 | 0.35233 | 0.21383 | 0.34537 | 0.35957 | 0.01702 | 16.3 |
| Signed 5×5 RGB | 0.1035 | 0.41465 | 0.26155 | 0.43646 | 0.39492 | 0.01273 | 45.3 |
| Multiscale | 0.3069 | 0.46717 | 0.30477 | 0.50020 | 0.43823 | 0.01093 | 1405.9 |

Each method maximized pooled pixel F1 on the same 49 validation pairs at
0.0001 intervals, choosing the lowest threshold on ties. RGB uses the
normalized L2 distance. Smoothing averages signed differences over in-bounds
pixels first. Labels use grayscale values of at least 128. The group-isolated
split keeps 25 linked groups intact. The 53 test pairs remain reserved until
the team locks a candidate. The frozen release is unchanged.

Training took 26.63 CPU seconds including decoding and feature extraction.
The full process peaked at 717.7 MiB working set on Windows, Intel family 6
model 183, Python 3.11.9, with one numerical worker. Per-pair CPU time covers
scoring decoded images, excluding file I/O and metric calculation.

In manifest order, one NumPy default_rng(42) draws 2,000 distinct pixels
per training pair (464,000 rows across 232 pairs). The 13 features use RGB
scaled to [0,1], signed B minus A, its L2 norm, mean colour, then mean norm
and norm of mean difference over reflected 5, 17 and 49 pixel windows.
Each 256-pixel inference tile reads a 24-pixel halo. HistGradientBoostingClassifier
uses 48 iterations, at most 15 leaves, seed 42 and no early stopping.

Six synthetic tests passed for deterministic sampling and label independence,
reflected boundaries and signed colour, the two norm statistics, tile seams
and output size, RGB edge support and pooled metrics.
