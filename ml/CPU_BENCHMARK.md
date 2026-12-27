# Forest-Change CPU benchmark (P4-T2)

On an Intel Core i7-14700HX, the Siamese U-Net produced a score map in a median
234 ms per pair. RGB difference took 4.7 ms. The U-Net produced fewer false
positive pixels, but missed 212,042 of 278,900 labeled change pixels. Reviewers
should inspect missed changes even when the predicted area is small.

| Model | Validation threshold | Mean ms | Median ms | p95 ms | False positive pixels | False negative pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB difference | 0.16 | 4.83 | 4.71 | 6.23 | 231,273 | 219,846 |
| Siamese U-Net, ResNet-34 | 0.17 | 262.26 | 233.55 | 335.98 | 126,509 | 212,042 |

## Which pairs need inspection?

Among pairs with some correct detections, missed pixels exceeded false positives
on 39 U-Net pairs and 24 RGB pairs. False positives exceeded misses on 11 U-Net
pairs and 29 RGB pairs. Three more U-Net pairs had predictions with **zero
overlap** with the label. The counts describe disagreements with the masks.
They cannot identify their causes or establish accuracy at Brazilian sites.

| U-Net pair | False positives | Misses | Review priority |
| --- | ---: | ---: | --- |
| train_000010 | 59 | 157 | Zero overlap |
| test_000029 | 170 | 1,987 | Zero overlap |
| val_000026 | 1,194 | 1,020 | Zero overlap |
| train_000225 | 11,946 | 4,009 | Most false positives |
| test_000017 | 1,387 | 11,018 | Most misses |

IDs keep their original archive prefixes. The group-isolated split assigns all
five examples to test. The loader keeps 25 linked groups intact across 232
training, 49 validation and 53 test pairs and checks for photo leakage.

## Reproduce the run

Use the [pinned archive](DATASET_PERMISSIONS.md) and a local Phase 3 evaluation (see [MODEL_CARD.md](MODEL_CARD.md) for the consolidated model card).
To produce a report from an existing trusted checkpoint, run the first command.
Skip it if the matching report already exists.

```sh
python -m ml.evaluation --checkpoint build/ml_benchmark/siamese_p3t4.pt --json-out build/ml_benchmark/forest_change_p3t4.json
python -m ml.cpu_benchmark --evaluation build/ml_benchmark/forest_change_p3t4.json --checkpoint build/ml_benchmark/siamese_p3t4.pt
```

Omit the checkpoint argument for RGB alone. The profiler verifies archive and
checkpoint hashes and reuses the saved calibration and thresholds without fitting.
Inspect `build/ml_benchmark/cpu.json` for every pair, group, latency, confusion
counts and IoU. An empty union gives null IoU. Keep generated files local.

This run used Python 3.11.9, NumPy 2.4.6 and PyTorch 2.6.0 with 20 CPU threads
and checkpoint SHA-256 `c90aa0106438e8849ad02ed29a818007ff94f4daa3915a3678d7e377acb995a6`.
Each model warmed up once on the first pair, then scored all 53 pairs individually.
Wall time excludes decoding, tensor preparation, calibration and metrics. The
95th percentile uses nearest rank. Timing varies with hardware and system load.

RGB reproduced the saved confusion counts. The CPU U-Net run counted 12 more
true positives and 47 more false positives than the saved evaluation across
12,211,200 pixels. The JSON records these differences for each count. The cause
of the discrepancy is unverified.
