# Forest-Change validation checkpoint comparison (#119)

The five-group selector picked **epoch 6** at a raw cutoff of **0.63**.
Mean out-of-fold group F1 increased from 0.510825 to 0.528173. The worst group
(group_08) fell from 0.185429 to 0.146228. Pooled F1 at the final cutoffs
also decreased by 0.000284. Keep this option experimental. The frozen
release and default pooled selector are unchanged.

## Reproduce

```sh
python -m scripts.compare_selectors datasets/Forest-Change/Forest-Change-dataset.zip --epochs 8 --batch-size 4 --output build/selector119
python -m unittest discover -s tests -p test_group_selector.py -v
```

Use a fresh output directory. The command writes selected.pt and comparison.json,
including each epoch's group histograms, counts, thresholds and fold metrics.
It checks the archive SHA-256 against [the release lock](forest_change_v1.json)
and rebuilds the 25 photograph-linked groups (232 train, 49 validation, 53 test).
Only training and validation loaders are constructed. Reserve test predictions
for a single comparison after candidate lock.

This run used PyTorch 2.9.1+cu128, RTX 5060 Laptop GPU, seed 42, batch size 4,
eight epochs, no pretrained weights, AdamW (learning rate and weight decay
both 0.0001), equal BCE and Dice weights, no positive weighting. GPU training
may vary between runs. Both selectors used the same eight sets of weights.
Each checkpoint was replayed once on all 49 validation pairs. The pooled
counts at 0.50 matched the training run. No calibration was fitted. These
cutoffs apply to raw sigmoid scores only. They are separate from the frozen
Platt-calibrated threshold and do not express confidence.

## Selection and results

The baseline maximizes pooled F1 at 0.50, then IoU, then lower FPR.
For each held-out validation group, choose the cutoff on the other four by
pooled F1, then lower FPR, then higher cutoff (0.01 through 1.00 in 0.01 steps).
Both epochs are assessed with that same out-of-fold procedure. Rank by
unweighted mean group F1, then worst F1, then lower mean group FPR. Exact ties
keep the earliest epoch. Keep the baseline epoch and cutoff unless the mean
strictly improves. Fit the candidate's final cutoff on all validation groups
after ranking. Metrics use pixel counts and zero for undefined ratios.

| Epoch | Pooled F1 at 0.50 | Mean group F1 | Worst F1 | Mean FPR |
|---:|---:|---:|---:|---:|
| 1 | 0.408674 | 0.492542 | 0.111744 | 0.011730 |
| 2 | 0.485545 | 0.493564 | 0.193519 | 0.011140 |
| 3 | 0.498003 | 0.522714 | 0.132056 | 0.011316 |
| 4 | 0.451559 | 0.501693 | 0.172300 | 0.011085 |
| 5 | 0.464554 | 0.473222 | 0.083914 | 0.013242 |
| 6 | 0.494456 | 0.528173 | 0.146228 | 0.009921 |
| 7 | 0.524843 | 0.510825 | 0.185429 | 0.012278 |
| 8 | 0.437357 | 0.521821 | 0.117142 | 0.010035 |

| Epoch | Held out | Pairs | Raw cutoff | F1 | IoU | Precision | Recall | FPR |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | group_08 | 18 | 0.57 | 0.146228 | 0.078881 | 0.108321 | 0.224947 | 0.009683 |
| 6 | group_11 | 15 | 0.71 | 0.433707 | 0.276900 | 0.666662 | 0.321398 | 0.007452 |
| 6 | group_22 | 6 | 0.64 | 0.703692 | 0.542844 | 0.818420 | 0.617176 | 0.004138 |
| 6 | group_23 | 5 | 0.61 | 0.677309 | 0.512069 | 0.592225 | 0.790941 | 0.014970 |
| 6 | group_25 | 5 | 0.62 | 0.679931 | 0.515072 | 0.601212 | 0.782370 | 0.013361 |
| 7 | group_08 | 18 | 0.41 | 0.185429 | 0.102189 | 0.145508 | 0.255539 | 0.007847 |
| 7 | group_11 | 15 | 0.53 | 0.379736 | 0.234367 | 0.769751 | 0.252035 | 0.003496 |
| 7 | group_22 | 6 | 0.44 | 0.714321 | 0.555598 | 0.754729 | 0.678020 | 0.006658 |
| 7 | group_23 | 5 | 0.42 | 0.627302 | 0.456985 | 0.501575 | 0.837146 | 0.022867 |
| 7 | group_25 | 5 | 0.43 | 0.647335 | 0.478563 | 0.518980 | 0.860043 | 0.020524 |

| Pooled validation | Raw cutoff | F1 | IoU | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Epoch 6 out of fold | varies | 0.501376 | 0.334557 | 0.553064 | 0.458523 | 0.009252 |
| Epoch 7 out of fold | varies | 0.490241 | 0.324715 | 0.546314 | 0.444608 | 0.009219 |
| Epoch 7 baseline | 0.50 | 0.524843 | 0.355788 | 0.640325 | 0.444651 | 0.006236 |
| Epoch 6 refit | 0.63 | 0.524559 | 0.355527 | 0.575760 | 0.481721 | 0.008863 |
