# Signed RGB validation for issue #117

The optional 5×5 scorer improved pooled validation F1 by **0.062321** and lowered
the false-positive rate by **0.004285**. It passed the +0.04 F1 and no-higher-FPR
target, but missed more small clearings. Keep plain RGB as the default.

| Raw scorer | Threshold | F1 | IoU | Precision | Recall | FPR | CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain RGB | 0.1248 | 0.352328 | 0.213834 | 0.345375 | 0.359567 | 0.017017 | 1.16 |
| Signed 5×5 | 0.1035 | 0.414649 | 0.261550 | 0.436456 | 0.394917 | 0.012732 | 4.98 |

Both methods scored the same 49 validation pairs from the [pinned archive](forest_change_v1.json).
The loader verifies the 232/49/53 split and isolates 25 linked groups by photograph
hash. Each method independently maximizes pooled pixel F1 over raw thresholds
0 through 1 in steps of 0.0001. Scores equal to the threshold count as positive.
Ties use the lowest threshold. These are validation estimates on the tuning data.
The frozen release is unchanged. Reserve the 53 test pairs for one final comparison
after the team locks the candidate. Results do not establish accuracy in Brazil.

## Small clearings

The smallest labeled component had 32 pixels, so a 25-pixel cutoff gave no samples.
We used 8-connected components of up to 100 pixels per label image. Among 117 such
regions covering 8,001 pixels, plain RGB detected at least one pixel in 113 (96.58%),
compared with 84 (71.79%) for signed RGB. Pixel recall within those regions fell
from 33.97% to 30.46%. A single hit can overstate coverage, particularly for a
noisier scorer.

## Reproduce

With NumPy, Pillow, SciPy and the project backend dependencies installed, run from
the repository root.

~~~sh
python -m unittest discover -s tests -p test_signed_rgb.py -v
python -m scripts.validate_signed_rgb datasets/Forest-Change/Forest-Change-dataset.zip
~~~

Timing covers array scoring only, summed process CPU time across all 49 pairs
in one run on an Intel Core i7-14700HX with Python 3.11, NumPy 2.4.6,
Pillow 12.2.0 and SciPy 1.17.0. Image decoding, region labeling and threshold
search are excluded. Timings vary with the machine and load.

Pass scorer="rgb_signed_5x5" to compute_rgb_diff in ml/rgb_diff.py or
rgb_pair_scores in ml/evaluation.py. Each valid centre averages signed after-minus-before
RGB vectors over valid in-bounds neighbours including itself, then divides the
vector length by 255 times the square root of three. Invalid centres score zero
and must be excluded from metrics. These raw scores are uncalibrated.

Tests cover clipped boundaries, signed cancellation, masked and empty windows,
isolated noise, broad and one-pixel-wide changes, array parity and threshold ties
at the decision boundary.
