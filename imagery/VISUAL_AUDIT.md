# Visual fidelity review

Use the public release directory and the browser capture from P5-T3. Keep
both and the generated report under the ignored build directory. Run these
commands at the repository root with the imagery dependencies, Playwright
and the same browser version that produced the capture.

```sh
python -m imagery.layer_replay build/public-check --datasets datasets
python -m imagery.visual_audit build/device-check build/public-check build/comparison
```

## Check the imagery

The first command matches source scene IDs and acquisition dates. It estimates
the whole-pixel translation between the local preview and the delivered image
by phase correlation of luminance. The peak must be at the origin with a
strength of at least 0.5. This conservative diagnostic rejects ambiguous
matches. It cannot prove subpixel accuracy or rule out local distortions.

It then regenerates the browser overlays using the delivered RGB, local SCL
and georeferencing, the project's RGB detector and the dated fire sample.
It checks the layer list, individual RGBA pixels, thresholds and follow-up
counts. Reproducing an overlay verifies consistency with those inputs. A
different RGB rendering can change flags on the same footprint, so reconcile
any release differences before using local counts in the demo. The
`identical_rgb` and `identical_luminance` fields describe the raw visual
source compared with the published PNG. Use the separate public file check
for equality between the staged browser preview and the hosted PNG.

## Check the screen

The second command reads only local files and launches an offline browser.
It checks all five site inventories and SHA-256 digests, then independently
composes each tile at the captured viewport and scroll position without
loading application code. This preserves fractional image placement during
browser resampling. One outer pixel and the rounded corners are excluded.
An interior pixel fails if any RGB channel differs by more than two levels
on the 0–255 scale. Any failure makes the command exit unsuccessfully and
opens the affected entries by default in the report.

Open `build/comparison/index.html` and inspect the side-by-side images.
Check sharp edges, low-coverage frames and sparse outlines at full size.
`results.json` records counts, peak differences and the bounds of mismatches.
The report deliberately leaves reviewer sign-off pending. Record the actual
device, release, time, discrepancies and reviewer decision separately. Do
not certify a second device from emulation, infer no fire from a missing
layer or infer land recovery from obscured pixels.
