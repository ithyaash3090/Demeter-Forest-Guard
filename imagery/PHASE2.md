# Phase 2 imagery review

Use the four Phase 2 imagery changes together. The Phase 1 source is an
aligned, checksum-verified Sentinel-2 L2A case. The review is a separate
directory. Choose a fresh destination on each run.

```sh
python -m pip install -r imagery/requirements.txt -r backend/requirements.txt
python -m imagery.phase1 BR051
python -m imagery.phase2 build/phase1/BR051/clear build/reviews/BR051/clear
python -m unittest discover -s tests
```

Open `index.html` locally or extract `review.zip` first. No server is required.
Select A, B or C to inspect the same footprint. Toggle the outline and
cloud layers to compare the observation with the underlying image.
The evidence manifest links derived files relative to its own directory.
The SHA-256 inventory covers the payload, excluding the manifest and ZIP.
The source manifest digest identifies the exact Phase 1 input.

## Inspect a patch across dates

Click the image or use the cell selector with the keyboard. The same window
stays selected across A, B and C. The shortcuts locate the largest absolute
counts of hidden or persistent candidates. A local warning applies only to
the selected window. The whole-tile evidence and backend queue stay unchanged.
If scripting is disabled the original date and layer controls still work.

Each cell has its own counts, unrounded ratios and visibility checks. For
example, a cell with one visible persistent candidate and nine obscured ones
has 100% observed persistence but only 10% follow-up coverage. It needs
clearer imagery. Missing spectral samples are separate from cloud and shadow.

Use **Save cell and note as GeoJSON** to export a single observation window,
its three acquisition IDs, thresholds, source digest, displayed date role,
UTC export time and your note. Export each note before closing or reloading.
Drafts live only in the tab. This is a local annotation, separate from an
authenticated reviewer decision. The original archive stays unchanged.

The file `cells.geojson` contains the full grid without notes. Columns A–H
run from west to east and rows 1–8 run north to south. Smaller images use
fewer cells. Each window includes the left and top pixel edges and excludes
the right and bottom edges. The WGS84 geometry covers the entire window,
including unchanged pixels. Unverified scale suppresses geometry and area.
Sum raw counts before dividing to reproduce the tile metrics. The packager
checks the mask partition and reconciles every count before publishing.

## What each output means

- The Phase 2 archive includes a separate `case.json` for the backend's
  packaged imagery importer. It preserves A/B/C ordering, the initial B
  outline, unrounded measurements and initial candidate hectares. Per-date
  `valid.png` files encode spectral validity, which may be lower than SCL
  usability. The packager checks both intersections against the candidate
  rasters. Keep Phase 1 inputs and Phase 2 outputs in separate directories.
  Supply an independently verified alert date and source ID at ingestion.
  No alert is inferred from an image timestamp.
- `ndvi.json` describes B08 and B04 indices and earlier-minus-later drops.
  Use only the offset-corrected Earth Search chips in this project. A common
  multiplicative scale cancels. A source zero or excluded class is unknown.
  Floating rasters use -9999 for missing values. Candidate rasters use 0 for
  unchanged, 1 for a candidate and 255 for unknown. A candidate requires
  baseline NDVI ≥ 0.45 and a drop ≥ 0.20, matching the installer.
- `visibility.json` reports scene classification separately. Classes 4–7 are
  usable under the existing team policy, including unclassified pixels.
  Classes 8–10 are cloud, class 3 is shadow and all others are excluded.
  Spectral availability can be lower than scene-class coverage.
- `outlines.json` indexes registered PNG overlays and WGS84 GeoJSON.
  A shows where the later B candidate falls. B shows initial change.
  C shows only observed A/C change within the B candidates. Hidden pixels
  stay unknown. A new change outside the original footprint is excluded.
- `review.json` carries raw counts for the backend. Divide usable A/B pixels
  by total pixels, visible candidates by initial candidates, and observed
  persistent pixels by visible candidates. A ratio with no denominator
  is unknown. The backend checks unrounded fractions against 70%.
  The imagery module assigns no priority, calibrated probability or decision.

An incomplete source bundle fails validation before publication. The summary
function can represent a missing C for the backend. It holds the case for
clearer imagery. A clear, empty initial mask stays open for review.

## Ground scale and limits

The area estimate uses the absolute affine determinant on a verified 10 m
UTM grid, divided by 10,000 square metres per hectare. The baseline scene
zone and hemisphere, projected units, raster dimensions, geographic bounds,
source checksums and transforms must agree. With insufficient scale evidence,
area fields are null and the viewer leaves hectares blank. Invalid source
integrity or misalignment stops the build. Observed persistent area is
limited to visible candidates and is never extrapolated across cloud.

For BR051 the source is EPSG:32720, 256 × 256 pixels. The acquisitions are
12 July 2023, 21 July 2024 and 21 July 2025. This run flags 27,350 pixels
and observes 24,370 persistent pixels. Compare with the cloudy Xingu case
below, where no candidate is visible at C. These are spectral candidates.
Determining cause, permission or legality requires independent evidence.

```sh
python -m imagery.phase1 para_hotspot_xingu --cloudy
python -m imagery.phase2 build/phase1/para_hotspot_xingu/cloudy build/reviews/para_hotspot_xingu/cloudy
```

Inputs retain their original acquisition IDs and Copernicus attribution.
No satellite files or generated outputs belong in Git.
