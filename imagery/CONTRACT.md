# Sentinel-2 tile manifest v1

Run `python -m imagery.contract path/to/case.json` to check the JSON contract. This validates metadata only. The packaging step must also verify the actual raster headers and referenced files.

| Field | Meaning |
| --- | --- |
| case_id, source, version | Stable site ID, literal Sentinel-2 L2A and integer 1. |
| alert_date | Independent report date in YYYY-MM-DD, or null if unknown. |
| frames | Exactly A (baseline), B (comparison), C (follow-up) in strictly increasing acquisition order. |
| frames[].role, acquired, stac_id | A/B/C, UTC calendar date and original scene identifier. |
| frames[].grid | Identical CRS, dimensions, affine and scale on every frame. |
| grid.crs, size, pixel_size_m | WGS84 UTM EPSG string, [width, height] in pixels, 10 metres. |
| grid.transform | Rasterio order [10, 0, west, 0, -10, north] in projected metres. |
| frames[].rgb, scl | True-color and scene classification GeoTIFFs. |
| frames[].red, green, blue, nir | Distinct spectral files for each date. The date in the Earth Search scene ID must match acquired. |
| frames[].cloud_mask | Binary cloud PNG, distinct from the transparent overlay. |
| frames[].image, valid, cloud | RGB preview, binary usable mask and transparent cloud overlay PNGs. |
| frames[].valid_fraction, cloud_fraction | Fractions of the entire tile. Shadows and nodata can make their sum below one. |
| overlays | Map each role to its cloud overlay path. Change layers arrive in Phase 2. |

Resolve all assets relative to case.json. Do not use a scene-wide cloud percentage as the tile validity fraction. No initial score, model confidence or decision follows from this manifest.

## Handoff checks

Run `python -m imagery.contract build/phase1/BR051/clear/case.json --index frontend/src/sites.json --verify-files` on a packaged July case. This also checks the shared label, UTC observation date, platform, tile, center inside the bounds, reported pixel counts and the SHA-256 digest of every layer. Omit --index for the separate installer sites. The digest inventory detects changes relative to the supplied manifest. Keep the original manifest from the producer for comparison.
