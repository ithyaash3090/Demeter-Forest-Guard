# Reproducing the Sentinel-2 evidence

Use this guide for the five walkthrough cases. A release built from the full Brazil archive may use different prepared PNGs. Keep its manifest alongside that release. The procedure below describes the smaller Earth Search and installer downloads.

## From catalogue to review

1. Install the [imagery dependencies](requirements.txt) and follow the [Brazil setup](../README.md#local-dataset-setup-for-all-teammates) and [July download](JULY.md). Keep the local datasets outside version control.
2. Run `python -m imagery.provenance_report > sources.json` in the repository root. Store the result with local evidence outside Git. The report is deterministic for the same files and metadata. It reads six source rasters per acquisition and records their SHA-256 hashes. Compare with an independently retained copy on rerun. An initial hash alone cannot authenticate the upstream source.
3. Match each displayed label to the catalogue ID, platform, tile and UTC day. July labels can use a different time within the same day. The timestamp in the report comes from the catalogue. Keep any incident report date separately. The installer provides the mapping for chips without scene tags.
4. Verify the site falls inside the projected grid and all six files share one north-up transform across A/B/C. Use the [alignment procedure](PHASE1.md) for source preparation. Never fix mismatched extents by stretching an overlay. Grid agreement still allows subpixel offsets.
5. Stage with `python -m scripts.stage_frontend_previews`. Run `python -m imagery.layer_replay frontend/public/evidence` before building. Replay checks integer shifts and reconstructs browser masks. The separate [NDVI workflow](PHASE2.md) uses the science bands.

| Site | Baseline A | Comparison B | Follow-up C | Side in pixels |
| --- | --- | --- | --- | --- |
| BR051 | 2023-07-12 | 2024-07-21 | 2025-07-21 | 256 |
| BR012 | 2023-07-17 | 2024-07-21 | 2025-07-13 | 256 |
| BR021 | 2023-07-19 | 2024-07-18 | 2025-07-13 | 256 |
| Xingu | 2025-08-12 | 2026-09-14 | 2026-12-08 | 512 |
| Tumucumaque | 2025-08-18 | 2026-10-20 | 2026-10-25 | 512 |

## What changes in preprocessing

The downloader uses bilinear sampling for continuous values and nearest neighbour for the scene classification layer (SCL). The 10 m output grid does not add detail to coarser classifications. A chip is a review window. It cannot define a property line, permit area or precise loss polygon.

- B02, B03, B04 and B08 hold blue, green, red and near infrared digital numbers. Verify scale and additive offsets against source metadata before using a different provider. For the offset-corrected inputs, NDVI is (B08 − B04) / (B08 + B04). Exclude nonpositive inputs and invalid classes. Preserve missing values.
- The July browser view maps B04/B03/B02 to red/green/blue, clips at 2500 and applies exponent 2/3. Xingu and Tumucumaque use the supplied visual composite. Display RGB distances depend on this choice. The heatmap is an uncalibrated visual comparison.
- SCL 4–7 count as usable under the project convention, including unclassified pixels. Cloud classes are 8–10. Shadows, dark areas, snow, defects and missing values are excluded. A clear-looking pixel can still be unusable.
- Check joint A/B visibility across the tile and follow-up visibility among initial flags. Hold below 70% coverage or when required inputs are missing. When A/B coverage is sufficient and there are no initial flags, retain open review. The clouded Xingu C has no usable change comparison. Never substitute a clearer C silently.
- Report hectares only for a verified metric grid and a defined mask. At 10 m a cell represents 0.01 ha on the grid. A spectral change alone cannot distinguish seasonal variation, fire, harvest, misregistration or illegal activity.

## Credit and redistribution

The [Copernicus Sentinel legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) permits reuse and modification subject to its conditions. Keep the following acknowledgement with these cropped, resampled and rendered derivatives.

> Contains modified Copernicus Sentinel data 2023, 2024, 2025, 2026.

For individual frames use the year printed in the report. For a comparison credit all contributing years. Retain the source and processing details in exports. Avoid suggesting endorsement. This notice covers the Sentinel inputs only. Check separate terms for fire feeds, boundaries, Hansen layers and basemaps before sharing any combined product.
