# Five-site imagery sign-off

**Verified for the 27 December 2026 demonstration.** The public deployment, independent Linux check and local compact build agreed on all 54 decoded PNGs. The signed-in browser showed the correct Copernicus year for all 15 acquisitions at both widths. Each of the 18 available heatmap views visibly changed the RGB panel. Xingu C correctly withheld the comparison. The [external run](https://github.com/ithyaash3090/Demeter-Forest-Guard/actions/runs/52075440799/job/161019644166) records the release fingerprint. Recheck after any release change.

This covers imagery only. Two Chromium widths and an independent hosted Linux runner do not establish physical handset usability. Keep the human submission decision separate. Do not infer a legal violation from a difference map.

## Reproduce the report

Use the [source guide](SENTINEL.md) and [Tumucumaque audit](TUMUCUMAQUE.md) to prepare the indexed local data. The commands below assume the other three Phase 7 imagery tools are available together. Keep all outputs in a fresh ignored directory and complete the checks within two hours to avoid mixing rehearsals.

1. Stage the previews. Run `python -m scripts.check_device_layers https://demeter-forest-guard.vercel.app build/review/live --public-only` against the same dataset.
2. Run `python -m scripts.imagery_rehearsal https://demeter-forest-guard.vercel.app build/review/browser --login`. The prompt uses an in-memory session. Keep the imagery crops for contrast verification.
3. Run Public imagery access on GitHub. Verify the successful job and copy the JSON after IMAGERY_ACCESS into `build/review/external.json`. Check that its run ID matches the Actions URL. The offline command checks consistency of these files. It cannot authenticate a manually edited receipt.
4. Run `python -m imagery.final_review build/review/live build/review/browser build/review/external.json > build/review/signoff.json`. Check for exit code zero before using the report. The command rebuilds the local provenance and timing audit, replays the hosted overlays and reconciles the browser evidence.

The report includes 90 raster hashes, scene IDs, UTC acquisition times, SCL counts, grid metadata, display profiles and credits. Keep it with the corresponding release. The 2024 Hansen cutoff predates the Tumucumaque baseline. That historical chip cannot resolve the 2026 flags.

Contains modified Copernicus Sentinel data 2023, 2024, 2025, 2026. See the source guide for processing and redistribution details.
