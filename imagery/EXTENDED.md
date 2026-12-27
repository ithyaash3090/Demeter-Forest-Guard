# Optional Pará comparisons

After the [five-case setup](../README.md#local-dataset-setup-for-all-teammates), run these commands from the root. Build the frontend after staging and before the browser check.

```powershell
python -m scripts.stage_frontend_previews
npm --prefix frontend run build
python -m scripts.check_review --require-images
python -m imagery.extended_sites
```

Open `build/phase6/para/index.html` in a modern browser with CSS :has support. Keep the two image folders beside the page. Use the checkboxes to compare each mask against its own date. For another run choose a new directory with `--output build/phase6/para-second`. This workflow does not change the production catalogue, release package, decisions or scores.

The command replays all five primary cases, checking scene IDs, registration and overlay pixels. Xingu C must still be obscured. A missing comparison, a shifted tile or an unexpected visibility hold stops generation. The browser check above exercises the review flow separately. The export requires the installer’s A_before, B_alert and C_clear records for both additional sites. It never switches to a cloudy alternative to fill a gap.

| Site | A | B | C | Initial / visible / persistent |
| --- | --- | --- | --- | --- |
| Northern Pará | 2025-10-17 | 2026-09-15 | 2026-11-24 | 0 / 0 / 0 |
| Itaituba | 2025-10-07 | 2026-09-22 | 2026-11-21 | 581 / 581 / 9 |

These local results use the default uncalibrated RGB difference threshold of 0.5. No initial flags leaves persistence undefined and review open. Itaituba has 572 flags below threshold on C. That does not prove recovery or justify dismissal. Check seasonality, visibility and later imagery. The inventory records the five primary replay results and optional site bounds, registration, counts and SHA-256 hashes. Each optional site's previews.json contains the acquisition IDs and times. No confirmed incident dates or ground truth labels are supplied.

Contains modified Copernicus Sentinel data 2025, 2026. Source imagery comes from the installer’s Earth Search L2A windows. The optional page includes rendered Sentinel derivatives only. Keep the attribution when sharing. Raw data and generated files stay outside Git.
