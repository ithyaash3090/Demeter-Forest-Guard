# Five-site API handoff

Combine the four Phase 3 imagery PRs. Generate Phase 2 folders using the
packaged API case exporter in PR #31. Use cloudy C for para_hotspot_xingu
and clear C for BR051, BR012, BR021 and tumucumaque_pa.

```sh
python -m imagery.phase3 build/reviews build/phase3
```

The output contains an inventory and five verified directories and ZIPs.
Use the directory with backend.pipeline.ingest_packaged_imagery_bundle.
Provide a genuine source ID and independent alert date. Keep simulated
review reports in a disposable database. These bundles do not create
alerts, establish calibrated confidence or determine legality.

Each case links a B outline and NDVI heatmap. The layer index also links
a C heatmap where usable. The offline page retains its Phase 2 controls.
The frontend RGB difference preview uses a separate algorithm.

Context uses the existing local NASA FIRMS snapshots and GFW WDPA point
lookups. Only detections between A and C within 1 km of the tile qualify.
A point lookup cannot measure polygon overlap. A failed or empty lookup
remains unknown. The optional polygon argument accepts authorized WGS84
boundaries. Historical Hansen loss through 2024 cannot validate 2026
conditions. Reference counts use resampled pixels, not independent events.
Keep the bundles local and verify data permissions before sharing.
