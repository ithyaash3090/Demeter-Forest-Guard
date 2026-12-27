# Five-case imagery release

Run these commands from the repository root with the imagery and API
dependencies installed. Start with the Phase 3 inventory and its five ZIPs
under `build/merged-verified` and the matching Phase 1 source folders under
`build/phase1`. Substitute your own input directories as needed. The delivery
and release destinations must be new directories outside the source trees.

```sh
python -m imagery.delivery build/merged-verified build/phase1 build/phase4/cases
python -m imagery.reload_check build/phase4/cases
python -m imagery.freeze create build/phase4/cases build/phase4/release
```

1. Open `build/phase4/cases/index.html` offline. Each site includes three
   dated frames, a reviewer view, an ingestible case and a provenance payload.
   Delivery checks decoded imagery and classification masks against the source.
   It rebuilds all eight spectral rasters per site and compares pixel values,
   validity, scene tags and georeferencing.
   Xingu has no observed follow-up pixels. Its absent C heatmap means the
   change could not be measured. It does not establish recovery or clearing.
2. Inspect the reload check output for five sites and two decisions per site.
   The check uses simulated reports and decisions in a temporary SQLite
   database. It compares acquisition metadata, overlay paths and geographic
   bounds across fresh API instances and HTML and JSON exports. It also checks
   local layer and metadata hashes after every round. Each accepted decision
   is followed by a simulated stale save that must return HTTP 409 and leave
   the timeline unchanged. Save any logs outside the cases directory.
3. Creation validates the catalog and case references, then writes a ZIP,
   `freeze.json` and `SHA256SUMS`. The ZIP name identifies its manifest.
   Keep a trusted copy of the printed SHA-256 separately. Before extracting,
   substitute the actual path and trusted digest below.

```sh
python -m imagery.freeze verify PATH_TO_ZIP EXPECTED_SHA256
python -m imagery.freeze install PATH_TO_ZIP EXPECTED_SHA256 build/phase4/installed
```

Verification checks the complete ZIP digest, member names and every listed
file digest. Installation checks the staged files and site references again
before publishing a new directory. The archive inventory stays in the ZIP.
Open the printed path for offline review. Keep generated evidence and QA logs
out of Git. Rebuild from source if the catalog or any layer changes.
