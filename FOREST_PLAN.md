# Brazil forest-loss release plan

A case records evidence of possible forest conversion. Annual PRODES mapping, DETER observations and satellite acquisition times have distinct meanings. Keep the existing v1 checkpoint checks and visual fallback. Never turn an unverified estimate into a legal finding.

## 1. Establish defensible evidence

Bavan’s checks indicate local implementation for #151–154. See [test evidence and limitations](FOREST_REVIEW.md). GitHub review is separate.

- [x] Bavan | Align red, NIR, SWIR2 and SCL for the 102-site catalogue | Validate exact scenes, bounds, offsets and grid registration. Export NDVI, NBR and joint validity for A/B/C. Report any source gaps by date. Test nodata, shadows and zero denominators.
- [x] Bavan | Build dated forest baselines and independent Brazil clearing references | Download INPE PRODES history and Hansen canopy and loss windows. Exclude old clearing, water and non-forest. Preserve annual uncertainty, attribution and input hashes. Check overlap at BR051 and all ten July regions.
- [x] Bavan | Measure fire activity and protected-area intersections | Check FIRMS VIIRS and MODIS dates against the observation interval. Distinguish unknown coverage from zero. Clip conservation units and Indigenous lands separately. Include a positive and negative intersection test.
- [x] Bavan | Add same-orbit Sentinel-1 radar for clouded follow-ups | Acquire VV and VH terrain-corrected windows for held sites. Compare matching orbits and geometry. Test layover, no-data and unavailable pairs. Keep optical quality holds until radar validation.
- [x] Ithyaash | Import INPE DETER alerts and reconcile repeated observations | Store stable external IDs, class, source geometry, observation and fetch timestamps. Deduplicate refreshes, preserve revisions and test overlapping tiles and outage recovery.
- [x] Ithyaash | Connect authorized GLAD and RADD alert feeds | Record provider permissions and freshness. Normalize sensor dates, confidence classes and geometries. Replay overlapping events without inflating repeat scores. Handle unavailable credentials and test retries.

## 2. Establish forest specificity

- [x] Dwaragesh | Train a Brazil forest-loss detector with geographic holdouts | Target PRODES annual clearing within baseline forest. Exclude uncertain dates, prior losses and future features. Separate regions before sampling and report held-out precision, recall, IoU, area bias and the visual baseline. Keep this model separate from v1 and #143–#148.
- [x] Dwaragesh | Optional independent review of forest conversion | Obtain licensed reference samples and blinded second reviews covering seasonal crops, burns, regrowth and low cloud visibility. Record adjudication, disagreement and uncertain cases. Audit small clearings alongside #148.
- [x] Dwaragesh | Validate local calibration and release criteria | Evaluate reliability on unseen regions and seasons using only validation data to fit thresholds. Publish uncertainty, error slices, fallback policy and an immutable model card. Show case confidence only when calibration supports it. Keep raw scores labeled as such.
- [x] Dwaragesh | Recover and verify original Siamese v1 checkpoint | Obtain the training-machine artifact through approved storage. Verify the frozen SHA before loading, reproduce the benchmark and run browser mask checks. Preserve imagery-only mode when absent.

## 3. Deliver reviewer workflows

- [x] Ithyaash | Integrate forest evidence with case ranking and immutable reviews | Ingest versioned observations separately from model predictions. Recalculate usable counts, normalize missing factors, preserve earlier decisions and reject stale evidence. Test idempotent imports and concurrent saves.
- [x] Pranav | Display forest-only masks, denominators and alternative explanations | Show optical dates, eligible forest, loss area and persistence with a toggleable registered overlay. Explain exclusions and distinguish unobserved pixels from stable forest. Test all 102 sites on desktop and mobile.
- [x] Pranav | Add fire, protected land, radar and external alerts to case inspection | Display dated evidence with provenance, coverage gaps and independent toggles. Test cloud holds, conflicting sources and keyboard navigation. Hide unsupported claims.
- [x] Pranav | Export auditable forest reports and reviewer feedback | Include source IDs, acquisition dates, model version, uncertainty, exclusions and revision history in HTML and JSON. Verify offline report parity. Collect reviewer corrections separately from training labels.

## 4. Verify before release

- [x] Ithyaash | Operate refresh jobs and verify release readiness | Add resumable refresh, stale-feed alerts, secret isolation, backup restoration and rollback. Exercise all sites, test blocked sources, compare local and hosted checksums on an authorized staging host and obtain sign-off before deploying.

Existing work #143 through #148 covers the visual-change architecture, rare changes, crop augmentation, calibration, benchmark isolation and component matching. These remain separate from Brazilian forest-conversion validation. Work may proceed concurrently within each stage. Evidence integrity and internal evaluation checks remain required for promotion. Independent review is optional.
