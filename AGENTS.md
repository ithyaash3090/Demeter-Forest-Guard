# Demeter working context

Read README.md for the review flow and ROADMAP.md for team deadlines, demo sites and acceptance tests. The first working slice is one case with three images, a saved review and a reproducible export. Preserve an RGB fallback if training is unavailable.

## Ownership and interfaces

- Bavan owns imagery preparation and quality checks in imagery/. Start with BR051. The local demos are generated fixtures, not satellite observations.
- Ithyaash owns grouping, final ranking, FastAPI and SQLite. The imagery state is a quality gate only. Share raw counts so the API can check its own calculations.
- Pranav owns the UI, export presentation and walkthrough. Agree on case IDs, asset URLs and layer alignment before changing the manifest.
- Dwaragesh owns change scores, thresholds and calibration. Never present a raw score as calibrated confidence.

## Working rules

Use small feature branches. Keep credentials, downloaded scenes and generated builds out of Git. Preserve existing team edits. Document any new dataset's attribution, dates and permitted use. Keep simulated decisions separate from observed facts. Legal conclusions require external evidence.

Run the README commands before handoff, plus git diff --check. Run actionlint when editing Actions. Add tests with changes to mask math and case format. Check the generated case against imagery/README.md. When API and UI entry points land, add their actual test and build commands to CI and update this file.

The React app lives in frontend/. From that directory run `npm ci`, then `npm run lint`, `npm run typecheck`, `npm test` and `npm run build`. The CI Quality Check detects these scripts. The shared site index in frontend/src/sites.json describes acquisition metadata only. Keep it aligned with the imagery handoff.

The FastAPI backend lives in backend/ (`backend/app.py`, `backend/models.py`, `backend/schema.sql`, `backend/requirements.txt`). Install with `pip install -r backend/requirements.txt` and run tests with `python -m unittest discover -s tests -v`.

Keep source IDs, alert dates, image dates and evidence versions distinct. A later decision must preserve the earlier reviewer, timestamp, reason and evidence. Never auto-dismiss an alert based on a missing image or an empty mask.
