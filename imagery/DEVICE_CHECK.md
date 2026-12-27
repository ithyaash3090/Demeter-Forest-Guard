# Five-site device check

Use a separate physical computer for the second-device requirement. Record the
device type and date in the review notes. Running two viewport widths on the
same machine can identify layout bugs but cannot establish that another
device was used.

On that computer, use the release revision, the matching local imagery and
the normal imagery dependencies. Install Playwright and its Chromium browser.
Stage the reference using `python -m scripts.stage_frontend_previews`. Supply
an existing authorized Playwright session outside the repository if the
review desk requires sign-in. Keep that file private.

```sh
python -m scripts.check_device_layers https://TEAM_HOST build/device-check --storage-state PATH_TO_SESSION --width 390
```

Replace the origin and session path. Use a fresh output directory. For a
local rehearsal, omit the session option and use the loopback origin of the
running production build. The default browser is Chromium. Use
`--browser firefox` or `--browser webkit` with those engines installed.

For an independent check of the public PNGs, run the following without a
session. This compares decoded RGBA pixels, including transparency.

```sh
python -m scripts.check_device_layers https://demeter-forest-guard.vercel.app build/public-check --public-only
```

If a local image differs from the release, repeat with a fresh destination
and `--record-release` to isolate the published imagery for diagnosis. Inspect
`public.json` for changed files, counts and layers. This mode accepts different
RGB values and derived masks while checking scene identity, dimensions and
coverage. Do not use it as a substitute for approval. Pass that directory
as `--reference` to the authenticated check to test whether the UI actually
renders those published bytes. Compare the release against raw data separately.

The browser check allows only same-origin GET and HEAD requests. It walks the actual
date selectors, decodes each available overlay, compares its position with
the RGB image and checks downloaded bytes against the locally staged PNG.
Each layer is switched off before checking the next one. A mismatched source,
unavailable required layer or failed capture stops publication of the report.
The report includes tile screenshots, file digests and browser geometry.
It excludes session data and decision histories. Keep captures under build.

Compare the acquisition dates and overlay inventory before interpreting an
empty map. The baseline has no decline overlay. A fully hidden Xingu
follow-up has no heatmap. Fire detections depend on the available sample.
A successful run checks rendering and asset delivery only. Record missing
host access or missing device evidence as pending.
