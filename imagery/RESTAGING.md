# Replacing local evidence

Run `python -m scripts.stage_frontend_previews` before building. Stage into an idle checkout. A single writer publishes the index last and rolls back completed replacements on ordinary I/O errors. A concurrent reader can still see intermediate files, so build only after the command succeeds. After an interrupted process rerun the command before deployment.

The generated namespace covers dated A/B/C RGB, cloud, heatmap, outline, fire and follow-up PNGs. Keep custom edits outside it. RGB-only staging retires previous overlays. Archive validity masks and unrelated files are preserved. Each new index lists SHA-256 digests of its PNGs. Release packaging validates them while copying. Older archive manifests without hashes remain compatible.

Run `python -m imagery.layer_replay frontend/public/evidence` to detect shifted images and mismatched overlay pixels. The release configuration requires cache revalidation on evidence requests after the next deployment. Previously cached pages may need a reload.
