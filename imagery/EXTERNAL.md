# Public imagery verification

Run `python -m scripts.external_imagery` with Pillow installed. The Public imagery access workflow runs the same command on an independent GitHub-hosted Ubuntu machine for changes to the check. After merge it can also be dispatched manually. No authentication to Demeter is involved.

The command reads the deployment HTML and checks its same-origin application module for the Sentinel credit. It validates the five case manifests against the shared acquisition index and checks all 54 dated PNGs, including 15 cloud masks. Redirects, unexpected MIME types, changed dimensions and modified pixels fail the check.

For an approved release change, restage and replay the five sites first. For each referenced file, hash its decoded RGBA bytes with SHA-256. Use the relative site ID and filename separated by a slash as the dictionary key and the lowercase hexadecimal digest as the value. Hash the UTF-8 bytes of Python's `json.dumps(dictionary, sort_keys=True)`. Review differences before updating EXPECTED. Never bless a fingerprint solely because production returned it.

The successful job prints IMAGERY_ACCESS followed by JSON. Retain this JSON with the workflow run URL and signed-in rehearsal evidence. The module check establishes that attribution text shipped. Verify the rendered credit year during the authenticated walkthrough. A Linux runner establishes access from a separate machine. Mobile usability still requires a handset check.
