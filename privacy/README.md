# Share a reduced case summary

Download a case handover as JSON. From the repository root, run

```sh
python -m privacy.report handover.json build/public-copy
```

Open `summary.html` and inspect `summary.json` in the new directory. The command
leaves the original alone and refuses to reuse an existing directory. It works
offline with the Python standard library.

The default public profile omits coordinates. Add `--profile regional` only
when approximate location is appropriate. It includes both coordinates rounded
to one decimal place when available. Both profiles replace reviewer names
with aliases scoped to one report and omit identifiers, timestamps, imagery,
free text, attribution records and unknown metadata. The output is a derivative
summary. Keep the original privately for evidence verification.

A distinctive score, decision sequence or approximate location may still identify
a site. Check both files before distribution. The tool does not publish anything.
