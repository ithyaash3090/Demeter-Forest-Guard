# Live imagery rehearsal

Install the [browser prerequisites](../README.md) and run the following commands from the root with a fresh output path.

```powershell
python -m scripts.record_walkthrough --rehearse
python -m scripts.imagery_rehearsal https://demeter-forest-guard.vercel.app build/host-rehearsal --login
```

The first command uses a disposable local database. The second prompts privately for the team key and permits only same-origin reads after sign-in. No browser state is written. For an already running local production build use the loopback origin and omit the login flag.

Each run checks A, B, C and the return to A at widths of 390 and 1280 CSS pixels. It verifies the displayed credit year, selected control, image URL, baseline bytes and removal of the previous overlay. A has no heatmap control. Xingu C keeps the control disabled. The other nine comparisons at each width must show a registered heatmap and the raw difference explanation.

Compare the paired RGB and heatmap crops in each width folder. The JSON records a count of pixels whose largest channel difference is at least 12 of 255. A minimum of 0.1% of the rendered region catches blank or effectively invisible layers in these cases. This engineering check cannot establish accessibility or forest loss. An incomplete run leaves no final JSON. Both widths can run on the same machine.
