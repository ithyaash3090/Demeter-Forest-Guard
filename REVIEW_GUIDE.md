# Forest Guard reviewer guide

Use the [team sign-in](https://demeter-forest-guard.vercel.app/api/login) for the shared demo. Use fictional reviewer names and simulated decisions. Anyone with team access can see the history. Rehearse against the disposable local database when you need an empty timeline.

## Review a case

1. Choose a pin or queue row. For keyboard review, Tab to the search field and type a site ID. Press Enter on a unique match or focus a queue row and press Enter. Tab moves to the acquisition controls.
2. Confirm the case ID and evidence version. Expand **Source details** for satellite scene IDs. Compare the reported alert date with the acquisition dates. One case can contain several reports.
3. Compare the same landmark in A, B and C. Use the arrow keys to switch dates and Space to toggle a layer. Hide the heatmap to check the original image. A bright patch identifies an RGB difference. It gives no probability of logging.
4. Expand **Evidence quality and priority**. Check coverage before interpreting persistence. If 100 pixels were flagged and only 60 are visible in C, then 54 persistent pixels give 90% persistence but only 60% coverage. The case needs clearer imagery. An empty initial mask leaves the case open. The RGB preview counts and the seeded API metrics are separate examples.
5. Read the priority breakdown. Missing context can reduce the available points. For example, 71 of 90 available points scales to 78.9 of 100. Missing visibility can block ranking altogether. Leave unavailable confidence unknown.
6. Enter a reviewer, action and reason. Notes are optional. Save once, then verify the new history entry before changing sites. Switching sites can discard unsaved form values.
7. Open **Preview report**. Compare HTML and JSON against the timeline, including prior entries, timestamps, reasons and evidence versions. Download both formats. Close and reopen the preview after another save to refresh the snapshot.

## Find a case without losing your place

Type a site ID, label or title in **Find a case**. Use the filter beside search to narrow the matches by queue. Scroll within the results to see later cases. Rank numbers keep their original positions. If you see **Selection outside results**, your selected case and draft are still open. **Clear filters** restores the list and returns focus to the search field.

On the map, zoom and pan to inspect a boundary. Rotating or resizing the screen preserves the view of the selected site. Choose **All sites** to fit the whole set again. Press Escape to close a report and return to **Preview report**.

## Recover from a problem

| Symptom | Action |
| --- | --- |
| Sample placements or unavailable source reports | Check team sign-in, then retry queues and case data. Avoid recording a decision against sample placements. |
| Map tiles missing | Use the review queue or the fallback site menu if the queue is offline. |
| Missing follow-up or image mismatch | Keep the alert open. Request clearer imagery or correct the evidence index before reviewing. |
| Save outcome unclear or another reviewer changed the history | Reload the same case and read the last entries before retrying. This prevents duplicate decisions. |
| Export blocked | Reload and compare the evidence version and history. Keep the earlier downloaded report separate. |

## Five-minute presenter notes

| Time | What to do | What to explain |
| --- | --- | --- |
| 00:00 | Open BR051. Compare the field edge in all three images and toggle the outline. | Crops and grasses affect vegetation share. The drop alone cannot identify forest loss. |
| 00:50 | Switch to BR012. Toggle B heatmap, then C outline. Save a simulated escalation. | Ask for field verification along the boundary. Show the saved reason and timestamp. |
| 02:10 | Select Xingu and switch from September to December. Turn on the cloud mask. | The follow-up fails the visibility gate. The case stays unranked and persistence is unavailable. |
| 03:05 | Open BR021, source FG-02. Show both reports. Monitor first, then simulate a dismissal with the reason “Change outside the grove”. | The reports are about 240 m and six days apart. The second decision preserves the first. Point out both entries in JSON and HTML. |
| 04:05 | Compare Tumucumaque with the October 2026 follow-up. Finish on the report benchmark. | The Hansen reference ends in 2024. On 53 held-out Forest-Change pairs, pixel IoU was 0.116 for RGB and 0.165 for Siamese U-Net. Those results do not establish accuracy in Brazil. |

## Reproduce the walkthrough and checks

Follow the [local setup](README.md#compare-three-dates-locally), stage all five sites and run the production build before the browser checks. Run from the repository root in the Python environment with Playwright installed.

```sh
python -m playwright install chromium firefox webkit
python -m scripts.check_review --require-images
python -m scripts.record_walkthrough --rehearse
python -m scripts.record_walkthrough
```

The recorder starts its own server and database. Keep the silent captioned WebM in the ignored build directory. For a video alone, run `python -m scripts.check_walkthrough build/your-file.webm` with FFmpeg on PATH.

For the final submission use `python -m scripts.audit_demo build/walkthrough-YYYYMMDD-HHMMSS` with the actual recording directory. Keep `Demeter.webm`, `BR021.html` and `BR021.json` together. The audit reads the HTML in an offline browser with JavaScript disabled, checks it against the saved JSON and verifies public access to the login page and five manifests. Anonymous requests for the queue and report must return HTTP 401. Keep the team key and review files out of public links.

The audit fully decodes the recording and refreshes `chapters.png` in that directory. Inspect the chapter sheet for clipping, legible dates, visible layers and both report formats. The duration check alone cannot verify these details.

Run the five-case check before the expanded queue test. The checks below use a local server or a separate test bundle and leave the shared demo history untouched.

| Check | Scope |
| --- | --- |
| `python -m scripts.check_navigation` | Queue focus, repeated activation, pan on resize and overview reset. |
| `python -m scripts.check_browsers` | Chromium phone and WebKit tablet emulation, Firefox desktop, independent databases, touch rotation, reload and handovers. |
| `python -m scripts.check_expanded_queue` | Separate 300-row synthetic UI fixture at four widths. Run after the five real site IDs pass. No expanded imagery or API performance claim. |

### Independent verification

The Windows checks use Chromium, Firefox and WebKit. Phone and tablet profiles emulate touch and rotation. The [independent Linux run](https://github.com/ithyaash3090/Demeter-Forest-Guard/actions/runs/52046598355) used Chromium on a GitHub-hosted machine with a fresh SQLite database. It checked five queue placements, keyboard review at 320 px, two ordered saves, HTML and JSON, and a fresh browser after a server restart. The Linux run uses acquisition metadata without downloading satellite previews. Check image alignment with the staged local files.

### Physical device sign-off

Still pending. Open the team sign-in from a second physical device. Record the device, OS, browser, date and deployed revision. Check all five IDs, each acquisition and overlay alignment in both orientations. Confirm the Xingu hold and Tumucumaque open review. Reopen BR021 and compare its existing timeline with both downloads. Avoid creating extra reviews in the shared demo. Record any clipping, missing assets or mismatches before signing off.

## Frontend release check

The [team demo](https://demeter-forest-guard.vercel.app/) passed frontend verification on 27 December 2026. The deployed script and stylesheet matched the production build at `40472f1` including the field-review updates. The queue contained all 102 indexed sites exactly once. A fresh signed-in Chromium session at 390 × 844 verified the five case placements, acquisition dates, aligned layers and report previews. A separate browser session simulated a 503 response and retained site navigation without showing placeholder ranks or enabling saves. Physical phone testing remains separate.

To repeat the read-only check, build the frontend with the committed lockfile, install Playwright and Chromium, and run the following from the repository root. Keep the key file outside the repository.

```sh
python -m scripts.check_release_ui --team-key-file /path/to/team-key.txt
```

The timed local rehearsal used a disposable database. The 300.16-second rehearsal recording from #109 showed all five chapters, both simulated BR021 decisions and both export formats. The twelve sampled frames and offline downloads were checked with the [submission audit](scripts/audit_demo.py). Rehearsal SHA-256 is `88119707a319ab4e01af10417aab04b8432fadd494f0363d1d776acd18124e7b`. Re-record and repeat the audit if the demo changes. Team submission and release tagging remain with the lead.
