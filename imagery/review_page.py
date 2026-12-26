"""Offline review with optional local cell inspection and note export."""

import json
from html import escape


def percent(value):
    return "Unknown" if value is None else f"{value:.1%}"


def area(value):
    return "" if value is None else f" · {value:,.2f} ha"


def inspector(cells):
    if not cells:
        return ""
    payload = json.dumps(cells, allow_nan=False).replace("<", "\\u003c")
    return f"""
<section id="inspector" hidden>
  <div class="toolbar">
    <label for="cell">Inspect a cell</label>
    <select id="cell"><option value="">Whole tile</option></select>
    <button id="obscured">Most hidden candidates</button>
    <button id="changed">Most persistent pixels</button>
    <a href="cells.geojson" download>All cells</a>
  </div>
  <small>Select a patch on the image or choose a cell. Columns run west to east, rows north to south.</small>
  <div id="local" hidden>
    <div aria-live="polite">
      <h2 id="location"></h2><div id="scene"></div>
      <div class="stats">
        <div>A/B usable<b id="ab"></b><span id="ab-count"></span></div>
        <div>Follow-up coverage<b id="follow"></b><span id="follow-count"></span></div>
        <div>Persistence<b id="persistent"></b><span id="persistent-count"></span></div>
      </div>
      <strong id="why"></strong><p id="hidden-reasons"></p>
    </div>
    <label for="note">Reviewer note</label>
    <textarea id="note" maxlength="2000" rows="2" placeholder="What needs a closer look?"></textarea>
    <button id="export-cell">Save cell and note as GeoJSON</button>
    <small>Notes stay in this tab until you export. Reloading clears drafts. This does not record a decision.</small>
  </div>
</section>
<script type="application/json" id="cell-data">{payload}</script>
<script src="inspector.js" defer></script>"""


def page(report, cells=None):
    metrics = report["metrics"]
    grid = report["grid"]
    title = escape(report["case_id"])
    reasons = " ".join(metrics["hold_reasons"])
    status = {"eligible": "Ready for review", "open_review": "Open review",
              "needs_clearer_imagery": "Needs clearer imagery"}[metrics["imagery_state"]]
    labels = {"A": "Baseline", "B": "Observation", "C": "Follow-up"}
    explanations = {
        "A": "Blue traces the later B footprint for comparison only.",
        "B": "Amber marks pixels with a baseline NDVI of at least 0.45 and a drop of at least 0.20.",
        "C": "Pink marks initial candidates that remain changed where the follow-up is usable.",
    }
    panels = []
    controls = []
    for role, label in labels.items():
        frame = report["frames"][role]
        date = escape(frame["acquired"])
        coverage = frame["coverage"]
        controls.append(f'<label for="view{role}">{role} · {label}<small>{date}</small></label>')
        panels.append(f"""
        <article class="panel {role}">
          <div class="tile">
            <img src="{role}/image.png" alt="{date} Sentinel-2 true colour">
            <img class="outline" src="{role}/outline.png" alt="Change outline">
            <img class="weather" src="{role}/obscured.png" alt="Cloud and shadow">
          </div>
          <section>
            <small>ACQUISITION {role} / {date}</small>
            <h2>{label}</h2>
            <code>{escape(frame["stac_id"])}</code>
            <dl>
              <dt>Usable scene classes</dt><dd>{percent(coverage["usable"]["fraction"])}</dd>
              <dt>Cloud · white</dt><dd>{percent(coverage["cloud"]["fraction"])}</dd>
              <dt>Shadow · purple</dt><dd>{percent(coverage["shadow"]["fraction"])}</dd>
              <dt>Other excluded</dt><dd>{percent(coverage["other"]["fraction"])}</dd>
            </dl>
            <p>{explanations[role]}</p>
            <a href="{role}/outline.geojson">GeoJSON</a> · <a href="ndvi_{role}.tif">NDVI GeoTIFF</a>
          </section>
        </article>""")
    hidden = report["outlines"]["C"]["unobserved_initial_pixels"]
    scale = ("Areas are projected pixel estimates." if report["pixel_area_m2"] is not None
             else "Area withheld because ground scale could not be verified.")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title} · Forest Guard</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#eef2ea;color:#132e29;font:16px/1.5 system-ui}}
main{{width:min(960px,94%);margin:32px auto}} header,.controls,.stats{{display:flex;gap:12px;flex-wrap:wrap}}
header{{align-items:center;justify-content:space-between}} h1,h2,p{{margin:6px 0 14px}}
h1{{font-size:clamp(24px,4vw,40px);overflow-wrap:anywhere}} small{{display:block;letter-spacing:.05em}}
label,.stats div,section{{padding:14px 18px;border-radius:10px;background:white;flex:1}}
.controls label{{cursor:pointer;font-weight:650}} label small{{font-weight:400}}
input[type=radio]{{position:absolute;opacity:0}} input[type=checkbox]{{accent-color:#146650;margin:20px 6px}}
input[type=checkbox]+label{{background:none;padding:0 8px 0 0;cursor:pointer}}
#viewA:checked~.controls [for=viewA],#viewB:checked~.controls [for=viewB],
#viewC:checked~.controls [for=viewC]{{background:#124a40;color:white}}
#viewA:focus-visible~.controls [for=viewA],#viewB:focus-visible~.controls [for=viewB],
#viewC:focus-visible~.controls [for=viewC]{{outline:3px solid #b76100}}
.panel{{display:none;grid-template-columns:1.25fr 1fr;gap:16px}}
#viewA:checked~.A,#viewB:checked~.B,#viewC:checked~.C{{display:grid}}
.tile{{display:grid;align-self:start}} img{{grid-area:1/1;width:100%;border-radius:10px}}
#change:not(:checked)~.panel .outline,#cloud:not(:checked)~.panel .weather{{visibility:hidden}}
dl{{display:grid;grid-template-columns:1fr auto}} dd{{font-weight:bold;text-align:right}}
code{{overflow-wrap:anywhere}} a{{color:#116255}} .stats{{margin:16px 0}}
.stats b{{display:block;font-size:24px}} footer{{border-top:1px solid #afbbb2;padding-top:14px}}
.interactive .tile{{position:relative;cursor:crosshair}}
.mark{{position:absolute;pointer-events:none;outline:2px solid white;box-shadow:0 0 0 4px #102c26}}
#inspector{{margin:16px 0}} #inspector label{{padding:0;flex:none;font-weight:650}}
.toolbar{{display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
button,select,textarea{{font:inherit;padding:8px 12px;border-radius:7px;border:1px solid #91aaa2}}
button{{background:#124a40;color:white;cursor:pointer}}button:disabled{{background:#546762;cursor:default}}
textarea{{display:block;width:100%;margin:8px 0;resize:vertical}}
#local{{margin-top:14px;border-top:1px solid #afbbb2}}#local .stats div{{background:#eef2ea}}
#inspector small{{margin-top:9px;letter-spacing:normal}}
@media(max-width:700px){{.panel{{grid-template-columns:1fr}}label,.stats div{{padding:9px}}}}
</style></head><body><main>
<header><div><small>DEMETER / FOREST GUARD</small><h1>{title}</h1></div><strong>{status}</strong></header>
<p>{escape(reasons)}</p>
<input type="radio" name="date" id="viewA"><input type="radio" name="date" id="viewB" checked>
<input type="radio" name="date" id="viewC"><div class="controls">{''.join(controls)}</div>
<input type="checkbox" id="change" checked><label for="change">Change outline</label>
<input type="checkbox" id="cloud" checked><label for="cloud">Cloud and shadow</label>
{''.join(panels)}
{inspector(cells)}
<h2>Whole tile</h2>
<div class="stats">
<div>A/B usable tile<b>{percent(metrics["coverage_ab"])}</b>{metrics["flagged"]:,} flagged{area(report["flagged_hectares"])}</div>
<div>Follow-up coverage<b>{percent(metrics["coverage_followup"])}</b>{hidden:,} hidden candidates</div>
<div>Persistence<b>{percent(metrics["persistence"])}</b>{metrics["persistent"] or 0:,} observed{area(report["observed_persistent_hectares"])}</div>
</div>
<p>Persistence uses only visible candidates. A hidden pixel cannot establish recovery.
Vegetation change alone cannot establish cause or legality. {scale}</p>
<footer>{escape(grid["crs"])} · {grid["size"][0]} × {grid["size"][1]} pixels ·
<a href="review.json">Evidence manifest</a><small>{escape(report["attribution"])}</small></footer>
</main></body></html>"""
