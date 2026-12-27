import { disposition, type Prediction, type Run } from "./predictions";
import { sites, type SiteId } from "./sites";

export function percent(ratio: number | null) {
  if (ratio === null) return "Unavailable";
  if (ratio > 0 && ratio < 0.001) return "<0.1%";
  if (ratio > 0.999 && ratio < 1) return ">99.9%";
  return ratio.toLocaleString("en", { style: "percent", maximumFractionDigits: 1 });
}

export const hectares = (value: number | null) => value === null ? "Unavailable" :
  `${value.toLocaleString("en", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} ha`;

function interpretation(entry: Prediction) {
  const c = entry.counts;
  if (c.usable_ab / c.total < 0.7) return "Clearer imagery needed. Less than 70% of the initial comparison is usable.";
  if (!c.flagged) return c.changed_ac
    ? "Change appears only at follow-up. A later image is needed to assess persistence."
    : "No initial changes crossed the threshold. The case stays open because the detector can miss changes.";
  if (c.visible / c.flagged < 0.7) return "Clearer imagery needed. Fewer than 70% of the original flags can be checked at follow-up.";
  if (!c.persistent) return "None of the visible initial changes persisted. Any follow-up flags are in other locations.";
  return `${percent(c.persistent / c.visible)} of visible changes persisted. A field review can help distinguish forest clearing from seasonal changes.`;
}

export const priorityNote = "Priority uses the average score of flagged pixels at B (30 points), persistence (30) and visible flags (20, capped at 500 pixels). The total is scaled from 80 to 100. Repeat reports and protected-area overlap are unavailable.";

interface Quality {
  usable_fraction?: number;
  cloud_fraction?: number;
}

function fraction(value?: number) {
  return typeof value === "number" && value >= 0 && value <= 1 ? value : null;
}

export function modelReport(id: SiteId, run: Run, series?: readonly Quality[]) {
  const entry = run.sites[id];
  const { total, flagged, visible, persistent, usable_ab, usable_ac, changed_ac } = entry.counts;
  const area = (pixels: number, valid: number) => valid && entry.pixel_area_m2 === 100 ? pixels / 100 : null;
  const { latitude, longitude } = sites[id];
  return {
    case_id: id, evidence_version: entry.version, latitude, longitude, frames: entry.frames,
    image_quality: entry.frames.map(({ role }, i) => ({ role,
      usable_fraction: fraction(series?.[i]?.usable_fraction), cloud_fraction: fraction(series?.[i]?.cloud_fraction) })),
    model: run.model, model_sha256: run.model_sha256, dataset_revision: run.dataset_revision,
    calibration: run.calibration, threshold_on_calibrated: run.threshold_on_calibrated,
    archive_sha256: run.archive_sha256, threshold: run.threshold, threshold_source: run.threshold_source,
    confidence_available: false, rgb_sha256: entry.images, mask_sha256: entry.masks,
    width: entry.width, height: entry.height, pixel_area_m2: entry.pixel_area_m2 ?? null,
    counts: { ...entry.counts, flagged: usable_ab ? flagged : null,
      changed_ac: usable_ac ? changed_ac : null, persistent: visible ? persistent : null },
    coverage_ab: usable_ab / total, coverage_ac: usable_ac / total,
    visibility: flagged ? visible / flagged : null, persistence: visible ? persistent / visible : null,
    flagged_ha: area(flagged, usable_ab), changed_ac_ha: area(changed_ac, usable_ac),
    persistent_ha: area(persistent, visible), state: disposition(entry),
    screening: entry.screening ?? null, interpretation: interpretation(entry),
    scope: "Predicted image change only. Crops, lighting and seasonal differences can trigger flags. Forest loss requires independent verification.",
  };
}

export function modelHtml(report: ReturnType<typeof modelReport>) {
  const escapeHtml = (text: string) => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  const c = report.counts;
  const score = report.screening?.priority;
  const rows = [
    ["Investigation priority", score == null ? "Unranked" : `${score.toFixed(1)} / 100`],
    ["Usable A and B", percent(report.coverage_ab)],
    ["Flagged at B against A", `${c.flagged ?? "Unavailable"} pixels · ${hectares(report.flagged_ha)}`],
    ["Usable A and C", percent(report.coverage_ac)],
    ["Flagged at C against A", `${c.changed_ac ?? "Unavailable"} pixels · ${hectares(report.changed_ac_ha)}`],
    ["Original flags visible at C", percent(report.visibility)],
    ["Persistent among visible flags", `${percent(report.persistence)} · ${hectares(report.persistent_ha)}`],
  ];
  return `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
  <title>Demeter · ${escapeHtml(report.case_id)}</title>
  <style>body{max-width:46rem;margin:auto;padding:5%;color:#113f32;font:16px/1.55 system-ui;overflow-wrap:anywhere}
  table{width:100%;border-collapse:collapse}th,td{text-align:left;border-bottom:1px solid #cedbd4;padding:10px 0}small{color:#425b50}</style>
  <h1>Demeter · ${escapeHtml(report.case_id)}</h1><p>Evidence v${report.evidence_version} · ${report.latitude}, ${report.longitude}</p>
  <h2>${escapeHtml(report.interpretation)}</h2><p>${escapeHtml(report.scope)}</p>
  <table>${rows.map(([label, value]) => `<tr><th>${label}</th><td>${escapeHtml(value)}</td></tr>`).join("")}</table>
  ${score == null ? "" : `<p>${priorityNote} Priority sets review order. It does not measure confidence.</p>`}
  <h2>Sentinel-2 observations</h2>${report.frames.map((f, i) =>
    `<p>${escapeHtml(f.role)} · ${escapeHtml(f.acquired)} · ${escapeHtml(f.stac_id)}<br>
    Cloud cover ${escapeHtml(percent(report.image_quality[i].cloud_fraction))} · Usable tile ${escapeHtml(percent(report.image_quality[i].usable_fraction))}</p>`).join("")}
  <small>Modified Copernicus Sentinel data · ${escapeHtml(report.model)} · Threshold ${report.threshold}<br>
  Model SHA-256 · ${escapeHtml(report.model_sha256)}</small></html>`;
}
