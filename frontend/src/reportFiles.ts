import { type CaseRecord, fetchCase, parseCase } from "./caseApi";
import { queues } from "./cases";
import { actions, type Decision, historyFor, sameHistory } from "./decisions";

export interface ReviewerFeedbackEntry {
  feedback_id: number;
  case_id: string;
  evidence_version: number;
  reviewer: string;
  classification: string;
  notes: string;
  not_training_label: boolean;
  created_at: string;
}

export interface Report {
  exported_at: string;
  case: CaseRecord;
  decision_history: readonly Decision[];
  model_version?: string | null;
  uncertainty_summary?: string | null;
  exclusions?: readonly string[];
  reviewer_feedback?: readonly ReviewerFeedbackEntry[];
  benchmark?: {
    dataset_id: string;
    dataset_revision: string;
    split_counts: { test: number };
    scope_limitation: string;
    limitations: string[];
    models: {
      model_version: string;
      decision_threshold: number;
      iou: number;
      precision: number;
      recall: number;
      f1: number;
      false_positive_rate: number;
    }[];
  } | null;
  disclaimer: string;
}

const limits = "For human triage only. Legal conclusions require external evidence. Demo alerts and reviews are simulated.";

function deriveExclusions(item: CaseRecord): string[] {
  const out: string[] = [];
  const metrics = item.metrics;
  if (metrics) {
    if (metrics.coverage_ab !== null && metrics.coverage_ab < 1) {
      out.push(`A∩B tile exclusions: ${((1 - metrics.coverage_ab) * 100).toFixed(1)}% masked by clouds, shadows, or nodata.`);
    }
    if (metrics.flagged !== null && metrics.visible !== null && metrics.flagged > metrics.visible) {
      out.push(`Follow-up visibility exclusions: ${metrics.flagged - metrics.visible} flagged pixel(s) obscured in C (never counted as stable forest).`);
    } else if (metrics.flagged === 0) {
      out.push("Zero flagged pixels in A∩B comparison; retained for explicit review rather than auto-dismissal.");
    }
  }
  if (item.missing_inputs?.length) {
    out.push(`Missing ranking inputs excluded from normalization: ${item.missing_inputs.join(", ")}.`);
  }
  for (const reason of item.coverage_breakdown?.hold_reasons ?? []) {
    if (!out.includes(reason)) out.push(reason);
  }
  return out;
}

export async function loadReport(
  record: CaseRecord,
  rows: readonly Decision[],
  signal: AbortSignal,
  feedback: readonly ReviewerFeedbackEntry[] = [],
) {
  const response = await fetch(`/api/cases/${encodeURIComponent(record.case_id)}/export`, {
    headers: { Accept: "application/json" }, cache: "no-store", signal,
  });
  let report: Report;
  const local = response.status === 501;
  if (local) {
    const fresh = await fetchCase(record.case_id, signal);
    const modelVersion = fresh.model_score != null ? "uncalibrated_change_score_fallback" : "imagery_only";
    report = {
      exported_at: new Date().toISOString(), case: fresh,
      decision_history: historyFor(fresh) ?? [],
      model_version: modelVersion,
      uncertainty_summary: fresh.confidence_available && fresh.calibrated_confidence != null
        ? `Calibrated probability (${(fresh.calibrated_confidence * 100).toFixed(1)}%) from ${modelVersion}.`
        : `Uncalibrated indicator (${modelVersion}): ${fresh.confidence_note ?? "Calibrated local confidence is unavailable; raw scores do not express probability."}`,
      exclusions: deriveExclusions(fresh),
      reviewer_feedback: feedback,
      disclaimer: `Browser snapshot of saved case data. ${limits}`,
    };
  } else {
    if (!response.ok) throw new Error("Export request failed");
    report = await response.json();
  }
  const current = parseCase(report.case, record.case_id);
  const frames = current.frames;
  const displayed = record.frames;
  const feedbackValid = report.reviewer_feedback === undefined || (
    Array.isArray(report.reviewer_feedback) &&
    report.reviewer_feedback.every(entry =>
      entry && entry.case_id === record.case_id && entry.not_training_label === true)
  );
  if (!Array.isArray(frames) || !Array.isArray(displayed) || frames.length !== displayed.length ||
      frames.some((frame, index) => !frame || frame.role !== displayed[index]?.role ||
        frame.acquired !== displayed[index]?.acquired || frame.stac_id !== displayed[index]?.stac_id) ||
      current.alerts.length !== record.alerts.length || current.alerts.some((alert, index) => {
        const original = record.alerts[index];
        return alert.source_alert_id !== original.source_alert_id || alert.source !== original.source ||
          alert.alert_date !== original.alert_date;
      }) ||
      current.version !== record.version || current.source !== record.source ||
      current.source_id !== record.source_id || current.alert_date !== record.alert_date ||
      typeof report.exported_at !== "string" || !Number.isFinite(Date.parse(report.exported_at)) ||
      typeof report.disclaimer !== "string" || !report.disclaimer.trim() ||
      !feedbackValid ||
      !sameHistory(historyFor(current), rows) ||
      !Array.isArray(report.decision_history) || !sameHistory(report.decision_history, rows)) {
    throw new Error("Saved case and preview do not match");
  }
  return { local, html: renderReport(report), json: JSON.stringify(report, null, 2) };
}

// Assemble a standalone document with text nodes, including for all reviewer input.
export function renderReport(report: Report) {
  const { case: item, decision_history: rows } = report;
  const doc = document.implementation.createHTMLDocument(`Demeter · ${item.case_id}`);
  const charset = doc.createElement("meta");
  charset.setAttribute("charset", "utf-8");
  const policy = doc.createElement("meta");
  policy.httpEquiv = "Content-Security-Policy";
  policy.content = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";
  const viewport = doc.createElement("meta");
  viewport.name = "viewport";
  viewport.content = "width=device-width, initial-scale=1";
  doc.head.prepend(charset, policy, viewport);
  doc.documentElement.lang = "en";
  function add(tag: string, text: string, parent: HTMLElement = doc.body) {
    const el = doc.createElement(tag);
    el.textContent = text;
    parent.append(el);
    return el;
  }
  add("style", `
    body { margin: auto; max-width: 52rem; padding: 5%; font: 15px/1.55 system-ui; color: #163d32; overflow-wrap: anywhere }
    header { font-weight: 700; letter-spacing: .12em; color: #37715a; font-size: .8rem }
    h1 { margin: .3em 0; line-height: 1.2 }
    h2 { margin: 1.4em 0 .5em; font-size: 1.15rem; border-top: 1px solid #bfd5c9; padding-top: .8em }
    p { margin: .3em 0; white-space: pre-wrap }
    aside { background: #edf5e8; padding: 1em; border-radius: 8px; margin-top: 1em }
    article { margin-bottom: 1em; padding-left: 1em; border-left: 3px solid #7abb8f; break-inside: avoid }
    strong { white-space: pre-wrap }
    @media print { body { padding: 0 } }
  `, doc.head);
  add("header", "DEMETER   /   FOREST GUARD");
  add("h1", `Case ${item.case_id}`);
  add("p", `Evidence v${item.version} · ${item.queue_state ? queues[item.queue_state] : "Queue unavailable"}`);
  add("p", `Exported ${report.exported_at}`);
  add("aside", report.disclaimer);
  add("h2", "Alert and source reports");
  add("p", `${item.source_id} · ${item.source} · Alert date ${item.alert_date}`);
  for (const alert of item.alerts) {
    if (alert.source_alert_id === item.source_id && alert.source === item.source &&
        alert.alert_date === item.alert_date) continue;
    add("p", `${alert.source_alert_id} · ${alert.source} · ${alert.alert_date}`);
  }
  add("h2", "Sentinel-2 acquisitions");
  for (const frame of item.frames ?? []) {
    add("p", `${frame.role} · ${frame.acquired} · ${frame.stac_id ?? "Scene ID unavailable"}`);
  }
  if (!item.frames?.length) add("p", "Acquisitions unavailable");
  add("h2", "Model, uncertainty and exclusions");
  const modelVersion = report.model_version ??
    (item.model_score != null ? "uncalibrated_change_score_fallback" : "imagery_only");
  const uncertainty = report.uncertainty_summary ??
    (item.confidence_available && item.calibrated_confidence != null
      ? `Calibrated probability ${(item.calibrated_confidence * 100).toFixed(1)}% (${modelVersion})`
      : item.confidence_note ?? "Uncalibrated indicator or imagery-only view; raw scores do not express probability.");
  const exclusions = report.exclusions ?? deriveExclusions(item);
  add("p", `Model version · ${modelVersion}`);
  add("p", `Uncertainty · ${uncertainty}`);
  if (!exclusions.length) add("p", "No pixel or input exclusions reported.");
  for (const exclusion of exclusions) add("p", `Exclusion · ${exclusion}`);
  add("h2", "Decision history");
  if (!rows.length) add("p", "No decisions recorded.");
  for (const row of rows) {
    const entry = add("article", "");
    entry.dataset.decisionId = String(row.decision_id);
    entry.dataset.caseId = row.case_id;
    entry.dataset.action = row.action;
    add("strong", `${actions[row.action]} · ${row.reviewer}`, entry);
    add("p", `${row.created_at} · Evidence v${row.evidence_version}`, entry);
    add("p", `Reason · ${row.reason}`, entry);
    if (row.notes) add("p", `Notes · ${row.notes}`, entry);
  }
  add("h2", "Reviewer feedback (separate from training labels)");
  add("p", "Reviewer corrections are stored separately from ML training labels (not_training_label=true).");
  const feedbackRows = report.reviewer_feedback ?? [];
  if (!feedbackRows.length) add("p", "No reviewer feedback recorded.");
  for (const fb of feedbackRows) {
    const entry = add("article", "");
    entry.dataset.feedbackId = String(fb.feedback_id);
    entry.dataset.notTrainingLabel = String(fb.not_training_label);
    add("strong", `${fb.classification} · ${fb.reviewer}`, entry);
    add("p", `${fb.created_at} · Evidence v${fb.evidence_version} · Not a training label`, entry);
    if (fb.notes) add("p", `Notes · ${fb.notes}`, entry);
  }
  const benchmark = report.benchmark;
  if (benchmark) {
    add("h2", `${benchmark.dataset_id} benchmark`);
    add("p", `Held-out test set (${benchmark.split_counts.test} pairs) · Revision ${benchmark.dataset_revision}`);
    for (const model of benchmark.models) {
      add("strong", model.model_version);
      add("p", `Threshold ${model.decision_threshold} · IoU ${model.iou} · Precision ${model.precision} · ` +
        `Recall ${model.recall} · F1 ${model.f1} · False positive rate ${model.false_positive_rate}`);
    }
    add("p", benchmark.scope_limitation);
    for (const note of benchmark.limitations) add("p", note);
  }
  return `<!doctype html>\n${doc.documentElement.outerHTML}`;
}
