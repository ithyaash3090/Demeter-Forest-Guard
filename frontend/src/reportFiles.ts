import { type CaseRecord, fetchCase, parseCase } from "./caseApi";
import { queues } from "./cases";
import { actions, type Decision, historyFor } from "./decisions";

export interface Report {
  exported_at: string;
  case: CaseRecord;
  decision_history: readonly Decision[];
  disclaimer: string;
}

const limits = "For human triage only. Legal conclusions require external evidence. Demo alerts and reviews are simulated.";

function sameHistory(rows: readonly Decision[] | null, expected: readonly Decision[]) {
  return rows?.length === expected.length && rows.every((row, i) => {
    const other = expected[i];
    return !!row && row.decision_id === other.decision_id && row.case_id === other.case_id &&
      row.action === other.action && row.reviewer === other.reviewer && row.created_at === other.created_at &&
      row.reason === other.reason && row.notes === other.notes && row.evidence_version === other.evidence_version;
  });
}

export async function loadReport(record: CaseRecord, rows: readonly Decision[], signal: AbortSignal) {
  const response = await fetch(`/api/cases/${encodeURIComponent(record.case_id)}/export`, {
    headers: { Accept: "application/json" }, cache: "no-store", signal,
  });
  let report: Report;
  const local = response.status === 501;
  if (local) {
    const fresh = await fetchCase(record.case_id, signal);
    report = {
      exported_at: new Date().toISOString(), case: fresh,
      decision_history: historyFor(fresh) ?? [],
      disclaimer: `Browser snapshot of saved case data. ${limits}`,
    };
  } else {
    if (!response.ok) throw new Error("Export request failed");
    report = await response.json();
  }
  const current = parseCase(report.case, record.case_id);
  if (current.version !== record.version || current.source !== record.source ||
      current.source_id !== record.source_id || current.alert_date !== record.alert_date ||
      !Array.isArray(current.frames) || current.frames.some(frame => !frame ||
        typeof frame.role !== "string" || typeof frame.acquired !== "string" ||
        (frame.stac_id !== null && typeof frame.stac_id !== "string")) ||
      typeof report.exported_at !== "string" || !Number.isFinite(Date.parse(report.exported_at)) ||
      typeof report.disclaimer !== "string" || !report.disclaimer.trim() ||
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
  return `<!doctype html>\n${doc.documentElement.outerHTML}`;
}
