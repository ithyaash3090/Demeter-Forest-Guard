import { afterEach, expect, it, vi } from "vitest";
import type { Decision } from "./decisions";
import { loadReport, renderReport } from "./reportFiles";

const row: Decision = {
  case_id: "BR051", decision_id: 7, created_at: "2026-12-26T19:00:00Z",
  reviewer: "A & B", action: "monitor", evidence_version: 1,
  reason: "<script>alert('unsafe')</script>", notes: "Pará\nNext image",
};
const record = {
  case_id: row.case_id, version: 2, source_id: "seed-01", source: "simulated-seed",
  alert_date: "2024-07-24", decisions: [row], alerts: [],
  frames: [{ role: "A", acquired: "2023-07-12", stac_id: "scene-1" }],
};
const report = {
  exported_at: "2026-12-26T20:05:00Z", case: record,
  decision_history: [row], disclaimer: "Human review only",
};
const load = () => loadReport(record, [row], new AbortController().signal);

afterEach(() => vi.unstubAllGlobals());

it("uses the API snapshot and retains the original version and literal reviewer text", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(report)));
  const files = await load();
  expect(files.local).toBe(false);
  expect(JSON.parse(files.json)).toEqual(report);
  const doc = new DOMParser().parseFromString(files.html, "text/html");
  expect(doc.querySelector("script")).toBeNull();
  for (const text of [row.reason, row.reviewer, row.notes, "Evidence v1", "Evidence v2",
    record.alert_date, "scene-1", report.exported_at, report.disclaimer]) {
    expect(doc.body.textContent).toContain(text);
  }
});

it("preserves benchmark rows and treats limitation notices as plain text", async () => {
  const benchmark = {
    dataset_id: "Forest-Change", dataset_revision: "revision-a", split_counts: { test: 53 },
    scope_limitation: "No local accuracy estimate", limitations: ["<script>unsafe</script>"],
    models: ["RGB", "Siamese"].map((model_version, index) => ({
      model_version, decision_threshold: 0.2, iou: 0.3, precision: 0.4, recall: 0.5,
      f1: index ? 0.45 : 0.42, false_positive_rate: 0.01,
    })),
  };
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ ...report, benchmark })));
  const files = await load();
  expect(JSON.parse(files.json).benchmark).toEqual(benchmark);
  const doc = new DOMParser().parseFromString(files.html, "text/html");
  expect(doc.querySelector("script")).toBeNull();
  for (const text of ["53 pairs", "RGB", "Siamese", "F1 0.45", "F1 0.42",
    benchmark.scope_limitation, ...benchmark.limitations]) expect(doc.body.textContent).toContain(text);
});

it("labels a snapshot from a fresh GET when server export is unimplemented", async () => {
  const fetcher = vi.fn().mockResolvedValueOnce(new Response(null, { status: 501 }))
    .mockResolvedValueOnce(Response.json(record));
  vi.stubGlobal("fetch", fetcher);
  const files = await load();
  expect(fetcher.mock.calls.map(([url]) => url)).toEqual(["/api/cases/BR051/export", "/api/cases/BR051"]);
  expect(files.local).toBe(true);
  expect(files.html).toContain("Browser snapshot");
  expect(JSON.parse(files.json).decision_history).toEqual([row]);
});

it.each([401, 404, 500])("does not fall back on HTTP %i", async status => {
  const fetcher = vi.fn().mockResolvedValue(new Response(null, { status }));
  vi.stubGlobal("fetch", fetcher);
  await expect(load()).rejects.toThrow();
  expect(fetcher).toHaveBeenCalledTimes(1);
});

it("withholds mismatched versions and stale decisions", async () => {
  for (const patch of [{ case: { ...record, version: 4 } }, { decision_history: [] }]) {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ ...report, ...patch })));
    await expect(load()).rejects.toThrow();
  }
});

it("makes the empty history explicit", () => {
  expect(renderReport({ ...report, decision_history: [] })).toContain("No decisions recorded.");
});

it.each([
  ["decision_id", 9], ["case_id", "BR012"], ["action", "dismiss"], ["reviewer", "Another reviewer"],
  ["reason", "New reason"], ["notes", ""], ["created_at", "2026-12-26T19:01:00Z"], ["evidence_version", 2],
] as const)("blocks a difference in %s in either copy of the history", async (key, value) => {
  const changed = [{ ...row, [key]: value }];
  for (const patch of [{ decision_history: changed }, { case: { ...record, decisions: changed } }]) {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ ...report, ...patch })));
    await expect(load()).rejects.toThrow();
  }
});

it("rejects reordered decisions and stale sources even when the version is unchanged", async () => {
  const next = { ...row, action: "dismiss" as const, notes: "", decision_id: 8 };
  const rows = [row, next];
  const current = { ...record, decisions: rows };
  const snapshot = { ...report, case: current, decision_history: rows };
  for (const patch of [
    { decision_history: [next, row] },
    { case: { ...current, frames: [{ ...record.frames[0], stac_id: "wrong-scene" }] } },
    { case: { ...current, alerts: [{ source_alert_id: "extra", source: "demo", alert_date: "2026-10-21" }] } },
  ]) {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ ...snapshot, ...patch })));
    await expect(loadReport(current, rows, new AbortController().signal)).rejects.toThrow();
  }
});

it("renders model version, uncertainty, exclusions, and non-training reviewer feedback", async () => {
  const feedback = [{
    feedback_id: 3, case_id: "BR051", evidence_version: 2,
    reviewer: "Field QA", classification: "seasonal_crops",
    notes: "Harvest strip <script>bad()</script>", not_training_label: true,
    created_at: "2026-12-27T10:00:00Z",
  }];
  const rich = {
    ...report,
    model_version: "uncalibrated_change_score_fallback",
    uncertainty_summary: "Uncalibrated raw change score only.",
    exclusions: ["Follow-up visibility exclusions: 4 flagged pixel(s) obscured in C."],
    reviewer_feedback: feedback,
  };
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(rich)));
  const files = await load();
  expect(JSON.parse(files.json).reviewer_feedback).toEqual(feedback);
  const doc = new DOMParser().parseFromString(files.html, "text/html");
  expect(doc.querySelector("script")).toBeNull();
  for (const text of [
    "uncalibrated_change_score_fallback",
    "Uncalibrated raw change score only.",
    "4 flagged pixel(s) obscured in C",
    "seasonal_crops",
    "Field QA",
    "Not a training label",
    "Harvest strip <script>bad()</script>",
  ]) {
    expect(doc.body.textContent).toContain(text);
  }
});
