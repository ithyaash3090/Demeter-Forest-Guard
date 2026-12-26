import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import type { CaseRecord } from "./caseApi";
import { EvidenceMetrics } from "./EvidenceMetrics";

afterEach(cleanup);

const caseRecord: CaseRecord = {
  case_id: "SIM-CLOUD", source_id: "fixture", source: "simulated", version: 1,
  alert_date: "2026-01-31", alerts: [], calibrated_confidence: null, model_score: 0.9,
  metrics: {
    coverage_ab: 1, coverage_followup: 0.6, persistence: 0.9,
    flagged: 100, visible: 60, persistent: 54, state: "needs_clearer_imagery",
  },
};

it("keeps coverage, persistence and confidence distinct on a held case", () => {
  render(<EvidenceMetrics record={caseRecord} />);
  expect(screen.getByText("60%")).toBeTruthy();
  expect(screen.getByText("90%")).toBeTruthy();
  expect(screen.getByText("60 / 100 initially flagged pixels visible in C.")).toBeTruthy();
  expect(screen.getByText("54 / 60 visible flagged pixels still changed in C.")).toBeTruthy();
  expect(screen.getByText(/Held for clearer imagery/)).toBeTruthy();
  expect(screen.getByText("Unavailable")).toBeTruthy();
  expect(screen.getByText("0.9")).toBeTruthy();
});

it("keeps a case with an empty change mask open and preserves a known zero", () => {
  render(<EvidenceMetrics record={{
    ...caseRecord, model_score: null, calibrated_confidence: 0,
    metrics: { coverage_ab: 1, coverage_followup: null, persistence: null, flagged: 0,
      visible: 0, persistent: 0, state: "open_review" },
  }} />);
  const panel = within(screen.getByRole("region", { name: "Evidence quality" }));
  expect(panel.getAllByText("Unavailable")).toHaveLength(2);
  expect(panel.getByText("0%")).toBeTruthy();
  expect(panel.getByText(/Keep the alert open/)).toBeTruthy();
  expect(panel.queryByText("Raw change score")).toBeNull();
});

it("shows the specific API hold reason and keeps near-threshold values below the gate", () => {
  const reason = "The follow-up coverage is below the threshold";
  render(<EvidenceMetrics record={{
    ...caseRecord,
    metrics: { coverage_ab: 1, coverage_followup: 0.69999, persistence: null,
      flagged: 100000, visible: 69999, persistent: null, state: "needs_clearer_imagery" },
    coverage_breakdown: { threshold_pct: 70, hold_reasons: [reason] },
  }} />);
  expect(screen.getByText("<70%")).toBeTruthy();
  expect(screen.getByText(reason)).toBeTruthy();
});
