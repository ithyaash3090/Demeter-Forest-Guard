import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import type { CaseRecord } from "./caseApi";
import { Priority } from "./Priority";

afterEach(cleanup);

const sample: CaseRecord = {
  case_id: "test", source: "simulated", source_id: "report", alert_date: "2024-08-01",
  version: 1, alerts: [], queue_state: "ranked", priority_score: 78.9, priority_max: 100,
  raw_priority_points: 71, available_priority_max: 90, missing_inputs: ["protected_area"],
  metrics: { state: "eligible", flagged: 100, visible: 90, persistent: 81,
    coverage_ab: 1, coverage_followup: 0.9, persistence: 0.9 },
  priority_breakdown: [
    { factor: "change_strength", awarded: 24, max_points: 30, available: true, detail: "Observed change" },
    { factor: "persistence", awarded: 27, max_points: 30, available: true, detail: "90% persisted" },
    { factor: "visible_area", awarded: 20, max_points: 20, available: true, detail: "" },
    { factor: "repeat_alert_dates", awarded: 0, max_points: 10, available: true, detail: "" },
    { factor: "protected_area", awarded: null, max_points: 10, available: false, detail: "Unknown overlap" },
  ],
};

it("shows the available denominator, missing inputs and earned zero separately", () => {
  render(<Priority record={sample} />);
  expect(screen.getByText("78.9/100")).toBeTruthy();
  expect(screen.getByText(/71\/90 points/)).toBeTruthy();
  expect(screen.getByText("0/10")).toBeTruthy();
  expect(screen.getByText("Excluded")).toBeTruthy();
  expect(screen.getByText("Missing inputs · Protected area overlap")).toBeTruthy();
  expect(screen.queryByText(/differs/)).toBeNull();
});

it("keeps the API score when a seed overrides the calculated total", () => {
  render(<Priority record={{ ...sample, priority_score: 84 }} />);
  expect(screen.getByText("84/100")).toBeTruthy();
  expect(screen.getByText(/differs/)).toBeTruthy();
});

it.each(["open_review", "needs_clearer_imagery"] as const)("suppresses stale scores for %s", queue_state => {
  render(<Priority record={{ ...sample, queue_state }} />);
  expect(screen.getByText(/Unranked/)).toBeTruthy();
  expect(screen.queryByText("78.9/100")).toBeNull();
  expect(screen.queryByText("24/30")).toBeNull();
});
