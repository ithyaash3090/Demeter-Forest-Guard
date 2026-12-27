import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import type { CaseRecord } from "./caseApi";
import { Review } from "./Review";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const prior = {
  case_id: "BR021", decision_id: 7, action: "monitor", reviewer: "Ana",
  created_at: "2026-12-26T16:00:00Z", reason: "Check grove boundary", notes: "Revisit",
  evidence_version: 1,
};

const record: CaseRecord = {
  case_id: "BR021", source_id: "FG-02", alert_date: "2024-07-22", source: "simulated-seed",
  version: 2, alerts: [], decisions: [prior],
};

const payload = { action: "dismiss", reviewer: "Bo", reason: "Change outside the grove", notes: "" };
const receipt = { ...prior, ...payload, decision_id: 8, evidence_version: 2, created_at: "2026-12-26T17:00:00Z" };

async function fill() {
  const user = userEvent.setup();
  await user.click(screen.getByText("Add a decision"));
  await user.type(screen.getByLabelText("Reviewer"), " Bo ");
  await user.selectOptions(screen.getByLabelText("Action"), "dismiss");
  await user.type(screen.getByLabelText("Reason"), "   ");
  return user;
}

it("requires a meaningful dismissal reason and appends the API receipt to earlier evidence", async () => {
  const api = vi.fn().mockResolvedValueOnce(Response.json(record))
    .mockResolvedValueOnce(Response.json(receipt, { status: 201 }));
  vi.stubGlobal("fetch", api);
  render(<Review record={record} />);
  const user = await fill();
  const save = screen.getByRole("button", { name: "Save decision" });
  await user.click(save);
  expect(api).not.toHaveBeenCalled();
  expect(screen.getByRole("alert").textContent).toMatch(/reason/);
  await user.type(screen.getByLabelText("Reason"), payload.reason);
  await user.click(save);
  expect(await screen.findByText("Decision saved.")).toBeTruthy();
  expect(api.mock.calls[1][0]).toBe("/api/cases/BR021/decision");
  expect(api.mock.calls[1][1].method).toBe("POST");
  expect(JSON.parse(api.mock.calls[1][1].body)).toEqual({
    ...payload, expected_version: 2, expected_last_decision_id: 7,
  });
  const rows = within(screen.getByRole("region", { name: "Decision history" })).getAllByRole("listitem");
  expect(rows).toHaveLength(2);
  for (const [index, entry] of [prior, receipt].entries()) {
    for (const value of [entry.reviewer, entry.created_at, entry.reason, `Evidence v${entry.evidence_version}`]) {
      expect(rows[index].textContent).toContain(value);
    }
  }
  expect(rows[0].textContent).toContain("Revisit");
  expect(record.decisions).toEqual([prior]);
});

it("stops before posting when an updated case has different evidence", async () => {
  const api = vi.fn().mockResolvedValueOnce(Response.json({ ...record, version: 3 }));
  vi.stubGlobal("fetch", api);
  render(<Review record={record} />);
  const user = await fill();
  await user.type(screen.getByLabelText("Reason"), payload.reason);
  await user.click(screen.getByRole("button", { name: "Save decision" }));
  expect((await screen.findByRole("alert")).textContent).toMatch(/Reload the case/);
  expect(api).toHaveBeenCalledTimes(1);
});

it("preserves history and blocks duplicate writes when a receipt belongs to a different case", async () => {
  const api = vi.fn().mockResolvedValueOnce(Response.json(record))
    .mockResolvedValueOnce(Response.json({ ...receipt, case_id: "BR051" }));
  vi.stubGlobal("fetch", api);
  render(<Review record={record} />);
  const user = await fill();
  await user.type(screen.getByLabelText("Reason"), payload.reason);
  await user.click(screen.getByRole("button", { name: "Save decision" }));
  expect((await screen.findByRole("alert")).textContent).toMatch(/Could not confirm/);
  expect(screen.getAllByRole("listitem")).toHaveLength(1);
  await user.click(screen.getByRole("button", { name: "Save decision" }));
  expect(api).toHaveBeenCalledTimes(2);
});

it("asks the reviewer to reload if someone else saved a decision before submission", async () => {
  const api = vi.fn().mockResolvedValueOnce(Response.json({ ...record, decisions: [prior, receipt] }));
  vi.stubGlobal("fetch", api);
  render(<Review record={record} />);
  const user = await fill();
  await user.type(screen.getByLabelText("Reason"), payload.reason);
  await user.click(screen.getByRole("button", { name: "Save decision" }));
  expect((await screen.findByRole("alert")).textContent).toMatch(/history changed/);
  expect(api).toHaveBeenCalledTimes(1);
  expect(screen.getAllByRole("listitem")).toHaveLength(1);
  expect((screen.getByRole("button", { name: "Preview report" }) as HTMLButtonElement).disabled).toBe(true);
});

it("blocks a conflicting first decision without retrying the write or losing the reason", async () => {
  const empty = { ...record, decisions: [] };
  const api = vi.fn().mockResolvedValueOnce(Response.json(empty))
    .mockResolvedValueOnce(new Response(null, { status: 409 }));
  vi.stubGlobal("fetch", api);
  render(<Review record={empty} />);
  const user = await fill();
  const reason = screen.getByLabelText("Reason") as HTMLTextAreaElement;
  await user.type(reason, payload.reason);
  await user.click(screen.getByRole("button", { name: "Save decision" }));
  expect((await screen.findByRole("alert")).textContent).toMatch(/history changed/);
  expect(reason.value.trim()).toBe(payload.reason);
  expect(JSON.parse(api.mock.calls[1][1].body).expected_last_decision_id).toBe(0);
  expect(screen.queryAllByRole("listitem")).toHaveLength(0);
  expect(api).toHaveBeenCalledTimes(2);
});

it("records non-training reviewer feedback separately from decisions", async () => {
  const feedbackReceipt = {
    feedback_id: 1,
    case_id: "BR021",
    evidence_version: 2,
    reviewer: "QA Observer",
    classification: "seasonal_crops",
    notes: "Annual soy harvest",
    not_training_label: true,
    created_at: "2026-12-27T11:00:00Z",
  };
  const api = vi.fn()
    .mockResolvedValueOnce(Response.json([]))
    .mockResolvedValueOnce(Response.json(feedbackReceipt, { status: 201 }));
  vi.stubGlobal("fetch", api);
  render(<Review record={record} />);
  const user = userEvent.setup();
  await user.click(screen.getByText("Reviewer feedback (non-training)"));
  await user.type(screen.getByLabelText("Feedback reviewer"), "QA Observer");
  await user.selectOptions(screen.getByLabelText("Observed class"), "seasonal_crops");
  await user.type(screen.getByLabelText("Feedback notes (optional)"), "Annual soy harvest");
  await user.click(screen.getByRole("button", { name: "Save feedback (non-training)" }));
  expect(await screen.findByText("Feedback saved (marked non-training).")).toBeTruthy();
  expect(api.mock.calls[1][0]).toBe("/api/cases/BR021/feedback");
  expect(JSON.parse(api.mock.calls[1][1].body)).toEqual({
    reviewer: "QA Observer",
    classification: "seasonal_crops",
    notes: "Annual soy harvest",
    evidence_version: 2,
  });
  expect(within(screen.getByRole("region", { name: "Decision history" })).getAllByRole("listitem")).toHaveLength(1);
});
