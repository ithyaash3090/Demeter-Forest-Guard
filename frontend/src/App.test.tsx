import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App";
import { sites } from "./sites";

beforeEach(() => {
  const rows = (queue_state: string, ...ids: string[]) => ids.map(case_id => ({ case_id, queue_state }));
  vi.stubGlobal("fetch", async (url: string) => url === "/api/cases"
    ? Response.json({
        ranked: rows("ranked", "BR051", "BR012", "BR021"),
        needs_clearer_imagery: rows("needs_clearer_imagery", "para_hotspot_xingu"),
        open_review: rows("open_review", "tumucumaque_pa"),
      })
    : new Response(null, { status: 503 }));
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    disconnect() {}
  });
});

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("defers case and thumbnail requests until selection or visibility", async () => {
  const requests = vi.spyOn(globalThis, "fetch");
  render(<App />);
  await screen.findByRole("region", { name: "Open review" });
  expect(screen.getByRole("region", { name: "Site map" })).toBeTruthy();
  expect(screen.queryByRole("region", { name: "Case details" })).toBeNull();
  expect(screen.queryByRole("combobox", { name: "Site" })).toBeNull();
  expect(screen.queryByText(/Plan field visits|Monitoring analytics|Follow-up reminders/)).toBeNull();
  expect(requests.mock.calls.map(([url]) => url)).toEqual(["/api/cases", "/evidence/model-results.json"]);
});

it("keeps the queue and Leaflet markers in sync", async () => {
  const user = userEvent.setup();
  render(<App />);
  const row = await screen.findByRole("button", { name: /BR021 Grove perimeter/ });
  await user.click(row);
  expect(row.getAttribute("aria-pressed")).toBe("true");
  await user.click(screen.getByText("Site map"));
  await user.click(screen.getByTitle("View site BR012"));
  expect(location.search).toBe("?case=BR012");
  expect(row.getAttribute("aria-pressed")).toBe("false");
  await user.click(screen.getByRole("button", { name: "All sites" }));
  expect(screen.queryByRole("region", { name: "Case details" })).toBeNull();
});

it("separates held and open cases from ranked samples and updates their evidence", async () => {
  const user = userEvent.setup();
  render(<App />);
  const group = (name: string) => within(screen.getByRole("region", { name }));
  await user.click(await screen.findByRole("button", { name: /BR051 Seasonal/ }));
  const detail = group("Case details");
  await screen.findByRole("region", { name: "Ranked" });
  expect(group("Ranked").getAllByRole("button")).toHaveLength(3);
  expect(detail.getByText("12 Jul 2023")).toBeTruthy();
  await user.click(detail.getByText(/Source details/));
  expect(detail.getByText("Demo alert date · Unavailable")).toBeTruthy();
  expect(detail.queryByText(/SEED-BR051/)).toBeNull();

  await user.click(group("Needs clearer imagery").getByRole("button", { name: /Xingu/ }));
  expect(detail.getByText("Needs clearer imagery")).toBeTruthy();
  expect(detail.getByText("8 Dec 2026")).toBeTruthy();
  expect(detail.queryByText("12 Jul 2023")).toBeNull();
  await user.click(detail.getByText(/Source details/));
  expect(detail.getByText("S2B_22MDB_20261208_0_L2A")).toBeTruthy();
  expect(detail.getByText("Demo alert date · Unavailable")).toBeTruthy();

  await user.click(group("Open review").getByRole("button", { name: /Tumucumaque/ }));
  expect(detail.getByText("Open review")).toBeTruthy();
  expect(detail.getByText("25 Oct 2026")).toBeTruthy();
  expect(detail.queryByText("S2B_22MDB_20261208_0_L2A")).toBeNull();
});

it("uses the API queue placement and keeps reported dates separate from imagery", async () => {
  const held = { case_id: "BR051", queue_state: "needs_clearer_imagery" };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (url === "/api/cases") {
      return new Response(JSON.stringify({ ranked: [], needs_clearer_imagery: [held], open_review: [] }));
    }
    if (url === "/api/cases/BR051") {
      return new Response(JSON.stringify({
        ...held, source_id: "ALERT-A", source: "simulated", alert_date: "2024-08-05",
        version: 3, alerts: [], metrics: { state: "needs_clearer_imagery" },
      }));
    }
    return new Response(null, { status: 404 });
  }));
  window.history.replaceState(null, "", "/?case=BR051");
  render(<App />);
  const queue = within(await screen.findByRole("region", { name: "Needs clearer imagery" }));
  expect(await queue.findByRole("button", { name: /BR051.*Needs clearer imagery/ })).toBeTruthy();
  expect(screen.queryByRole("button", { name: /BR051.*position/ })).toBeNull();
  const detail = within(screen.getByRole("region", { name: "Case details" }));
  await userEvent.click(detail.getByText(/Source details/));
  expect(await detail.findByText("5 Aug 2024")).toBeTruthy();
  expect(detail.getByText("12 Jul 2023")).toBeTruthy();
  expect(detail.getByText("Case BR051 · Evidence v3")).toBeTruthy();
  expect(detail.queryByText(/SEED-BR051/)).toBeNull();
});

it("keeps the case open but prevents acting on an acquisition from another site", async () => {
  const record = {
    case_id: "BR051", version: sites.BR051.version, source_id: "seed-01", source: "simulated",
    alert_date: "2024-07-24", alerts: [], decisions: [],
    frames: sites.BR051.frames.map(frame => frame.role === "C" ? sites.BR012.frames[2] : frame),
  };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => url === "/api/cases/BR051"
    ? Response.json(record) : new Response(null, { status: 404 })));
  window.history.replaceState(null, "", "/?case=BR051");
  render(<App />);
  const detail = within(screen.getByRole("region", { name: "Case details" }));
  expect(await detail.findByText(/Saved evidence differs/)).toBeTruthy();
  expect(detail.getByText("seed-01")).toBeTruthy();
  expect(detail.queryByRole("region", { name: "Image inspection" })).toBeNull();
  expect(detail.queryByRole("button", { name: "Save decision" })).toBeNull();
  expect(detail.queryByRole("button", { name: "Preview report" })).toBeNull();
});

it("reopens the selected case without dropping unrelated query or fragment values", async () => {
  const user = userEvent.setup();
  window.history.replaceState(null, "", "/?mode=demo&case=unknown#reviews");
  const app = render(<App />);
  expect(screen.queryByRole("region", { name: "Case details" })).toBeNull();
  await user.click(await screen.findByRole("button", { name: /BR021 Grove/ }));
  expect(location.search).toBe("?mode=demo&case=BR021");
  expect(location.hash).toBe("#reviews");
  app.unmount();
  const reopened = render(<App />);
  expect(screen.getByRole("heading", { name: "Grove perimeter" })).toBeTruthy();
  await user.click(screen.getByRole("button", { name: "All sites" }));
  reopened.unmount();
  render(<App />);
  expect(location.search).toBe("?mode=demo");
  expect(screen.queryByRole("region", { name: "Case details" })).toBeNull();
});

it("recovers unavailable services independently without clearing the draft decision", async () => {
  const user = userEvent.setup();
  let live = false;
  const entry = {
    case_id: "BR051", version: 1, frames: sites.BR051.frames, source_id: "sim-01",
    source: "simulated", alert_date: "2024-07-24", alerts: [], decisions: [], queue_state: "open_review",
  };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (live && url === "/api/cases/BR051") return Response.json(entry);
    if (live && url === "/api/cases") {
      return Response.json({ ranked: [], needs_clearer_imagery: [], open_review: [entry] });
    }
    return new Response(null, { status: 503 });
  }));
  window.history.replaceState(null, "", "/?case=BR051");
  render(<App />);
  const retry = await screen.findByRole("button", { name: "Retry case" });
  expect(screen.queryByRole("button", { name: "Save decision" })).toBeNull();
  expect(screen.getByText(/Queues unavailable/)).toBeTruthy();
  expect(screen.queryByRole("region", { name: "Open review" })).toBeNull();
  expect(screen.getByText("Queue status unavailable")).toBeTruthy();
  expect(screen.queryByText(/SEED-BR051/)).toBeNull();
  live = true;
  await user.click(retry);
  await user.click(await screen.findByRole("button", { name: "Record decision" }));
  expect(document.activeElement).toBe(screen.getByLabelText("Reviewer"));
  const reason = await screen.findByLabelText("Reason") as HTMLTextAreaElement;
  expect(screen.queryByText("Practice score")).toBeNull();
  expect(screen.getByRole("button", { name: "Download HTML" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Download JSON" })).toBeTruthy();
  await user.type(reason, "Keep this draft");
  await user.click(screen.getByRole("button", { name: "Retry queues" }));
  expect(await screen.findByRole("region", { name: "Open review" })).toBeTruthy();
  expect((screen.getByLabelText("Reason") as HTMLTextAreaElement).value).toBe("Keep this draft");
  expect(screen.queryByRole("button", { name: "Retry queues" })).toBeNull();
});

it("returns to the filtered queue after keyboard review", async () => {
  const user = userEvent.setup();
  render(<App />);
  const search = await screen.findByRole("searchbox");
  await user.tab();
  expect(document.activeElement).toBe(search);
  await user.type(search, "BR021");
  const selected = screen.getByRole("button", { name: /BR021 Grove perimeter/ });
  selected.focus();
  await user.keyboard("{Enter}");
  expect(document.activeElement).toBe(screen.getByRole("region", { name: "Case details" }));
  expect(within(selected).getByText("Selected")).toBeTruthy();
  await user.click(screen.getByRole("button", { name: "All sites" }));
  expect(document.activeElement).toBe(selected);
  expect((search as HTMLInputElement).value).toBe("BR021");
  expect(screen.queryByText("Selected")).toBeNull();
});

it("shows imagery without requesting a detector or simulated case in an imagery-only release", async () => {
  const requests = vi.spyOn(globalThis, "fetch");
  render(<App practice={false} predictions={false} />);
  await userEvent.click(await screen.findByRole("button", { name: /BR021 Grove perimeter/ }));
  expect(await screen.findByText(/No matching preview/)).toBeTruthy();
  expect(screen.getAllByRole("radio")).toHaveLength(3);
  expect(screen.queryByText(/Demo reviews|Simulated review|Change flagged/)).toBeNull();
  expect(screen.queryByRole("combobox", { name: "Queue" })).toBeNull();
  expect(requests.mock.calls.map(([url]) => url)).toEqual(["/api/cases", "/evidence/BR021/previews.json"]);
});

it("keeps the original test metrics visible and separate from every site", async () => {
  render(<App practice={false} predictions={false} />);
  const benchmark = screen.getByRole("region", { name: "Model performance" });
  const summary = benchmark.querySelector("summary");
  expect(summary?.textContent).toContain("53 test pairs");
  for (const value of ["97.23%", "34.58%", "23.97%", "28.31%", "97.72%"]) {
    expect(summary?.textContent).toContain(value);
  }
  await userEvent.click(within(benchmark).getByText("Siamese U-Net"));
  const link = within(benchmark).getByRole("link", { name: "Download test results" });
  const report = JSON.parse(decodeURIComponent(link.getAttribute("href")?.split(",")[1] ?? ""));
  const { tp, tn, fp, fn, pixel_accuracy } = report.metrics;
  expect(report.evaluation_split).toBe("test");
  expect(report.split_counts).toEqual({ train: 232, val: 49, test: 53 });
  expect([tp, tn, fp, fn]).toEqual([66846, 11805838, 126462, 212054]);
  expect(pixel_accuracy).toBe((tp + tn) / (tp + tn + fp + fn));
  expect(report.case_id).toBeUndefined();
  await userEvent.click(await screen.findByRole("button", { name: /BR012 Forest boundary/ }));
  expect(screen.queryByRole("region", { name: "Model performance" })).toBeNull();
  expect(screen.queryByRole("region", { name: "Model prediction" })).toBeNull();
});

it("keeps filters and queue positions when switching views and returning from a case", async () => {
  vi.stubGlobal("IntersectionObserver", class {
    observe() {}
    disconnect() {}
  });
  const user = userEvent.setup();
  render(<App />);
  const search = await screen.findByRole("searchbox");
  await user.type(search, "BR012");
  await user.click(screen.getByRole("button", { name: "Gallery" }));
  const row = screen.getByRole("button", { name: /BR012 Forest boundary/ });
  expect(row.querySelector(".symbol")?.textContent).toBe("2");
  await user.click(row);
  await user.click(screen.getByRole("button", { name: "All sites" }));
  expect(screen.getByRole("button", { name: "Gallery", pressed: true })).toBeTruthy();
  expect(document.activeElement).toBe(row);
  await user.click(screen.getByRole("button", { name: "Map" }));
  expect(screen.getByRole("region", { name: "Site map" })).toBeTruthy();
  expect(screen.getByRole("searchbox")).toBe(search);
  expect(screen.getByText("1 of 5 cases")).toBeTruthy();
});

it("fits the map to search results and clears markers for an empty search", async () => {
  const user = userEvent.setup();
  render(<App />);
  const search = await screen.findByRole("searchbox");
  await user.type(search, "BR051");
  expect(screen.getByTitle("View site BR051")).toBeTruthy();
  expect(document.querySelectorAll(".pin, .site-cluster")).toHaveLength(1);
  await user.type(search, "x");
  expect(document.querySelectorAll(".pin, .site-cluster")).toHaveLength(0);
  await user.click(screen.getByRole("button", { name: "Clear filters" }));
  expect(document.querySelectorAll(".pin, .site-cluster").length).toBeGreaterThan(1);
});
