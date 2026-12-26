import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { SourceReports } from "./SourceReports";
import { useCase } from "./useCase";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function SelectedReports({ id }: { id: string }) {
  const result = useCase(id);
  return result && <SourceReports result={result} />;
}

it("retains separate report identifiers even when two alerts have the same report date", async () => {
  const reports = ["alert-1", "alert-2"].map(source_alert_id => ({
    source_alert_id, source: "simulated report", alert_date: "2026-10-18",
  }));
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
    case_id: "BR021", source_id: "group-1", source: "simulated-seed", version: 1,
    alert_date: "2026-10-18", alerts: reports,
  }))));
  render(<SelectedReports id="BR021" />);
  expect(await screen.findByText("alert-1")).toBeTruthy();
  expect(screen.getByText("alert-2")).toBeTruthy();
  expect(screen.getAllByText("18 Oct 2026")).toHaveLength(2);
});

it("replaces previous reports when switching to an unavailable case", async () => {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => url.endsWith("BR021")
    ? new Response(JSON.stringify({
      case_id: "BR021", source_id: "group-1", source: "simulated-seed", version: 1,
      alert_date: "2026-10-18", alerts: [{ source_alert_id: "alert-1", source: "sample", alert_date: "2026-10-18" }],
    }))
    : new Response(null, { status: 404 })));
  const { rerender } = render(<SelectedReports id="BR021" />);
  expect(await screen.findByText("alert-1")).toBeTruthy();
  rerender(<SelectedReports id="BR051" />);
  expect(screen.queryByText("alert-1")).toBeNull();
  expect(await screen.findByText(/Source reports are unavailable/)).toBeTruthy();
});
