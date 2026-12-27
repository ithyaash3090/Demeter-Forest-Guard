import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { Analytics } from "./Analytics";
import { monitoringCsv, monitoringRow, rankings } from "./monitoring";
import { siteIds } from "./sites";
import { snapshot } from "./useQueues";

afterEach(cleanup);

const rows = snapshot({
  ranked: [
    { case_id: "BR012", queue_state: "ranked", latest_decision: null,
      metrics: { persistence: 0.5, persistent: 4, visible: 8 } },
    { case_id: "BR051", queue_state: "ranked", latest_decision: { action: "monitor" },
      metrics: { persistence: 0.5, persistent: 8, visible: 16 } },
  ],
  needs_clearer_imagery: [{ case_id: "BR021", queue_state: "needs_clearer_imagery",
    latest_decision: null, metrics: { persistence: 1 } }],
  open_review: [],
}).data;

it("ranks eligible sites by persistence with a pixel tiebreaker and exports every site", () => {
  expect(rankings(rows).map(row => row.id)).toEqual(["BR051", "BR012"]);
  expect(monitoringCsv(rows)).toContain("BR021,needs_clearer_imagery,Pending,,,1,\r\n");
  const all = siteIds.map(id => monitoringRow(id, "open_review", { latest_decision: null }));
  expect(monitoringCsv(all).trim().split("\r\n")).toHaveLength(103);
});

it("filters the table by decision and queue without changing global progress", async () => {
  const user = userEvent.setup();
  const select = vi.fn();
  render(<Analytics data={rows} offline={false} onSelect={select} refresh={vi.fn()} />);
  await user.click(screen.getByRole("button", { name: "Monitor 1" }));
  expect(screen.queryByText("BR012")).toBeNull();
  expect(screen.getByRole("progressbar").getAttribute("value")).toBe("1");
  await user.click(screen.getByText("BR051"));
  expect(select).toHaveBeenCalledWith("BR051");
  await user.click(screen.getByRole("button", { name: "Needs clearer imagery 1" }));
  expect(screen.getByText("BR021")).toBeTruthy();
  expect(screen.queryByText("BR051")).toBeNull();
});
