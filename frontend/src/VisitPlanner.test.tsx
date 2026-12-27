import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { VisitPage } from "./VisitPlanner";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("filters live escalations, replans and suppresses invalid exports", async () => {
  const user = userEvent.setup();
  vi.stubGlobal("fetch", async () =>
    Response.json({
      ranked: [
        { case_id: "BR051", queue_state: "ranked", latest_decision: { action: "escalate" } },
        { case_id: "BR012", queue_state: "ranked", latest_decision: { action: "monitor" } },
      ],
      open_review: [],
      needs_clearer_imagery: [],
    }),
  );
  render(<VisitPage />);
  const download = () => screen.getByText("Export GPX").getAttribute("href") ?? "";
  expect(download()).toContain("BR041");
  await user.click(screen.getByRole("button", { name: "Original" }));
  expect(download()).toContain("BR082");
  await user.click(screen.getByText("Clear all"));
  expect(screen.queryByText("Export GPX")).toBeNull();
  await user.click(await screen.findByText("Escalated 1"));
  await user.click(screen.getByRole("checkbox"));
  expect(download()).toContain("BR051");
  expect(download()).not.toContain("BR041");
  await user.clear(screen.getByLabelText("Latitude"));
  expect(screen.queryByText("Export GPX")).toBeNull();
  await user.type(screen.getByLabelText("Latitude"), "-12");
  expect(decodeURIComponent(download())).toContain('lat="-12"');
});
