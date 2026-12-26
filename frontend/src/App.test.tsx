import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App";

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    disconnect() {}
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("keeps the list, Leaflet markers and site selector in sync", async () => {
  const user = userEvent.setup();
  render(<App />);
  const selector = screen.getByRole("combobox", { name: "Site" });
  const row = screen.getByRole("button", { name: /BR021 Grove perimeter/ });
  await user.selectOptions(selector, "BR021");
  expect(row.getAttribute("aria-pressed")).toBe("true");
  await user.click(screen.getByTitle("View site BR012"));
  expect((selector as HTMLSelectElement).value).toBe("BR012");
  expect(row.getAttribute("aria-pressed")).toBe("false");
  await user.click(row);
  expect((selector as HTMLSelectElement).value).toBe("BR021");
  await user.click(screen.getByRole("button", { name: "All sites" }));
  expect((selector as HTMLSelectElement).value).toBe("");
  expect(row.getAttribute("aria-pressed")).toBe("false");
});

it("separates held and open cases from ranked samples and updates their evidence", async () => {
  const user = userEvent.setup();
  render(<App />);
  const group = (name: string) => within(screen.getByRole("region", { name }));
  const detail = group("Case details");
  expect(group("Ranked").getAllByRole("button")).toHaveLength(3);
  expect(detail.getByText("12 Jul 2023")).toBeTruthy();
  await user.click(detail.getByText(/Source details/));
  expect(detail.getByText("24 Jul 2024")).toBeTruthy();
  expect(detail.getByText(/SEED-BR051-01 · simulated-seed/)).toBeTruthy();

  await user.click(group("Needs clearer imagery").getByRole("button", { name: /Xingu/ }));
  expect(detail.getByText("Needs clearer imagery")).toBeTruthy();
  expect(detail.getByText("8 Dec 2026")).toBeTruthy();
  expect(detail.queryByText("12 Jul 2023")).toBeNull();
  await user.click(detail.getByText(/Source details/));
  expect(detail.getByText("S2B_22MDB_20261208_0_L2A")).toBeTruthy();
  expect(detail.getByText("Alert date · Unavailable")).toBeTruthy();

  await user.click(group("Open review").getByRole("button", { name: /Tumucumaque/ }));
  expect(detail.getByText("Open review")).toBeTruthy();
  expect(detail.getByText("25 Oct 2026")).toBeTruthy();
  expect(detail.queryByText("S2B_22MDB_20261208_0_L2A")).toBeNull();
});
