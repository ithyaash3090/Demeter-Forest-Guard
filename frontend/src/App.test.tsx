import { cleanup, render, screen } from "@testing-library/react";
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
