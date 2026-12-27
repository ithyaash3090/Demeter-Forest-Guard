import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { CaseList } from "./CaseList";

afterEach(cleanup);

function setup() {
  const select = vi.fn();
  render(<CaseList selected="BR021" onSelect={select} groups={{
    ranked: ["BR021", "BR012", "BR051"],
    open_review: ["tumucumaque_pa"],
    needs_clearer_imagery: ["para_hotspot_xingu"],
  }} />);
  return { user: userEvent.setup(), select, search: screen.getByRole("searchbox") };
}

it("preserves the selection without inventing a rank when filtering", async () => {
  const { user, search, select } = setup();
  await user.type(search, "  FiElDs ");
  expect(screen.getByRole("status").textContent).toContain("1 of 5 cases");
  expect(screen.getByRole("status").textContent).toContain("Selection outside results");
  const row = screen.getByRole("button", { name: /^BR051 .*Change flagged$/ });
  expect(select).not.toHaveBeenCalled();
  await user.click(row);
  expect(select).toHaveBeenCalledWith("BR051");
});

it("intersects ID and queue filters and restores the original list", async () => {
  const { user, search, select } = setup();
  await user.selectOptions(screen.getByRole("combobox"), "needs_clearer_imagery");
  await user.type(search, "para_hotspot");
  expect(screen.getByRole("button", { name: /Xingu/ })).toBeDefined();
  await user.type(search, "missing");
  expect(screen.getByText(/No matching cases/)).toBeDefined();
  await user.click(screen.getByRole("button", { name: "Clear filters" }));
  expect(document.activeElement).toBe(search);
  expect(screen.getByRole("status").textContent).toBe("5 cases");
  expect(screen.getByRole("button", { pressed: true }).textContent).toContain("BR021");
  expect(select).not.toHaveBeenCalled();
});

it("opens only a unique search match with Enter", async () => {
  const { user, search, select } = setup();
  await user.type(search, "BR0{Enter}");
  expect(select).not.toHaveBeenCalled();
  await user.type(search, "51{Enter}");
  expect(select).toHaveBeenCalledWith("BR051");
});
