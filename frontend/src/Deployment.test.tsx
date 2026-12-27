import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it } from "vitest";
import { Deployment } from "./Deployment";

function stamp(content: string) {
  const meta = document.createElement("meta");
  meta.name = "demeter-deployment";
  meta.content = content;
  meta.dataset.revision = "0123456789ab";
  meta.dataset.environment = "Production";
  document.head.append(meta);
}

afterEach(() => {
  cleanup();
  document.querySelector('meta[name="demeter-deployment"]')?.remove();
});

it("never substitutes the browser clock for missing deployment metadata", () => {
  const { rerender } = render(<Deployment />);
  expect(screen.queryByRole("button")).toBeNull();
  stamp("invalid");
  rerender(<Deployment />);
  expect(screen.queryByRole("button")).toBeNull();
});

it("shows the IST date across midnight and dismisses with Escape or an outside click", async () => {
  stamp("2026-12-26T19:05:12.000Z");
  const user = userEvent.setup();
  render(<Deployment />);
  const button = screen.getByRole("button", { name: /Latest deployment/ });
  expect(button.textContent).toContain("00:35 IST");
  await user.tab();
  await user.keyboard("{Enter}");
  expect(screen.getByText("27 Dec 2026, 00:35:12 IST")).toBeTruthy();
  expect(screen.getByText("0123456789ab")).toBeTruthy();
  expect(screen.getByText("Production")).toBeTruthy();
  await user.keyboard("{Escape}");
  expect(document.activeElement).toBe(button);
  expect(button.getAttribute("aria-expanded")).toBe("false");
  await user.click(button);
  await user.click(document.body);
  expect(screen.queryByRole("region")).toBeNull();
});
