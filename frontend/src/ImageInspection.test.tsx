import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { ImageInspection } from "./ImageInspection";
import type { Observation } from "./sites";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("switches aligned acquisition previews and rejects a mismatched source scene", async () => {
  const frames: Observation[] = [
    { role: "A", acquired: "2023-07-12", stac_id: "scene-a" },
    { role: "B", acquired: "2024-07-21", stac_id: "scene-b" },
    { role: "C", acquired: "2025-07-21", stac_id: "scene-c" },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
    case_id: "BR051",
    frames: frames.map(frame => ({
      ...frame,
      stac_id: frame.role === "C" ? "wrong-scene" : frame.stac_id,
      layers: { image: `${frame.role}.png` },
    })),
  }))));
  render(<ImageInspection caseId="BR051" frames={frames} />);
  expect((await screen.findByAltText("Baseline satellite RGB preview")).getAttribute("src")).toBe("/evidence/BR051/A.png");
  const user = userEvent.setup();
  await user.click(screen.getByRole("radio", { name: /B · Comparison/ }));
  expect(screen.queryByAltText("Baseline satellite RGB preview")).toBeNull();
  expect(screen.getByAltText("Comparison satellite RGB preview").getAttribute("src")).toBe("/evidence/BR051/B.png");
  expect((screen.getByRole("checkbox", { name: /Cloud mask/ }) as HTMLInputElement).disabled).toBe(true);
  await user.click(screen.getByRole("radio", { name: /C · Follow-up/ }));
  expect(screen.queryByAltText("Follow-up satellite RGB preview")).toBeNull();
  expect(screen.getByText("No matching preview is available for this acquisition.")).toBeTruthy();
});
