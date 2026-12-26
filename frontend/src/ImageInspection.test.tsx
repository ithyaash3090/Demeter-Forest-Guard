import { cleanup, fireEvent, render, screen } from "@testing-library/react";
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

it("updates the coverage explanation and resets layers as the reviewer moves through one footprint", async () => {
  const frames: Observation[] = [
    { role: "A", acquired: "2025-08-12", stac_id: "scene-a" },
    { role: "B", acquired: "2026-09-14", stac_id: "scene-b" },
    { role: "C", acquired: "2026-12-08", stac_id: "scene-c" },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
    case_id: "para_hotspot_xingu",
    frames: frames.map(frame => ({
      ...frame,
      usable_fraction: frame.role === "C" ? 0 : 1,
      cloud_fraction: frame.role === "C" ? 0.998 : 0,
      layers: { image: `${frame.role}.png`, cloud: `${frame.role}-cloud.png` },
    })),
  }))));
  render(<ImageInspection caseId="para_hotspot_xingu" frames={frames} />);
  const user = userEvent.setup();
  expect(await screen.findByAltText("Baseline satellite RGB preview")).toBeTruthy();
  expect(screen.getByText(/Coverage for A and B/)).toBeTruthy();
  screen.getByRole("radio", { name: /A · Baseline/ }).focus();
  await user.keyboard("{ArrowRight}");
  expect(screen.getByText(/initial change mask/)).toBeTruthy();
  const image = screen.getByAltText("Comparison satellite RGB preview");
  Object.defineProperties(image, { naturalWidth: { value: 512 }, naturalHeight: { value: 512 } });
  fireEvent.load(image);
  await user.click(screen.getByRole("checkbox", { name: "Cloud mask" }));
  const overlay = screen.getByAltText("Cloud mask");
  expect(overlay.getAttribute("src")).toBe("/evidence/para_hotspot_xingu/B-cloud.png");
  Object.defineProperties(overlay, { naturalWidth: { value: 256 }, naturalHeight: { value: 256 } });
  fireEvent.load(overlay);
  expect(screen.queryByAltText("Cloud mask")).toBeNull();
  expect(screen.getByText(/did not match the image dimensions/)).toBeTruthy();

  screen.getByRole("radio", { name: /B · Comparison/ }).focus();
  await user.keyboard("{ArrowRight}");
  expect(screen.getByText(/Persistence counts/)).toBeTruthy();
  expect(screen.getByText(/No usable pixels/)).toBeTruthy();
  expect(screen.getByText("99.8%")).toBeTruthy();
  expect(screen.queryByText(/did not match the image dimensions/)).toBeNull();
  expect((screen.getByRole("checkbox", { name: /Heatmap/ }) as HTMLInputElement).disabled).toBe(true);
});

it("keeps a missing preview open for review without trying a different scene", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 404 })));
  render(<ImageInspection caseId="BR051" frames={[
    { role: "A", acquired: "2023-07-12", stac_id: "scene-a" },
  ]} />);
  expect(await screen.findByText(/No matching preview/)).toBeTruthy();
  expect(screen.queryByRole("img")).toBeNull();
  expect(screen.getByRole("radio", { name: /A · Baseline/ })).toBeTruthy();
});

it("recovers both an unavailable index and a broken image on the chosen date", async () => {
  const user = userEvent.setup();
  const frames: Observation[] = [
    { role: "A", acquired: "2023-07-12", stac_id: "scene-a" },
    { role: "B", acquired: "2024-07-21", stac_id: "scene-b" },
  ];
  const api = vi.fn().mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockImplementation(async () => Response.json({
      case_id: "BR051", frames: [{ ...frames[1], layers: { image: "B.png" } }],
    }));
  vi.stubGlobal("fetch", api);
  render(<ImageInspection caseId="BR051" frames={frames} />);
  await user.click(screen.getByRole("radio", { name: /Comparison/ }));
  await user.click(await screen.findByRole("button", { name: "Retry imagery" }));
  const alt = "Comparison satellite RGB preview";
  fireEvent.error(await screen.findByAltText(alt));
  expect(screen.getByText(/Image unavailable/)).toBeTruthy();
  await user.click(screen.getByRole("button", { name: "Retry imagery" }));
  expect((await screen.findByAltText(alt)).getAttribute("src")).toBe("/evidence/BR051/B.png");
  expect(api).toHaveBeenCalledTimes(3);
});
