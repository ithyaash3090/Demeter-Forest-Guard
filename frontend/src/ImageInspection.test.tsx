import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { ImageInspection } from "./ImageInspection";
import type { Run } from "./predictions";
import { type Observation, sites } from "./sites";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

async function inspectFollowup(overrides = {}, baseline = "A") {
  const frames: Observation[] = [
    { role: "A", acquired: "2023-01-01", stac_id: "A" },
    { role: "B", acquired: "2024-01-01", stac_id: "B" },
    { role: "C", acquired: "2025-01-01", stac_id: "C" },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    case_id: "BR051",
    frames: [
      { ...frames[0], stac_id: baseline, layers: { image: "A.png" } },
      { ...frames[1], threshold: 0.5, layers: { image: "B.png" } },
      { ...frames[2], threshold: 0.5,
        layers: { image: "C.png", persistent: "still.png", below: "below.png", obscured: "unknown.png" },
        followup: { total: 100, usable_ab: 95, flagged: 10, visible: 8, persistent: 6, state: "eligible", ...overrides } },
    ],
  })));
  render(<ImageInspection caseId="BR051" frames={frames} />);
  const user = userEvent.setup();
  await user.click(screen.getByRole("radio", { name: /C · Follow-up/ }));
  const image = await screen.findByAltText("Follow-up satellite RGB preview");
  Object.defineProperties(image, { naturalWidth: { value: 10 }, naturalHeight: { value: 10 } });
  fireEvent.load(image);
  return user;
}

it("uses separate visibility and persistence denominators and isolates layers to C", async () => {
  const user = await inspectFollowup();
  expect(screen.getByText("8 of 10 · 80%")).toBeTruthy();
  expect(screen.getByText("75%")).toBeTruthy();
  await user.click(screen.getByText("RGB baseline comparison"));
  const toggle = screen.getByRole("checkbox", { name: /Still above threshold 6/ });
  toggle.focus();
  await user.keyboard(" ");
  expect(screen.getByAltText("Still above threshold").getAttribute("src")).toBe("/evidence/BR051/still.png");
  expect(screen.getByRole("checkbox", { name: /Now below threshold 2/ })).toBeTruthy();
  expect(screen.getByRole("checkbox", { name: /Unusable at C 2/ })).toBeTruthy();
  await user.click(screen.getByRole("radio", { name: /B · Comparison/ }));
  expect(screen.queryByAltText("Still above threshold")).toBeNull();
  expect(screen.queryByRole("region", { name: "Three-date RGB comparison" })).toBeNull();
});

it("keeps clouded pixels unknown and avoids presenting zero persistence", async () => {
  await inspectFollowup({ visible: 0, persistent: 0, state: "needs_clearer_imagery" });
  expect(screen.getByText(/Fewer than 70%/)).toBeTruthy();
  expect(screen.getByText("Persistent among visible").nextElementSibling?.textContent).toBe("Unavailable");
  expect(screen.queryByText(/Now below/)).toBeNull();
});

it("keeps empty initial masks open", async () => {
  await inspectFollowup({ flagged: 0, visible: 0, persistent: 0, state: "open_review" });
  expect(screen.getByText(/Keep the alert open/)).toBeTruthy();
  expect(screen.queryByText(/Show original flags/)).toBeNull();
});

it.each([[{}, "wrong"], [{ visible: 12 }, "A"], [{ total: 110 }, "A"], [{ visible: 6 }, "A"]] as const)(
  "rejects inconsistent counts or a stale baseline %o %s", async (changes, baseline) => {
    await inspectFollowup(changes, baseline);
    expect(screen.getByText(/could not be verified/)).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Three-date RGB comparison" })).toBeNull();
  },
);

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
  await user.click(screen.getByText(/Sentinel-2 image quality/));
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
      usable_hectares: frame.role === "A" ? 2621.44 : frame.role === "C" ? 0 : null,
      cloud_fraction: frame.role === "C" ? 0.998 : 0,
      layers: { image: `${frame.role}.png`, cloud: `${frame.role}-cloud.png` },
    })),
  }))));
  render(<ImageInspection caseId="para_hotspot_xingu" frames={frames} />);
  const user = userEvent.setup();
  expect(await screen.findByAltText("Baseline satellite RGB preview")).toBeTruthy();
  expect(screen.queryByRole("checkbox", { name: /Heatmap|Fire detections/ })).toBeNull();
  expect(screen.getByText("2621.44 ha")).toBeTruthy();
  screen.getByRole("radio", { name: /A · Baseline/ }).focus();
  await user.keyboard("{ArrowRight}");
  await user.click(screen.getByText(/Sentinel-2 image quality/));
  expect(screen.getByRole("checkbox", { name: /Change outline/ })).toBeTruthy();
  expect(screen.getByText("Usable image footprint").nextElementSibling?.textContent).toBe("Unavailable");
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
  expect(screen.getByRole("radio", { name: /Follow-up/, checked: true })).toBeTruthy();
  expect(screen.getByText("0.00 ha")).toBeTruthy();
  expect(screen.getByText(/No usable pixels/)).toBeTruthy();
  expect(screen.getByText("99.8%")).toBeTruthy();
  expect(screen.queryByText(/did not match the image dimensions/)).toBeNull();
  await user.click(screen.getByText(/Sentinel-2 image quality/));
  expect((screen.getByRole("button", { name: "View change heatmap (C)" }) as HTMLButtonElement).disabled).toBe(true);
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

it.each([true, false])("shows model output only for matching RGB hashes (%s)", async (matched) => {
  const { frames, version } = sites.BR021;
  const hash = "a".repeat(64);
  const run = {
    model: "siamese-unet-resnet34-1.0.0", model_sha256: hash, threshold: 0.17,
    sites: { BR021: { frames, version, images: [hash, hash, hash], masks: [hash, hash], heatmaps: [hash, hash],
      width: 10, height: 10, counts: { total: 100, usable_ab: 90, usable_ac: 80, flagged: 10,
        visible: 8, persistent: 6, changed_ac: 17 } } },
  } as unknown as Run;
  vi.stubGlobal("fetch", async () => Response.json({
    case_id: "BR021", sha256: { "A.png": hash, "B.png": hash, "C.png": matched ? hash : "stale" },
    frames: frames.map(f => ({ ...f, pixel_area_m2: 100, usable_fraction: 1, usable_hectares: 1,
      comparison: { total: 100, usable: 100, flagged: 64 },
      layers: { image: `${f.role}.png`, heatmap: `${f.role}-heat.png` }, threshold: 0.5 })),
  }));
  render(<ImageInspection caseId="BR021" frames={frames} run={run} />);
  const image = await screen.findByAltText("Baseline satellite RGB preview");
  Object.defineProperties(image, { naturalWidth: { value: 10 }, naturalHeight: { value: 10 } });
  fireEvent.load(image);
  if (!matched) {
    expect(screen.queryByRole("region", { name: "Model prediction" })).toBeNull();
    expect(screen.getByText(/No verified model result/)).toBeTruthy();
    return;
  }
  const panel = screen.getByRole("region", { name: "Model prediction" });
  expect(screen.getByText("0.10 ha")).toBeTruthy();
  expect(screen.getByText("0.17 ha")).toBeTruthy();
  expect(screen.queryByText("0.64 ha")).toBeNull();
  expect(screen.getByText("11.11%")).toBeTruthy();
  expect(screen.getByText("21.25%")).toBeTruthy();
  expect(panel.textContent).toContain("10 of 90 pixels flagged");
  expect(panel.textContent).toContain("6 of 8 visible");
  expect(panel.textContent).toContain("2 visible B flags fell below");
  expect(screen.getByText(/Site confidence is unverified/)).toBeTruthy();
  await userEvent.click(screen.getByText("Model details"));
  const link = screen.getByRole("link", { name: "Download model result" });
  const data = JSON.parse(decodeURIComponent(link.getAttribute("href")?.split(",")[1] ?? ""));
  expect(data.counts).toEqual(run.sites.BR021.counts);
  expect(data.predicted_hectares).toEqual({ ab: 0.1, ac: 0.17, persistent: 0.06 });
  expect(data.priority_flagged_share).toEqual({ ab: 10 / 90, ac: 17 / 80 });
  expect(data.confidence_available).toBe(false);
  expect(data.case_id).toBe("BR021");
  const requests = vi.fn(async () => new Response("incorrect image bytes"));
  vi.stubGlobal("fetch", requests);
  await userEvent.click(screen.getByRole("button", { name: "View change heatmap (C)" }));
  const next = screen.getByAltText("Follow-up satellite RGB preview");
  Object.defineProperties(next, { naturalWidth: { value: 10 }, naturalHeight: { value: 10 } });
  fireEvent.load(next);
  expect(await screen.findByText("Could not verify this model mask.")).toBeTruthy();
  expect(requests.mock.calls[0]).toContain("/evidence/BR021/model-heat-C.png");
  expect(screen.queryByAltText("Heatmap")).toBeNull();
});

it("shows the 3-date gallery, enables heatmap on B, and reports affected area only on reliable scale", async () => {
  const frames: Observation[] = [
    { role: "A", acquired: "2023-07-12", stac_id: "scene-a" },
    { role: "B", acquired: "2024-07-21", stac_id: "scene-b" },
    { role: "C", acquired: "2025-07-21", stac_id: "scene-c" },
  ];
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    case_id: "BR051",
    frames: [
      { ...frames[0], usable_fraction: 1, usable_hectares: 655.36, cloud_fraction: 0, layers: { image: "A.png" } },
      { ...frames[1], usable_fraction: 1, usable_hectares: 655.36, cloud_fraction: 0, threshold: 0.5,
        pixel_area_m2: 100, comparison: { total: 65536, usable: 65536, flagged: 25 },
        layers: { image: "B.png", heatmap: "B-heat.png", outline: "B-out.png" } },
      { ...frames[2], usable_fraction: 1, usable_hectares: null, cloud_fraction: 0, threshold: 0.5,
        layers: { image: "C.png", heatmap: "C-heat.png" },
        followup: { total: 100, usable_ab: 95, flagged: 25, visible: 20, persistent: 12, state: "eligible" } },
    ],
  })));
  render(<ImageInspection caseId="BR051" frames={frames} />);
  const gallery = await screen.findByRole("region", { name: "Before, after and follow-up satellite images" });
  expect(gallery.querySelectorAll("img")).toHaveLength(3);
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: "View change heatmap (B)" }));
  const imageB = screen.getByAltText("Comparison satellite RGB preview");
  Object.defineProperties(imageB, { naturalWidth: { value: 256 }, naturalHeight: { value: 256 } });
  fireEvent.load(imageB);
  expect(screen.getByAltText("Heatmap").getAttribute("src")).toBe("/evidence/BR051/B-heat.png");
  expect(screen.getByText("0.25 ha (25 px)")).toBeTruthy();
  await user.click(screen.getByRole("radio", { name: /C · Follow-up/ }));
  expect(screen.queryByText("0.25 ha (25 px)")).toBeNull();
  const imageC = screen.getByAltText("Follow-up satellite RGB preview");
  Object.defineProperties(imageC, { naturalWidth: { value: 256 }, naturalHeight: { value: 256 } });
  fireEvent.load(imageC);
  expect(screen.queryByAltText("Heatmap")).toBeNull();
  expect(screen.getByText(/RGB change area unavailable/)).toBeTruthy();
});

it("counts C-only changes, separates persistence, and restores the heatmap after it is hidden", async () => {
  const { frames } = sites.BR012;
  vi.stubGlobal("fetch", async () => Response.json({ case_id: "BR012",
    frames: frames.map(f => ({ ...f, threshold: 0.5, pixel_area_m2: 100, usable_hectares: 1,
      usable_fraction: 1, layers: { image: `${f.role}.png`, heatmap: `${f.role}-heat.png` },
      comparison: { total: 100, usable: 100, flagged: 24 },
      followup: { total: 100, usable_ab: 100, flagged: 4, visible: 4, persistent: 2, state: "eligible" } })),
  }));
  render(<ImageInspection caseId="BR012" frames={frames} />);
  const user = userEvent.setup();
  const select = await screen.findByRole("button", { name: "View change heatmap (C)" });
  const open = async () => {
    await user.click(select);
    const image = screen.getByAltText("Follow-up satellite RGB preview");
    Object.defineProperties(image, { naturalWidth: { value: 10 }, naturalHeight: { value: 10 } });
    fireEvent.load(image);
  };
  await open();
  expect(screen.getByText("0.24 ha (24 px)")).toBeTruthy();
  expect(screen.getByText("0.02 ha (2 px)")).toBeTruthy();
  await user.click(screen.getByRole("button", { name: "Hide change heatmap (C)" }));
  expect(screen.queryByAltText("Heatmap")).toBeNull();
  await open();
  expect(screen.getByAltText("Heatmap")).toBeTruthy();
});

it("keeps the BR021 image footprint separate from both date comparisons and model results", async () => {
  const { frames } = sites.BR021;
  vi.stubGlobal("fetch", async () => Response.json({ case_id: "BR021", frames: frames.map(f => ({
    ...f, pixel_area_m2: 100, usable_fraction: 1, cloud_fraction: 0, usable_hectares: 655.36, threshold: 0.5,
    comparison: { total: 65536, usable: 65536, flagged: f.role === "B" ? 8 : 9 },
    layers: { image: `${f.role}.png`, heatmap: `${f.role}-heat.png` },
  })) }));
  render(<ImageInspection caseId="BR021" frames={frames} run={null} />);
  const image = await screen.findByAltText("Baseline satellite RGB preview");
  Object.defineProperties(image, { naturalWidth: { value: 256 }, naturalHeight: { value: 256 } });
  fireEvent.load(image);
  expect(screen.getByText("655.36 ha").closest("details")?.open).toBe(false);
  expect(screen.getByText("0.08 ha").closest(".rgb-overview")).toBeTruthy();
  expect(screen.getByText("0.09 ha").closest(".rgb-overview")).toBeTruthy();
  expect(screen.queryByRole("meter")).toBeNull();
  expect(screen.getByText("Siamese U-Net unavailable")).toBeTruthy();
  await userEvent.click(screen.getByText(/Sentinel-2 image quality/));
  expect(screen.getByText("655.36 ha").closest("details")?.open).toBe(true);
});
