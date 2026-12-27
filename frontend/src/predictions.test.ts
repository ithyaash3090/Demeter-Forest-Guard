import { expect, it } from "vitest";
import release from "../../ml/forest_change_v1.json";
import { parseRun, pairPriority, type Run, disposition, type Prediction, reviewGroups, validPrediction } from "./predictions";
import { sites } from "./sites";

const entry: Prediction = {
  frames: [...sites.BR021.frames], version: sites.BR021.version, width: 10, height: 10,
  images: Array(3).fill("a".repeat(64)), masks: Array(2).fill("b".repeat(64)), heatmaps: Array(2).fill("c".repeat(64)),
  counts: { total: 100, usable_ab: 90, usable_ac: 80, flagged: 10, visible: 7, persistent: 6, changed_ac: 9 },
};

it("rejects stale inputs and impossible overlay counts", () => {
  expect(validPrediction("BR021", entry)).toBe(true);
  expect(validPrediction("BR051", entry)).toBe(false);
  expect(validPrediction("BR021", { ...entry, version: 99 })).toBe(false);
  for (const patch of [{ persistent: 8 }, { visible: 11 }, { changed_ac: 5 }, { total: 98 }, { flagged: 8.5 }]) {
    expect(validPrediction("BR021", { ...entry, counts: { ...entry.counts, ...patch } })).toBe(false);
  }
});

it("gates the original flags by visibility and leaves empty or unavailable masks open", () => {
  expect(disposition(entry)).toBe("ranked");
  expect(disposition({ ...entry, counts: { ...entry.counts, visible: 6 } })).toBe("needs_clearer_imagery");
  expect(disposition({ ...entry, counts: { ...entry.counts, flagged: 0, visible: 0, persistent: 0 } })).toBe("open_review");
  expect(reviewGroups({ ranked: ["BR021"], open_review: [], needs_clearer_imagery: ["BR051"] }, null))
    .toEqual({ ranked: [], open_review: ["BR051", "BR021"], needs_clearer_imagery: [] });
});

it("requires the original checkpoint, Platt parameters and calibrated cutoff", () => {
  const frozen = release.models.siamese_unet_resnet34;
  const run = {
    model: frozen.model_version, model_sha256: frozen.checkpoint_sha256, threshold: frozen.decision_threshold,
    threshold_source: "validation_only", calibration: frozen.parameters, threshold_on_calibrated: true,
    confidence_available: false, dataset_revision: release.dataset_revision, archive_sha256: release.archive_sha256,
    sites: Object.fromEntries(Object.entries(sites).map(([id, site]) =>
      [id, { ...entry, frames: [...site.frames], version: site.version }])),
  } as Run;
  expect(parseRun(run)).toBe(run);
  for (const patch of [{ model: "forest-change-multiscale-v1" }, { model_sha256: "f".repeat(64) },
    { threshold: 0.3 }, { threshold_on_calibrated: false }, { calibration: { ...frozen.parameters, slope: 1 } }]) {
    expect(() => parseRun({ ...run, ...patch } as Run)).toThrow();
  }
});

it("separates model change shares from persistence, confidence and missing coverage", () => {
  expect(pairPriority(entry, "B")).toBe(10 / 90);
  expect(pairPriority(entry, "C")).toBe(9 / 80);
  expect(pairPriority(undefined, "B")).toBeNull();
  for (const [usable_ac, expected] of [[0, null], [80, 0]] as const) {
    expect(pairPriority({ ...entry, counts: { ...entry.counts, usable_ac, changed_ac: 0,
      visible: 0, persistent: 0 } }, "C")).toBe(expected);
  }
});

it("orders eligible alerts by the larger pair share and preserves quality holds", () => {
  const run = { sites: { BR051: entry, BR021: { ...entry, counts: { ...entry.counts, changed_ac: 40 } },
    BR012: { ...entry, counts: { ...entry.counts, usable_ab: 61, changed_ac: 65 } } } } as unknown as Run;
  const queues = reviewGroups({ ranked: ["BR051", "BR012", "BR021"], open_review: [], needs_clearer_imagery: [] }, run);
  expect(queues.ranked).toEqual(["BR021", "BR051"]);
  expect(queues.needs_clearer_imagery).toEqual(["BR012"]);
});
