import { expect, it } from "vitest";
import release from "../../ml/forest_change_v1.json";
import { parseRun, type Run, disposition, type Prediction, reviewGroups, validPrediction } from "./predictions";
import { modelHtml, modelReport } from "./modelReport";
import { sites } from "./sites";

const entry: Prediction = {
  frames: [...sites.BR021.frames], version: sites.BR021.version, width: 10, height: 10,
  images: Array(3).fill("a".repeat(64)), masks: Array(2).fill("b".repeat(64)),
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

it("orders by model priority across demo groups and rejects scores on held cases", () => {
  const screening = { queue: "ranked" as const, priority: 50, mean_flag_score: 0.5, missing_inputs: [] };
  const run = { sites: {
    BR051: { ...entry, screening },
    BR021: { ...entry, screening: { ...screening, priority: 80 } },
  } } as unknown as Run;
  const groups = reviewGroups({ ranked: ["BR051"], needs_clearer_imagery: [], open_review: ["BR021"] }, run);
  expect(groups.ranked).toEqual(["BR021", "BR051"]);
  expect(validPrediction("BR021", { ...entry, screening })).toBe(true);
  expect(validPrediction("BR021", { ...entry, screening, counts: { ...entry.counts, visible: 6 } })).toBe(false);
  expect(validPrediction("BR021", { ...entry, screening: { ...screening, priority: 101 } })).toBe(false);
});

it("keeps C-only flags, persistence, visibility and area distinct in both reports", () => {
  const run = { model: release.models.siamese_unet_resnet34.model_version, model_sha256: "a".repeat(64),
    sites: { BR021: { ...entry, pixel_area_m2: 100 } } } as unknown as Run;
  const report = modelReport("BR021", run);
  expect(report).toMatchObject({ visibility: 0.7, persistence: 6 / 7, flagged_ha: 0.1,
    changed_ac_ha: 0.09, persistent_ha: 0.06, confidence_available: false });
  expect(modelHtml(report)).toContain("85.7% · 0.06 ha");
  run.sites.BR021 = { ...entry, counts: { ...entry.counts, usable_ac: 0, changed_ac: 0, visible: 0, persistent: 0 } };
  const held = modelReport("BR021", run);
  expect(held).toMatchObject({ visibility: 0, persistence: null, persistent_ha: null,
    flagged_ha: null, changed_ac_ha: null, state: "needs_clearer_imagery" });
  expect(modelHtml(held)).toContain("Clearer imagery needed");
});
