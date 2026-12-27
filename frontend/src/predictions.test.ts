import { expect, it } from "vitest";
import { disposition, type Prediction, reviewGroups, validPrediction } from "./predictions";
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
