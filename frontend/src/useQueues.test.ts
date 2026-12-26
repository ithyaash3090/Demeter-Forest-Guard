import { expect, it } from "vitest";
import { indexedGroups } from "./useQueues";

it("preserves backend rank order and excludes unindexed fixtures", () => {
  const response = {
    ranked: ["SIM-CLEAR", "BR021", "BR051"].map(case_id => ({ case_id, queue_state: "ranked" })),
    needs_clearer_imagery: [{ case_id: "BR012", queue_state: "needs_clearer_imagery" }],
    open_review: [],
  };
  expect(indexedGroups(response)).toEqual({
    ranked: ["BR021", "BR051"], needs_clearer_imagery: ["BR012"], open_review: [],
  });
});

it("rejects conflicting queue placements and missing groups", () => {
  const row = { case_id: "BR021", queue_state: "ranked" };
  expect(() => indexedGroups({ ranked: [row] })).toThrow("Missing queue");
  expect(() => indexedGroups({
    ranked: [row], needs_clearer_imagery: [], open_review: [{ ...row, queue_state: "open_review" }],
  })).toThrow("Ambiguous case placement");
});
