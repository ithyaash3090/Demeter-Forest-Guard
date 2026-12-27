import { expect, it } from "vitest";
import { calendar, schedule } from "./schedule";

function queues(action: string) {
  return { ranked: [], open_review: [{ case_id: "BR041", latest_decision: {
    case_id: "BR041", decision_id: 2, action, created_at: "2026-12-30T12:00:00",
  }}], needs_clearer_imagery: [] };
}

it("uses calendar days across years and exports an all-day event without reviewer fields", () => {
  const [item] = schedule(queues("request_imagery"));
  expect(item.due).toBe("2027-01-02");
  expect(calendar(item)).toContain("DTSTART;VALUE=DATE:20270102\r\n");
  expect(schedule(queues("monitor"))[0].due).toBe("2027-01-06");
});

it("drops reminders when a later decision ends monitoring", () => {
  expect(schedule(queues("dismiss"))).toEqual([]);
  expect(schedule(queues("escalate"))).toEqual([]);
});
