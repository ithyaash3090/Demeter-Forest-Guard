import { type SiteId, siteIds } from "../sites";

export interface Reminder {
  site: SiteId;
  key: string;
  reason: string;
  due: string;
}

export function localDay(date = new Date(), days = 0) {
  const copy = new Date(date.getFullYear(), date.getMonth(), date.getDate() + days, 12);
  return [copy.getFullYear(), String(copy.getMonth()+1).padStart(2,"0"), String(copy.getDate()).padStart(2,"0")].join("-");
}

export function schedule(payload: Record<string, unknown[]>) {
  const reminders: Reminder[] = [];
  for (const state of ["ranked","needs_clearer_imagery","open_review"]) {
    const cases = payload[state];
    if (!Array.isArray(cases)) throw new Error("Incomplete queues");
    for (const entry of cases) {
      const row = entry as { case_id: string; latest_decision?: {
        case_id: string; decision_id: number; created_at: string; action: string;
      } };
      const d = row.latest_decision;
      const site = siteIds.find(id => id === row.case_id);
      if (!site || !d || !["monitor","request_imagery"].includes(d.action)) continue;
      if (d.case_id !== site || !Number.isSafeInteger(d.decision_id) || !Number.isFinite(Date.parse(d.created_at))) {
        throw new Error("Invalid reminder source");
      }
      const imagery = d.action === "request_imagery";
      reminders.push({
        site, key: `demeter.followup.${site}.${d.decision_id}.${Date.parse(d.created_at)}`,
        reason: imagery ? "Check for clearer imagery" : "Review monitored site",
        due: localDay(new Date(d.created_at), imagery ? 3 : 7),
      });
    }
  }
  return reminders;
}

export function calendar(row: Reminder) {
  const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
  return [
    "BEGIN:VCALENDAR","VERSION:2.0","PRODID:-//Demeter//Forest Guard//EN",
    "BEGIN:VEVENT",`UID:${row.key}@demeter.local`,`DTSTAMP:${stamp}`,
    `DTSTART;VALUE=DATE:${row.due.replaceAll("-", "")}`,
    `SUMMARY:${row.reason} - ${row.site}`,
    "BEGIN:VALARM","ACTION:DISPLAY","TRIGGER:-P1D","DESCRIPTION:Forest review tomorrow",
    "END:VALARM","END:VEVENT","END:VCALENDAR","",
  ].join("\r\n");
}
