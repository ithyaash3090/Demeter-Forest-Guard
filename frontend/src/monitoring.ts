import { indexedGroups } from "./useQueues";
import type { QueueState } from "./cases";
import { actions } from "./decisions";
import type { SiteId } from "./sites";

function count(value: unknown) {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

export function monitoringRow(id: SiteId, queue: QueueState, row: {
  metrics?: { persistent?: number; visible?: number; persistence?: number };
  latest_decision?: { action?: string } | null;
}) {
  const action = row.latest_decision?.action;
  const decision = row.latest_decision === null ? "Pending" :
    action && Object.hasOwn(actions, action) ? actions[action as keyof typeof actions] : "Unknown";
  const rate = row.metrics?.persistence;
  return {
    id, queue, decision,
    persistent: count(row.metrics?.persistent),
    visible: count(row.metrics?.visible),
    rate: typeof rate === "number" && rate >= 0 && rate <= 1 ? rate : null,
  };
}

export type MonitoringRow = ReturnType<typeof monitoringRow>;

export function rankings(rows: MonitoringRow[]) {
  return rows.filter(row => row.queue === "ranked" && row.rate !== null)
    .sort((a, b) => (b.rate ?? 0) - (a.rate ?? 0) ||
      (b.persistent ?? 0) - (a.persistent ?? 0) || a.id.localeCompare(b.id));
}

export function monitoringCsv(rows: MonitoringRow[]) {
  const ranks = new Map(rankings(rows).map((row, i) => [row.id, i + 1]));
  // Only indexed IDs, fixed labels and validated numbers enter the spreadsheet.
  return [
    "site_id,queue,latest_simulated_decision,persistent_pixels,visible_flagged_pixels,persistence_ratio,persistence_rank",
    ...rows.map(row => [row.id, row.queue, row.decision, row.persistent, row.visible,
      row.rate, ranks.get(row.id)].join(",")),
    "",
  ].join("\r\n");
}

export function snapshot(payload: unknown) {
  const data: MonitoringRow[] = [];
  const groups = indexedGroups(payload, (id, state, row) => data.push(monitoringRow(id, state, row)));
  return { groups, data };
}
