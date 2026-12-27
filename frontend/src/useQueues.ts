import { useEffect, useState } from "react";
import { readSignal } from "./caseApi";
import { type QueueState, queues } from "./cases";
import { type SiteId, siteIds } from "./sites";

type Groups = Record<QueueState, SiteId[]>;
export const queueNames = Object.keys(queues) as QueueState[];

export function indexedGroups(payload: unknown, onRow?: (id: SiteId, state: QueueState, row: {
  latest_decision?: { action?: string } | null;
}) => void): Groups {
  const groups: Groups = { ranked: [], needs_clearer_imagery: [], open_review: [] };
  if (!payload || typeof payload !== "object") throw new Error("Invalid queue response");
  const seen = new Set<SiteId>();
  for (const state of queueNames) {
    const rows = (payload as Record<string, unknown>)[state];
    if (!Array.isArray(rows)) throw new Error("Missing queue");
    for (const row of rows) {
      // Fixtures and unindexed cases have no matching footprint in this map.
      const id = siteIds.find(site => site === row?.case_id);
      if (!id) continue;
      if (seen.has(id) || row.queue_state !== state) throw new Error("Ambiguous case placement");
      seen.add(id);
      groups[state].push(id);
      onRow?.(id, state, row);
    }
  }
  return groups;
}

export function useQueues(attempt = 0) {
  const [result, setResult] = useState<{ groups: Groups; escalated: SiteId[] } | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    setOffline(false);
    const controller = new AbortController();
    void (async () => {
      try {
        const signal = readSignal(controller.signal, attempt);
        const response = await fetch("/api/cases", { signal, cache: "no-store" });
        if (response.status === 401 && !controller.signal.aborted) {
          window.location.replace("/api/login");
          return;
        }
        if (!response.ok) throw new Error("Queues unavailable");
        const escalated: SiteId[] = [];
        const groups = indexedGroups(await response.json(), (id, _, row) => {
          if (row.latest_decision?.action === "escalate") escalated.push(id);
        });
        if (!controller.signal.aborted) setResult({ groups, escalated });
      } catch {
        if (!controller.signal.aborted) setOffline(true);
      }
    })();
    return () => controller.abort();
  }, [attempt]);

  return { groups: result?.groups, escalated: result?.escalated ?? [], sample: !result, offline };
}
