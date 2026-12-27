import { useEffect, useState } from "react";
import { readSignal } from "./caseApi";
import { type QueueState, queues, samples } from "./cases";
import { type SiteId, siteIds } from "./sites";

type Groups = Record<QueueState, SiteId[]>;
export const queueNames = Object.keys(queues) as QueueState[];
const fixtures: Groups = { ranked: [], needs_clearer_imagery: [], open_review: [] };
for (const id of Object.keys(samples) as SiteId[]) fixtures[samples[id].queue_state].push(id);

export function indexedGroups(payload: unknown): Groups {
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
    }
  }
  return groups;
}

export function useQueues(attempt = 0) {
  const [groups, setGroups] = useState<Groups | null>(null);
  const [escalated, setEscalated] = useState<SiteId[]>([]);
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
        const payload = await response.json();
        const result = indexedGroups(payload);
        if (!controller.signal.aborted) {
          setGroups(result);
          setEscalated(queueNames.flatMap(state => result[state].filter(id =>
            payload[state].some((row: { case_id: string; latest_decision?: { action: string } }) =>
              row.case_id === id && row.latest_decision?.action === "escalate"))));
        }
      } catch {
        if (!controller.signal.aborted) setOffline(true);
      }
    })();
    return () => controller.abort();
  }, [attempt]);

  return { groups: groups ?? fixtures, sample: !groups, offline, escalated };
}
