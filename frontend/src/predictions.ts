import { useEffect, useState } from "react";
import { readSignal } from "./caseApi";
import type { QueueState } from "./cases";
import { type Observation, type SiteId, siteIds, sites } from "./sites";

export const reviewLabels = {
  ranked: "Change flagged",
  needs_clearer_imagery: "Needs clearer imagery",
  open_review: "Open review",
};

interface Counts {
  total: number;
  usable_ab: number;
  usable_ac: number;
  flagged: number;
  changed_ac: number;
  visible: number;
  persistent: number;
}

export interface Prediction {
  version: number;
  frames: Observation[];
  width: number;
  height: number;
  images: string[];
  masks: string[];
  counts: Counts;
}

export interface Run {
  model: "forest-change-multiscale-v1";
  model_sha256: string;
  threshold: number;
  threshold_source: "validation_only";
  confidence_available: false;
  dataset_revision: string;
  archive_sha256: string;
  sites: Record<SiteId, Prediction>;
}

const sha = (value: unknown) => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
const integer = (value: number) => Number.isSafeInteger(value) && value >= 0;

export function validPrediction(id: SiteId, entry: Prediction) {
  const site = sites[id];
  if (!entry || entry.version !== site.version || !Array.isArray(entry.frames) || entry.frames.length !== 3 ||
      !Array.isArray(entry.images) || entry.images.length !== 3 || !entry.images.every(sha) ||
      !Array.isArray(entry.masks) || entry.masks.length !== 2 || !entry.masks.every(sha) ||
      !integer(entry.width) || !integer(entry.height) || !entry.counts) return false;
  const { total, usable_ab, usable_ac, flagged, changed_ac, visible, persistent } = entry.counts;
  return [total, usable_ab, usable_ac, flagged, changed_ac, visible, persistent].every(integer) &&
    total > 0 && total === entry.width * entry.height &&
    usable_ab <= total && usable_ac <= total && flagged <= usable_ab && changed_ac <= usable_ac &&
    visible <= flagged && visible <= usable_ac && flagged - visible <= total - usable_ac &&
    persistent <= visible && persistent <= changed_ac && changed_ac - persistent <= usable_ac - visible &&
    site.frames.every(({ role, acquired, stac_id }, i) => {
      const frame = entry.frames[i];
      return frame?.role === role && frame.acquired === acquired && frame.stac_id === stac_id;
    });
}

export function parseRun(data: Run): Run {
  if (data?.model !== "forest-change-multiscale-v1" || !sha(data.model_sha256) ||
      data.archive_sha256 !== "424931a075f00f8cf21d4d2f622df688de559494844df4876b59bde13d3d855d" ||
      data.dataset_revision !== "e8b25bf09c85ec85633d1b1b554f7bb23e47724d" ||
      data.threshold_source !== "validation_only" || data.confidence_available !== false ||
      !Number.isFinite(data.threshold) || data.threshold <= 0 || data.threshold > 1 ||
      !siteIds.every(id => validPrediction(id, data.sites?.[id]))) throw new Error("Invalid prediction run");
  return data;
}

export function usePredictions(attempt: number) {
  const [run, setRun] = useState<Run | null>();
  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        const response = await fetch("/evidence/model-results.json", {
          signal: readSignal(controller.signal, attempt), cache: "no-store",
        });
        if (!response.ok) throw new Error("Missing model results");
        const next = parseRun(await response.json());
        if (!controller.signal.aborted) setRun(next);
      } catch {
        if (!controller.signal.aborted) setRun(null);
      }
    })();
    return () => controller.abort();
  }, [attempt]);
  return run;
}

export function disposition(entry?: Prediction): QueueState {
  if (!entry) return "open_review";
  const { total, usable_ab, flagged, visible } = entry.counts;
  if (usable_ab / total < 0.7 || (flagged && visible / flagged < 0.7)) return "needs_clearer_imagery";
  return flagged ? "ranked" : "open_review";
}

// The API identifies the reviewable cases. Its seeded scores never order model results.
export function reviewGroups(groups: Record<QueueState, SiteId[]>, run: Run | null) {
  const result: Record<QueueState, SiteId[]> = { ranked: [], needs_clearer_imagery: [], open_review: [] };
  const indexed = new Set(Object.values(groups).flat());
  for (const id of siteIds) {
    if (indexed.has(id)) result[disposition(run?.sites[id])].push(id);
  }
  return result;
}
