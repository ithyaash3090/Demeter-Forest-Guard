import release from "../../ml/forest_change_v1.json";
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
  pixel_area_m2?: 100 | null;
  screening?: {
    queue: QueueState;
    priority: number | null;
    mean_flag_score: number | null;
    missing_inputs: string[];
  };
}

const unet = release.models.siamese_unet_resnet34;

export interface Run {
  model: "siamese-unet-resnet34-1.0.0";
  calibration: typeof unet.parameters;
  threshold_on_calibrated: true;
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
  return (entry.pixel_area_m2 == null || entry.pixel_area_m2 === 100) &&
    [total, usable_ab, usable_ac, flagged, changed_ac, visible, persistent].every(integer) &&
    total > 0 && total === entry.width * entry.height &&
    usable_ab <= total && usable_ac <= total && flagged <= usable_ab && changed_ac <= usable_ac &&
    visible <= flagged && visible <= usable_ac && flagged - visible <= total - usable_ac &&
    persistent <= visible && persistent <= changed_ac && changed_ac - persistent <= usable_ac - visible &&
    validScreening(entry) && site.frames.every(({ role, acquired, stac_id }, i) => {
      const frame = entry.frames[i];
      return frame?.role === role && frame.acquired === acquired && frame.stac_id === stac_id;
    });
}

function validScreening(entry: Prediction) {
  if (entry.screening === undefined) return true; // Legacy, unranked mask catalogue.
  if (!entry.screening || entry.screening.queue !== disposition(entry)) return false;
  const { priority, mean_flag_score: strength, queue } = entry.screening;
  if (entry.counts.flagged ? typeof strength !== "number" || !Number.isFinite(strength) ||
      strength < 0 || strength > 1 : strength !== null) return false;
  return queue === "ranked" ? typeof priority === "number" && Number.isFinite(priority) &&
    priority >= 0 && priority <= 100 : priority === null;
}

export function parseRun(data: Run): Run {
  if (data?.model !== unet.model_version || data.model_sha256 !== unet.checkpoint_sha256 ||
      data.archive_sha256 !== release.archive_sha256 || data.dataset_revision !== release.dataset_revision ||
      data.threshold_source !== release.threshold_selected_on || data.confidence_available !== false ||
      data.threshold !== unet.decision_threshold || data.threshold_on_calibrated !== true ||
      data.calibration?.method !== unet.parameters.method ||
      data.calibration.slope !== unet.parameters.slope || data.calibration.intercept !== unet.parameters.intercept ||
      !siteIds.every(id => validPrediction(id, data.sites?.[id]))) throw new Error("Invalid prediction run");
  return data;
}

export function usePredictions(attempt: number, enabled = true) {
  const [run, setRun] = useState<Run | null>();
  useEffect(() => {
    if (!enabled) return;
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
  }, [attempt, enabled]);
  return enabled ? run : null;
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
  if (run) result.ranked.sort((a, b) =>
    (run.sites[b].screening?.priority ?? -1) - (run.sites[a].screening?.priority ?? -1));
  return result;
}
