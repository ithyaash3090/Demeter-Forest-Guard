import type { QueueState } from "./cases";
import type { Observation, Site } from "./sites";

interface ReportFields {
  case_id: string;
  queue_state: QueueState | null;
  version: number;
  source: string | null;
  source_id: string | null;
  alert_date: string | null;
  frames: readonly Observation[];
}

// Match the report's nested case fields. The imagery source belongs to the site index.
export function reportFields(
  site: Site,
  queue_state: QueueState | null,
  alert: Pick<ReportFields, "source" | "source_id" | "alert_date"> | undefined,
): ReportFields {
  return {
    case_id: site.case_id,
    queue_state,
    version: site.version,
    source: alert?.source ?? null,
    source_id: alert?.source_id ?? null,
    alert_date: alert?.alert_date ?? null,
    frames: site.frames,
  };
}
