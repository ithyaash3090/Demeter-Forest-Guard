import type { QueueState } from "./cases";

export interface SourceReport {
  source_alert_id: string;
  source: string;
  alert_date: string;
  latitude: number | null;
  longitude: number | null;
}

export interface CaseMetrics {
  coverage_ab: number | null;
  coverage_followup: number | null;
  persistence: number | null;
  flagged: number | null;
  visible: number | null;
  persistent: number | null;
  state: "eligible" | "needs_clearer_imagery" | "open_review";
}

export interface PriorityFactor {
  factor: string;
  available: boolean;
  awarded: number | null;
  max_points: number;
  detail: string;
}

export interface CaseRecord {
  queue_state?: QueueState;
  priority_score?: number | null;
  priority_max?: number;
  raw_priority_points?: number | null;
  available_priority_max?: number;
  priority_breakdown?: PriorityFactor[];
  missing_inputs?: string[];
  confidence_available?: boolean;
  case_id: string;
  source_id: string;
  alert_date: string;
  version: number;
  source: string;
  alerts: SourceReport[];
  metrics?: CaseMetrics;
  coverage_breakdown?: {
    threshold_pct: number;
    hold_reasons: string[];
  } | null;
  calibrated_confidence?: number | null;
  confidence_note?: string | null;
  model_score?: number | null;
  frames?: { role: string; acquired: string; stac_id: string | null }[];
  decisions?: unknown[];
}

export type CaseResult =
  | { status: "loading" }
  | { status: "unavailable" }
  | { status: "ready"; record: CaseRecord };

// Give the initial read a short deadline and allow more time on an explicit retry.
export function readSignal(signal: AbortSignal, attempt: number) {
  return AbortSignal.any([signal, AbortSignal.timeout(attempt === 0 ? 12000 : 20000)]);
}

export async function fetchCase(id: string, signal: AbortSignal): Promise<CaseRecord> {
  const res = await fetch(`/api/cases/${encodeURIComponent(id)}`, {
    headers: { Accept: "application/json" },
    cache: "no-store", signal,
  });
  if (!res.ok) throw new Error(`Case request failed (${res.status})`);
  return parseCase(await res.json(), id);
}

export function parseCase(value: unknown, id: string): CaseRecord {
  const data = value as CaseRecord | null;
  if (data?.case_id !== id || !Array.isArray(data.alerts) ||
      typeof data.alert_date !== "string" || !Number.isFinite(Date.parse(data.alert_date)) ||
      typeof data.source_id !== "string" || !data.source_id.trim() ||
      typeof data.source !== "string" || !Number.isSafeInteger(data.version) || data.version < 1 ||
      data.alerts.some((report: SourceReport) => !report ||
        typeof report.source_alert_id !== "string" || typeof report.source !== "string" ||
        typeof report.alert_date !== "string" || !Number.isFinite(Date.parse(report.alert_date)))) {
    throw new Error("Case response has invalid source reports");
  }
  return data;
}
