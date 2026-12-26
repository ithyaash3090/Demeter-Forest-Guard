import { type CaseRecord, fetchCase } from "./caseApi";

export const actions = {
  escalate: "Escalate",
  monitor: "Monitor",
  request_imagery: "Request clearer imagery",
  dismiss: "Dismiss",
};
export type Action = keyof typeof actions;

export interface DecisionInput {
  action: Action;
  reviewer: string;
  reason: string;
  notes: string;
}

export interface Decision extends DecisionInput {
  decision_id: number;
  case_id: string;
  created_at: string;
  evidence_version: number;
}

function isDecision(value: unknown, id: string): value is Decision {
  if (!value || typeof value !== "object") return false;
  const row = value as Partial<Decision>;
  return row.case_id === id && Number.isSafeInteger(row.decision_id) &&
    typeof row.action === "string" && Object.hasOwn(actions, row.action) &&
    typeof row.reviewer === "string" && !!row.reviewer.trim() &&
    typeof row.reason === "string" && !!row.reason.trim() && typeof row.notes === "string" &&
    typeof row.created_at === "string" && Number.isFinite(Date.parse(row.created_at)) &&
    typeof row.evidence_version === "number" && Number.isSafeInteger(row.evidence_version) &&
    row.evidence_version > 0;
}

export function historyFor(record: CaseRecord): readonly Decision[] | null {
  const rows = record.decisions;
  if (!Array.isArray(rows) || !rows.every(row => isDecision(row, record.case_id))) return null;
  const ids = new Set(rows.map(row => row.decision_id));
  return ids.size === rows.length ? rows : null;
}

export function sameHistory(rows: readonly Decision[] | null, expected: readonly Decision[]) {
  return rows?.length === expected.length && rows.every((row, i) => {
    const other = expected[i];
    return !!row && row.decision_id === other.decision_id && row.case_id === other.case_id &&
      row.action === other.action && row.reviewer === other.reviewer && row.created_at === other.created_at &&
      row.reason === other.reason && row.notes === other.notes && row.evidence_version === other.evidence_version;
  });
}

export async function saveDecision(record: CaseRecord, rows: readonly Decision[], input: DecisionInput) {
  // The server assigns the evidence revision. Recheck it before sending a write.
  const current = await fetchCase(record.case_id, AbortSignal.timeout(15000));
  const history = historyFor(current);
  if (!history || !sameHistory(history, rows) || current.source_id !== record.source_id ||
      current.version !== record.version) {
    return { status: "changed" } as const;
  }
  const response = await fetch(`/api/cases/${encodeURIComponent(record.case_id)}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({
      ...input, expected_version: record.version,
      expected_last_decision_id: rows.at(-1)?.decision_id ?? 0,
    }),
    signal: AbortSignal.timeout(15000),
  });
  if (response.status === 409) return { status: "changed" } as const;
  if (response.status === 422) return { status: "invalid" } as const;
  if (!response.ok) throw new Error("Unconfirmed save");
  const saved: unknown = await response.json();
  if (!isDecision(saved, record.case_id) || saved.action !== input.action ||
      saved.reviewer !== input.reviewer || saved.reason !== input.reason || saved.notes !== input.notes ||
      history.some(row => row.decision_id === saved.decision_id)) {
    throw new Error("Unexpected decision receipt");
  }
  return { status: "saved", rows: [...history, saved], version: saved.evidence_version } as const;
}
