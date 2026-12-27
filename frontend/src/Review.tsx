import { type FormEvent, useEffect, useRef, useState } from "react";
import type { CaseRecord } from "./caseApi";
import { type Action, actions, historyFor, saveDecision } from "./decisions";
import { Handover } from "./Handover";
import "./review.css";

type Status = "idle" | "saving" | "saved" | "invalid" | "changed" | "uncertain" | "versionMismatch";

const messages = {
  idle: "",
  saving: "Saving decision…",
  saved: "Decision saved.",
  invalid: "Choose an action and enter both a reviewer and a reason.",
  changed: "The evidence or history changed. Reload the case before deciding.",
  uncertain: "Could not confirm the save. Reload and check the history before trying again.",
  versionMismatch: "Saved against a newer evidence version. Reload and review the new evidence.",
};

export function Review({ record }: { record: CaseRecord }) {
  const savedHistory = useRef<HTMLHeadingElement>(null);
  const [rows, setRows] = useState(() => historyFor(record));
  const [status, setStatus] = useState<Status>("idle");
  const blocked = status === "saving" || status === "changed" ||
    status === "uncertain" || status === "versionMismatch";

  useEffect(() => {
    // A disabled submit button loses focus while the save is in flight.
    if (status === "saved" && document.activeElement === document.body) savedHistory.current?.focus();
  }, [status]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (blocked || !rows) return;
    const form = event.currentTarget;
    const data = new FormData(form);
    const value = (name: string) => String(data.get(name) ?? "").trim();
    const action = value("action");
    const reviewer = value("reviewer");
    const reason = value("reason");
    if (!Object.hasOwn(actions, action) || !reviewer || !reason) {
      setStatus("invalid");
      return;
    }
    setStatus("saving");
    try {
      const result = await saveDecision(record, rows, {
        action: action as Action, reviewer, reason, notes: value("notes"),
      });
      if (result.status !== "saved") {
        setStatus(result.status);
        return;
      }
      setRows(result.rows);
      setStatus(result.version === record.version ? "saved" : "versionMismatch");
      form.reset();
    } catch {
      setStatus("uncertain");
    }
  }

  if (!rows) return <p role="status">Decision history unavailable. Reload before saving a review.</p>;
  return (
    <section className="review" aria-label="Case review">
      <details className="demo-review">
        <summary>Record a demo decision</summary>
        <form onSubmit={submit} onChange={() => {
          if (status === "invalid" || status === "saved") setStatus("idle");
        }}>
          <fieldset disabled={blocked}>
            <legend>Reviewer and decision</legend>
            <label>Reviewer<input name="reviewer" required autoComplete="off" /></label>
            <label>Action
              <select name="action" defaultValue="" required>
                <option value="" disabled>Choose an action</option>
                {Object.entries(actions).map(([value, label]) => (
                  <option value={value} key={value}>{label}</option>
                ))}
              </select>
            </label>
            <label>Reason<textarea name="reason" required rows={2} /></label>
            <label>Notes (optional)<textarea name="notes" rows={2} /></label>
            <button type="submit">Save decision</button>
          </fieldset>
          {status !== "idle" && (
            <p role={status === "saved" || status === "saving" ? "status" : "alert"}>{messages[status]}</p>
          )}
        </form>
      </details>
      <section aria-label="Decision history">
        <h3 ref={savedHistory} tabIndex={-1}>Decision history · Simulation</h3>
        <p>{record.case_id} · Evidence v{record.version} · This report contains saved demo reviews and simulated queue scores.</p>
        {rows.length === 0 ? <p>No decisions recorded.</p> : (
          <ol>{rows.map(row => (
            <li key={row.decision_id} data-decision-id={row.decision_id}
              data-case-id={row.case_id} data-action={row.action}>
              <strong>{actions[row.action]} · {row.reviewer}</strong>
              <p><time dateTime={row.created_at}>{row.created_at}</time> · Evidence v{row.evidence_version}</p>
              <p>Reason · {row.reason}</p>
              {row.notes && <p>Notes · {row.notes}</p>}
            </li>
          ))}</ol>
        )}
      </section>
      <Handover record={record} rows={rows} disabled={blocked} />
    </section>
  );
}
