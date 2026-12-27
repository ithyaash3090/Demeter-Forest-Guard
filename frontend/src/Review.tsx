import { type FormEvent, type Ref, useEffect, useRef, useState } from "react";
import type { CaseRecord } from "./caseApi";
import { type Action, actions, historyFor, saveDecision } from "./decisions";
import { Handover } from "./Handover";
import type { ReviewerFeedbackEntry } from "./reportFiles";
import "./review.css";

const feedbackClasses = {
  confirmed_forest_loss: "Confirmed forest loss",
  seasonal_crops: "Seasonal crops",
  burn_or_fire: "Burn or fire",
  regrowth: "Regrowth",
  cloud_or_shadow_artifact: "Cloud or shadow artifact",
  uncertain: "Uncertain",
} as const;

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

export function Review({ record, decisionRef }: { record: CaseRecord; decisionRef?: Ref<HTMLDetailsElement> }) {
  const savedHistory = useRef<HTMLHeadingElement>(null);
  const [rows, setRows] = useState(() => historyFor(record));
  const [status, setStatus] = useState<Status>("idle");
  const [feedbackRows, setFeedbackRows] = useState<ReviewerFeedbackEntry[]>([]);
  const [feedbackLoaded, setFeedbackLoaded] = useState(false);
  const [feedbackStatus, setFeedbackStatus] = useState<"" | "saving" | "saved" | "error">("");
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
      <details className="add-decision" ref={decisionRef}>
        <summary>Add a decision</summary>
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
        <h3 ref={savedHistory} tabIndex={-1}>Decision history</h3>
        <p>{record.case_id} · Evidence v{record.version} · Practice reviews and reports</p>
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
      <Handover record={record} rows={rows} disabled={blocked} feedback={feedbackRows} />
      <details
        className="feedback-section"
        onToggle={event => {
          if (!event.currentTarget.open || feedbackLoaded) return;
          setFeedbackLoaded(true);
          void fetch(`/api/cases/${encodeURIComponent(record.case_id)}/feedback`, { cache: "no-store" })
            .then(res => (res.ok ? res.json() : []))
            .then((items: unknown) => {
              if (Array.isArray(items)) setFeedbackRows(items as ReviewerFeedbackEntry[]);
            })
            .catch(() => undefined);
        }}
      >
        <summary>Reviewer feedback (non-training)</summary>
        <p className="feedback-note">
          Impressions recorded here are flagged separate from ML training labels (<code>not_training_label=true</code>).
        </p>
        <form onSubmit={async event => {
          event.preventDefault();
          const form = event.currentTarget;
          const data = new FormData(form);
          const reviewer = String(data.get("reviewer") ?? "").trim();
          const classification = String(data.get("classification") ?? "").trim();
          const notes = String(data.get("notes") ?? "").trim();
          if (!reviewer || !Object.hasOwn(feedbackClasses, classification)) {
            setFeedbackStatus("error");
            return;
          }
          setFeedbackStatus("saving");
          try {
            const res = await fetch(`/api/cases/${encodeURIComponent(record.case_id)}/feedback`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                reviewer,
                classification,
                notes,
                evidence_version: record.version,
              }),
            });
            if (!res.ok) throw new Error();
            const saved = (await res.json()) as ReviewerFeedbackEntry;
            setFeedbackRows(prev => [...prev, saved]);
            setFeedbackStatus("saved");
            form.reset();
          } catch {
            setFeedbackStatus("error");
          }
        }}>
          <fieldset disabled={feedbackStatus === "saving"}>
            <legend>Non-training reviewer correction</legend>
            <label>Feedback reviewer<input name="reviewer" required autoComplete="off" /></label>
            <label>Observed class
              <select name="classification" defaultValue="" required>
                <option value="" disabled>Choose observation</option>
                {Object.entries(feedbackClasses).map(([value, label]) => (
                  <option value={value} key={value}>{label}</option>
                ))}
              </select>
            </label>
            <label>Feedback notes (optional)<textarea name="notes" rows={2} /></label>
            <button type="submit">Save feedback (non-training)</button>
          </fieldset>
          {feedbackStatus === "saved" && <p role="status">Feedback saved (marked non-training).</p>}
          {feedbackStatus === "error" && <p role="alert">Could not save feedback. Check reviewer and class.</p>}
        </form>
        {feedbackRows.length > 0 && (
          <section className="feedback-list" aria-label="Recorded reviewer feedback">
            {feedbackRows.map(fb => (
              <article key={fb.feedback_id} data-not-training-label={String(fb.not_training_label)}>
                <strong>{feedbackClasses[fb.classification as keyof typeof feedbackClasses] ?? fb.classification} · {fb.reviewer}</strong>
                <p>{fb.created_at} · Evidence v{fb.evidence_version} · Not a training label</p>
                {fb.notes && <p>Notes · {fb.notes}</p>}
              </article>
            ))}
          </section>
        )}
      </details>
    </section>
  );
}
