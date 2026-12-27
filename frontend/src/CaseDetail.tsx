import { useRef } from "react";
import { ClipboardPen, Satellite } from "lucide-react";
import { reviewLabels, type Run } from "./predictions";
import { SourceReports } from "./SourceReports";
import type { CaseResult } from "./caseApi";
import { type QueueState, samples } from "./cases";
import { ImageInspection } from "./ImageInspection";
import { reportFields } from "./report";
import { historyFor } from "./decisions";
import { Review } from "./Review";
import { dateLabel, type SiteId, sites } from "./sites";

import "./inspection.css";

interface Props {
  selected: SiteId;
  placement: QueueState | null;
  labels?: Record<QueueState, string>;
  run?: Run | null;
  result: CaseResult;
  onRetry: () => void;
}

export function CaseDetail({ selected, placement, labels = reviewLabels, run, result, onRetry }: Props) {
  const decision = useRef<HTMLDetailsElement>(null);
  const record = result.status === "ready" ? result.record : undefined;
  const { title } = samples[selected];
  const site = sites[selected];
  const aligned = record?.frames === undefined || (
    Array.isArray(record.frames) && record.version === site.version &&
    record.frames.length === site.frames.length && site.frames.every((frame, index) => {
      const live = record.frames?.[index];
      return live?.role === frame.role && live.acquired === frame.acquired && live.stac_id === frame.stac_id;
    })
  );
  const report = reportFields(site, placement, record);
  return (
    <section id="case-evidence" className="detail" tabIndex={-1} aria-label="Case details">
      <div className="detail-heading">
        <h2>{title}</h2>
        {!title.includes(selected) && <span className="case-id">{selected}</span>}
        {report.queue_state
          ? <span className={`status ${report.queue_state}`}>{labels[report.queue_state]}</span>
          : <span className="status open_review">Queue status unavailable</span>}
        {aligned && record?.frames && historyFor(record) && (
          <button type="button" className="review-jump" onClick={() => {
            if (!decision.current) return;
            decision.current.open = true;
            decision.current.querySelector("input")?.focus({ preventScroll: true });
            decision.current.scrollIntoView?.({ block: "start" });
          }}>
            <ClipboardPen size={16} aria-hidden="true" /> Record decision
          </button>
        )}
      </div>
      {!aligned && <p role="alert">Saved evidence differs from the image index for this site. Review and export are paused until the images match.</p>}
      {aligned && <ImageInspection key={`inspection-${selected}`} caseId={selected} frames={report.frames} run={run} />}
      {record?.frames && aligned && <Review decisionRef={decision} key={`review-${record.case_id}`} record={record} />}
      <details className="sources" key={selected}>
        <summary><Satellite aria-hidden="true" size={16} />Alert history · Source details</summary>
        <p>Case {report.case_id} · Evidence v{record?.version ?? report.version}</p>
        <p>Demo alert date · {report.alert_date
          ? <time dateTime={report.alert_date}>{dateLabel(report.alert_date)}</time>
          : "Unavailable"}</p>
        {aligned && report.frames.map(({ role, stac_id }) => (
          <p key={role}>{role} · <code>{stac_id}</code></p>
        ))}
        {record && <SourceReports result={result} />}
      </details>
      {!record && <SourceReports result={result} onRetry={onRetry} />}
      {record && record.frames === undefined && (
        <p role="alert">The service omitted acquisition details. Only the local image index is available.</p>
      )}
    </section>
  );
}
