import { FieldKit } from "./field-evidence/FieldKit";
import { MousePointerClick, Satellite } from "lucide-react";
import type { ReactNode } from "react";
import type { CaseRecord } from "./caseApi";
import { type QueueState, queues, samples } from "./cases";
import { ImageInspection } from "./ImageInspection";
import { reportFields } from "./report";
import { Review } from "./Review";
import { dateLabel, type SiteId, sites } from "./sites";

import "./inspection.css";

interface Props {
  selected: SiteId | null;
  placement: QueueState | null;
  record?: CaseRecord;
  children?: ReactNode;
}

export function CaseDetail({ selected, placement, record, children }: Props) {
  if (!selected) {
    return (
      <div className="empty-detail">
        <MousePointerClick aria-hidden="true" />
        Select a site to inspect its acquisition dates and review status.
      </div>
    );
  }

  const { title, prompt } = samples[selected];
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
        {report.queue_state
          ? <span className={`status ${report.queue_state}`}>{queues[report.queue_state]}</span>
          : <span className="status open_review">Queue status unavailable</span>}
      </div>
      <p>{prompt}</p>
      {!aligned && <p role="alert">Saved evidence differs from the image index for this site. Review and export are paused until the images match.</p>}
      {aligned && <ImageInspection key={`inspection-${selected}`} caseId={selected} frames={report.frames} />}
      <details key={selected}>
        <summary><Satellite aria-hidden="true" size={16} />{site.source} · Source details</summary>
        <p>Case {report.case_id} · Evidence v{record?.version ?? report.version}</p>
        {report.source_id && <p>Alert {report.source_id} · {report.source}</p>}
        <p>Alert date · {report.alert_date
          ? <time dateTime={report.alert_date}>{dateLabel(report.alert_date)}</time>
          : "Unavailable"}</p>
        {aligned && report.frames.map(({ role, stac_id }) => (
          <p key={role}>{role} · <code>{stac_id}</code></p>
        ))}
      </details>
      {children}
      {aligned && <FieldKit key={`field-kit-${selected}`} site={site} />}
      {record && record.frames === undefined && (
        <p role="alert">The service omitted acquisition details. Only the local image index is available.</p>
      )}
      {record?.frames && aligned && <Review key={`review-${record.case_id}`} record={record} />}
    </section>
  );
}
