import { MousePointerClick, Satellite } from "lucide-react";
import type { ReactNode } from "react";
import { queues, samples } from "./cases";
import { reportFields } from "./report";
import { dateLabel, type SiteId, sites } from "./sites";

const roleNames = { A: "Baseline", B: "Comparison", C: "Follow-up" };

export function CaseDetail({ selected, children }: { selected: SiteId | null; children?: ReactNode }) {
  if (!selected) {
    return (
      <div className="empty-detail">
        <MousePointerClick aria-hidden="true" />
        Select a site to inspect its acquisition dates and review status.
      </div>
    );
  }

  const { title, queue_state, prompt, alert } = samples[selected];
  const site = sites[selected];
  const report = reportFields(site, queue_state, alert);
  return (
    <section className="detail" aria-label="Case details" aria-live="polite">
      <div className="detail-heading">
        <h2>{title}</h2>
        <span className={`status ${report.queue_state}`}>{queues[report.queue_state]}</span>
      </div>
      <p>{prompt}</p>
      <ol className="frames">
        {report.frames.map(({ role, acquired }) => (
          <li key={role}>
            <b>{role}</b>
            <div>
              {roleNames[role]}
              <time dateTime={acquired}>{dateLabel(acquired)}</time>
            </div>
          </li>
        ))}
      </ol>
      <details key={selected}>
        <summary><Satellite aria-hidden="true" size={16} />{site.source} · Source details</summary>
        <p>Case {report.case_id} · Evidence v{report.version}</p>
        {report.source_id && <p>Alert {report.source_id} · {report.source}</p>}
        <p>Alert date · {report.alert_date
          ? <time dateTime={report.alert_date}>{dateLabel(report.alert_date)}</time>
          : "Unavailable"}</p>
        {report.frames.map(({ role, stac_id }) => (
          <p key={role}>{role} · <code>{stac_id}</code></p>
        ))}
      </details>
      {children}
    </section>
  );
}
