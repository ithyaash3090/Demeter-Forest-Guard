import { MousePointerClick, Satellite } from "lucide-react";
import type { ReactNode } from "react";
import { queues, samples } from "./cases";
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

  const { title, queue_state, prompt } = samples[selected];
  const site = sites[selected];
  return (
    <section className="detail" aria-label="Case details" aria-live="polite">
      <div className="detail-heading">
        <h2>{title}</h2>
        <span className={`status ${queue_state}`}>{queues[queue_state]}</span>
      </div>
      <p>{prompt}</p>
      <ol className="frames">
        {site.frames.map(({ role, acquired }) => (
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
        <p>Case {site.case_id} · Evidence v{site.version}</p>
        {site.frames.map(({ role, stac_id }) => (
          <p key={role}>{role} · <code>{stac_id}</code></p>
        ))}
      </details>
      {children}
    </section>
  );
}
