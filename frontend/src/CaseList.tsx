import { ChevronRight, Cloud, ScanEye } from "lucide-react";
import { type QueueState, queues, samples } from "./cases";
import { dateLabel, type SiteId, sites } from "./sites";

interface Props {
  groups: Record<QueueState, SiteId[]>;
  offline: boolean;
  selected: SiteId | null;
  onSelect: (id: SiteId) => void;
}

export function CaseList({ selected, onSelect, groups, offline }: Props) {
  return (
    <section className="case-list" aria-label="Indexed cases">
      <h2>Review queue</h2>
      {offline && <p role="status">Queue service unavailable. Showing sample placements.</p>}
      {(Object.keys(queues) as QueueState[]).map(state => {
        const entries = groups[state];
        return (
          <section key={state} aria-label={queues[state]}>
            <h3>{queues[state]} <span className="count">{entries.length}</span></h3>
            {entries.map((id, i) => {
              const { title, label } = samples[id];
              const last = dateLabel(sites[id].frames[2].acquired);
              return (
                <button className="case-row" type="button" key={id}
                  aria-label={`${id} ${title}, last image ${last}, ${queues[state]}${state === "ranked" ? ` position ${i + 1}` : ""}`}
                  aria-pressed={selected === id} onClick={() => onSelect(id)}>
                  <span className={`symbol ${state}`} aria-hidden="true">
                    {state === "ranked" ? i + 1 :
                      state === "open_review" ? <ScanEye size={18} /> : <Cloud size={18} />}
                  </span>
                  <span>
                    <strong>{title}</strong>
                    <span className="last-image">{label === title ? "Last image" : label} · {last}</span>
                  </span>
                  <ChevronRight size={18} aria-hidden="true" />
                </button>
              );
            })}
          </section>
        );
      })}
    </section>
  );
}
