import { useLayoutEffect, useRef, useState } from "react";
import { ChevronRight, Cloud, ScanEye } from "lucide-react";
import { type QueueState, queues, samples } from "./cases";
import { dateLabel, type SiteId, sites } from "./sites";

interface Props {
  groups: Record<QueueState, SiteId[]>;
  selected: SiteId | null;
  onSelect: (id: SiteId) => void;
}

export function CaseList({ selected, onSelect, groups }: Props) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<QueueState | "all">("all");
  const search = useRef<HTMLInputElement>(null);
  const resultsPane = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const pane = resultsPane.current;
    if (!pane) return;
    const listed = selected && Object.values(groups).some(rows => rows.includes(selected));
    const active = listed && pane.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!active || filter !== "all" || query.trim()) {
      pane.scrollTop = 0;
      return;
    }
    const top = active.getBoundingClientRect().top - pane.getBoundingClientRect().top;
    if (top < 0 || top + active.offsetHeight > pane.clientHeight) {
      pane.scrollTop += top - (pane.clientHeight - active.offsetHeight) / 2;
    }
  }, [selected, groups, filter, query]);
  const term = query.trim().toLowerCase();
  const states = Object.keys(queues) as QueueState[];
  const total = states.reduce((sum, state) => sum + groups[state].length, 0);
  const results = states.map(state => {
    const rows = groups[state].map((id, index) => ({
      id, rank: index + 1, ...samples[id],
    })).filter(({ id, title, label }) =>
      (filter === "all" || filter === state) &&
      [id, title, label].some(value => value.toLowerCase().includes(term))
    );
    return { state, rows };
  });
  const count = results.reduce((sum, group) => sum + group.rows.length, 0);
  const filtered = Boolean(term) || filter !== "all";
  const hidden = selected && !results.some(group => group.rows.some(row => row.id === selected));

  return (
    <section className="case-list" aria-label="Indexed cases">
      <h2>Review queue</h2>
      <div className="queue-controls">
        <label>Find a case
          <input ref={search} type="search" placeholder="Site ID or name" value={query}
            onChange={event => setQuery(event.target.value)} />
        </label>
        <label>Queue
          <select value={filter} onChange={event => {
            const value = event.target.value;
            setFilter(states.find(state => state === value) ?? "all");
          }}>
            <option value="all">All queues</option>
            {states.map(state => <option key={state} value={state}>{queues[state]}</option>)}
          </select>
        </label>
        <div className="queue-summary">
          <span className="queue-total" role="status" aria-atomic="true">
            {count} of {total} cases{hidden && filtered ? " · Selection outside results" : ""}
          </span>
          <button className="queue-clear" type="button" disabled={!query && filter === "all"} onClick={() => {
            setQuery("");
            setFilter("all");
            search.current?.focus();
          }}>Clear filters</button>
        </div>
      </div>
      <div className="queue-results" ref={resultsPane}>
        {count === 0 && <p>{filtered ? "No matching cases. Try another name or queue." : "No indexed cases."}</p>}
        {results.map(({ state, rows }) => {
          if (filtered && !rows.length) return null;
          return (
            <section key={state} aria-label={queues[state]}>
              <h3>{queues[state]} <span className="count">{rows.length}</span></h3>
              {rows.map(({ id, rank, title, label }) => {
                const last = dateLabel(sites[id].frames[2].acquired);
                return (
                  <button className="case-row" type="button" key={id}
                    aria-label={`${id} ${title}, last image ${last}, ${queues[state]}${state === "ranked" ? ` position ${rank}` : ""}`}
                    aria-pressed={selected === id} onClick={() => onSelect(id)}>
                    <span className={`symbol ${state}`} aria-hidden="true">
                      {state === "ranked" ? rank :
                        state === "open_review" ? <ScanEye size={18} /> : <Cloud size={18} />}
                    </span>
                    <span>
                      <strong>{title}</strong>
                      {selected === id && <span className="current-site">Selected</span>}
                      <span className="last-image">{label === title ? "Last image" : label} · {last}</span>
                    </span>
                    <ChevronRight size={18} aria-hidden="true" />
                  </button>
                );
              })}
            </section>
          );
        })}
      </div>
    </section>
  );
}
