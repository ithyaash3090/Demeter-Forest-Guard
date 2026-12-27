import { useLayoutEffect, useRef, useState } from "react";
import { ChevronRight, Cloud, ScanEye, ScanLine, Search, SlidersHorizontal } from "lucide-react";
import { type QueueState, samples } from "./cases";
import { reviewLabels as queues, type Run } from "./predictions";
import { dateLabel, type SiteId, sites } from "./sites";

interface Props {
  imageryOnly?: boolean;
  run?: Run | null;
  groups: Record<QueueState, SiteId[]>;
  selected: SiteId | null;
  onSelect: (id: SiteId) => void;
}

export function CaseList({ imageryOnly = false, selected, onSelect, groups, run }: Props) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<QueueState | "all">("all");
  const search = useRef<HTMLInputElement>(null);
  const resultsPane = useRef<HTMLDivElement>(null);
  function resetScroll() {
    if (resultsPane.current) resultsPane.current.scrollTop = 0;
  }

  useLayoutEffect(() => {
    const pane = resultsPane.current;
    if (!pane) return;
    if (!selected || !Object.values(groups).some(rows => rows.includes(selected))) return;
    const active = pane.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!active) return;
    const top = active.getBoundingClientRect().top - pane.getBoundingClientRect().top;
    if (top < 0 || top + active.offsetHeight > pane.clientHeight) {
      pane.scrollTop += top - (pane.clientHeight - active.offsetHeight) / 2;
    }
  }, [selected, groups]);
  const term = query.trim().toLowerCase();
  const states = Object.keys(queues) as QueueState[];
  const total = states.reduce((sum, state) => sum + groups[state].length, 0);
  const results = states.map(state => {
    const rows = groups[state].map(id => ({
      id, ...samples[id],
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
      <div className="queue-summary">
        <h2>Review queue</h2>
        <span className="queue-total" role="status" aria-atomic="true">
          {filtered ? `${count} of ${total}` : total} cases{hidden && filtered ? " · Selection outside results" : ""}
        </span>
      </div>
      <div className="queue-controls" style={imageryOnly ? { gridTemplateColumns: "1fr" } : undefined}>
        <label className="search">
          <Search size={17} aria-hidden="true" />
          <input ref={search} type="search" aria-label="Find a case" placeholder="Site ID or name" value={query}
            onChange={event => { resetScroll(); setQuery(event.target.value); }}
            onKeyDown={event => {
              if (event.key === "Enter" && !event.nativeEvent.isComposing && count === 1) {
                const only = results.find(group => group.rows.length)?.rows[0];
                if (only) onSelect(only.id);
              }
            }} />
        </label>
        {!imageryOnly && <label className={filter === "all" ? "filter" : "filter active"}>
          <SlidersHorizontal size={17} aria-hidden="true" />
          <select value={filter} aria-label="Queue" title={filter === "all" ? "All queues" : queues[filter]}
            onChange={event => {
              resetScroll();
              const value = event.target.value;
              setFilter(states.find(state => state === value) ?? "all");
            }}>
            <option value="all">All queues</option>
            {states.map(state => <option key={state} value={state}>{queues[state]}</option>)}
          </select>
        </label>}
        {filtered && <div className="applied">
          {!imageryOnly && <span>{filter === "all" ? "All queues" : queues[filter]}</span>}
          <button className="queue-clear" type="button" onClick={() => {
            resetScroll();
            setQuery("");
            setFilter("all");
            search.current?.focus();
          }}>Clear filters</button>
        </div>}
      </div>
      <div className="queue-results" ref={resultsPane}>
        {count === 0 && <p>{filtered ? "No matching cases. Try another name or queue." : "No indexed cases."}</p>}
        {results.map(({ state, rows }) => {
          if (!rows.length) return null;
          return (
            <section key={state} aria-label={queues[state]}>
              {!imageryOnly && <h3>{queues[state]} <span className="count">{rows.length}</span></h3>}
              {state === "ranked" && run?.sites[rows[0].id].screening &&
                <p className="order-note">Highest investigation priority first</p>}
              {rows.map(({ id, title, label }) => {
                const last = dateLabel(sites[id].frames[2].acquired);
                const score = run?.sites[id].screening?.priority;
                return (
                  <button className="case-row" type="button" key={id}
                    aria-label={`${id} ${title}, last image ${last}, ${queues[state]}${score == null ? "" : `, priority ${score} out of 100`}`}
                    aria-pressed={selected === id} onClick={() => onSelect(id)}>
                    <span className={`symbol ${state}`} aria-hidden="true">
                      {state === "ranked" ? <ScanLine size={18} /> :
                        state === "open_review" ? <ScanEye size={18} /> : <Cloud size={18} />}
                    </span>
                    <span>
                      <strong>{title}</strong>
                      {selected === id && <span className="current-site">Selected</span>}
                      <span className="last-image">{label !== title && !title.endsWith(id) && `${label} · `}{last}</span>
                    </span>
                    {score == null ? <ChevronRight size={18} aria-hidden="true" /> :
                      <span className="queue-score">{score.toFixed(1)}<small>/100</small></span>}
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
