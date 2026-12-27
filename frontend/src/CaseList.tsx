import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, Cloud, ImageOff, LayoutGrid, Map as MapIcon, ScanEye, Search, SlidersHorizontal } from "lucide-react";
import { type QueueState, samples } from "./cases";
import { reviewLabels } from "./predictions";
import { dateLabel, type SiteId, sites } from "./sites";

interface Props {
  filters?: ReturnType<typeof useCaseFilters>;
  gallery?: boolean;
  onGalleryChange?: (gallery: boolean) => void;
  imageryOnly?: boolean;
  groups: Record<QueueState, SiteId[]>;
  labels?: Record<QueueState, string>;
  selected: SiteId | null;
  onSelect: (id: SiteId) => void;
}

function FollowUp({ id }: { id: SiteId }) {
  const [src, setSrc] = useState<string | null>();
  const tile = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    const folder = `${import.meta.env.BASE_URL}evidence/${id}`;
    async function load() {
      try {
        const response = await fetch(`${folder}/previews.json`, { signal: controller.signal });
        const data = response.ok && await response.json();
        const expected = sites[id].frames[2];
        const frame = data?.frames?.[2];
        const image = frame?.layers?.image;
        const valid = data?.case_id === id && frame?.role === "C" &&
          frame.acquired === expected.acquired && frame.stac_id === expected.stac_id &&
          typeof image === "string" && /^[a-z0-9_-]+\.png$/i.test(image);
        if (!controller.signal.aborted) setSrc(valid ? `${folder}/${image}` : null);
      } catch {
        if (!controller.signal.aborted) setSrc(null);
      }
    }
    if (typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        observer.disconnect();
        void load();
      }
    }, { rootMargin: "250px" });
    if (tile.current) observer.observe(tile.current);
    return () => { observer.disconnect(); controller.abort(); };
  }, [id]);
  return <span className="thumbnail" ref={tile}>
    {src ? <img src={src} alt="" onError={() => setSrc(null)} /> :
      src === null ? <ImageOff size={18} aria-label="Preview unavailable" /> : null}
  </span>;
}

export function useCaseFilters(groups?: Props["groups"]) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<QueueState | "all">("all");
  const term = query.trim().toLowerCase();
  const filtered = Boolean(term) || filter !== "all";
  const matches = useMemo(() => {
    if (!filtered || !groups) return groups;
    const visible: Props["groups"] = { ranked: [], needs_clearer_imagery: [], open_review: [] };
    for (const state of Object.keys(groups) as QueueState[]) {
      if (filter !== "all" && filter !== state) continue;
      visible[state] = groups[state].filter(id => {
        const { title, label } = samples[id];
        return [id, title, label].some(value => value.toLowerCase().includes(term));
      });
    }
    return visible;
  }, [groups, term, filter, filtered]);
  return { query, setQuery, filter, setFilter, filtered, matches };
}

export function CaseList({ filters, imageryOnly = false, selected, onSelect, groups, labels = reviewLabels, gallery, onGalleryChange }: Props) {
  const local = useCaseFilters(filters ? undefined : groups);
  const { query, setQuery, filter, setFilter, filtered, matches } = filters ?? local;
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
    if (top < 44 || top + active.offsetHeight > pane.clientHeight) {
      pane.scrollTop += top - (pane.clientHeight - active.offsetHeight) / 2;
    }
  }, [selected, groups]);
  const queues = labels;
  const states = Object.keys(queues) as QueueState[];
  const total = states.reduce((sum, state) => sum + groups[state].length, 0);
  const results = states.map(state => ({
    state, rows: (matches ?? groups)[state].map(id => ({ id, ...samples[id] })),
  }));
  const count = results.reduce((sum, group) => sum + group.rows.length, 0);
  const hidden = selected && !results.some(group => group.rows.some(row => row.id === selected));

  return (
    <section className="case-list" aria-label="Indexed cases">
      <div className="queue-summary">
        <h2>{gallery ? "Follow-up imagery" : "Review queue"}</h2>
        <span className="queue-total" role="status" aria-atomic="true">
          {filtered ? `${count} of ${total}` : total} cases{hidden && filtered ? " · Selection outside results" : ""}
        </span>
      </div>
      <div className="queue-controls" style={imageryOnly ? { gridTemplateColumns: "1fr" } : undefined}>
        <label className="search">
          <Search size={17} aria-hidden="true" />
          <input ref={search} type="search" aria-label="Find a case" placeholder="Search by site name or ID" value={query}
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
            <option value="all">All queues ({total})</option>
            {states.map(state => <option key={state} value={state}>{queues[state]} ({groups[state].length})</option>)}
          </select>
        </label>}
        {!selected && onGalleryChange && <div className="view-switch">
          <button type="button" aria-pressed={!gallery} onClick={() => onGalleryChange(false)}>
            <MapIcon size={16} aria-hidden="true" />Map
          </button>
          <button type="button" aria-pressed={gallery} onClick={() => onGalleryChange(true)}>
            <LayoutGrid size={16} aria-hidden="true" />Gallery
          </button>
        </div>}
        {filtered && <div className="applied">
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
            <section key={state} aria-label={queues[state]} data-state={state}>
              {!imageryOnly && <h3>{queues[state]} <span className="count">{rows.length}</span></h3>}
              {rows.map(({ id, title, label }) => {
                const last = dateLabel(sites[id].frames[2].acquired);
                return (
                  <button className="case-row" type="button" key={id}
                    aria-label={`${id} ${title}, last image ${last}, ${queues[state]}`}
                    aria-pressed={selected === id} onClick={() => onSelect(id)}>
                    <FollowUp id={id} />
                    <span className={`symbol ${state}`} aria-hidden="true">
                      {state === "ranked" ? groups[state].indexOf(id) + 1 :
                        state === "open_review" ? <ScanEye size={18} /> : <Cloud size={18} />}
                    </span>
                    <span>
                      <strong>{title.startsWith("Sentinel-2 · ") ? id : title}</strong>
                      {selected === id && <span className="current-site">Selected</span>}
                      <span className="last-image">{label !== title && !title.endsWith(id) && `${label} · `}<time dateTime={sites[id].frames[2].acquired}>{last}</time></span>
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
