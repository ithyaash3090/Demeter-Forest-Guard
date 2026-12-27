import { ArrowLeft, Satellite, Layers, MapPin } from "lucide-react";
import { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Benchmark } from "./Benchmark";
import { ImageInspection } from "./ImageInspection";
import { CaseDetail } from "./CaseDetail";
import { CaseList, useCaseFilters } from "./CaseList";
import { siteLabel, queues } from "./cases";
import { SiteMap } from "./SiteMap";
import { useCase } from "./useCase";
import { disposition, reviewGroups, reviewLabels, usePredictions } from "./predictions";
import { queueNames, useQueues } from "./useQueues";
import { type SiteId, siteIds, sites } from "./sites";

function initialCase() {
  const id = new URLSearchParams(window.location.search).get("case");
  return siteIds.find(site => site === id) ?? null;
}

export function App({ practice = true, predictions = true }: { practice?: boolean; predictions?: boolean }) {
  const [selected, setSelected] = useState(initialCase);
  const [gallery, setGallery] = useState(false);
  const [queueAttempt, setQueueAttempt] = useState(0);
  const [caseAttempt, setCaseAttempt] = useState(0);
  const result = useCase(practice ? selected : null, caseAttempt);
  const { groups: indexed, offline } = useQueues(queueAttempt);
  const run = usePredictions(queueAttempt, predictions);
  const groups = useMemo(() => {
    if (!indexed) return undefined;
    return run ? reviewGroups(indexed, run) : indexed;
  }, [indexed, run]);
  const filters = useCaseFilters(groups);
  const record = result?.status === "ready" ? result.record : undefined;
  const placement = selected && (run ? disposition(run.sites[selected]) :
    record?.queue_state ?? (indexed && queueNames.find(state => indexed[state].includes(selected))) ?? null);
  const workspace = useRef<HTMLElement>(null);
  const canvas = useRef<HTMLDivElement>(null);
  const previous = useRef<HTMLElement | null>(null);

  const focusCase = useCallback(() => {
    document.getElementById("case-evidence")?.focus({ preventScroll: true });
    if (workspace.current) workspace.current.scrollTop = 0;
    if (canvas.current) canvas.current.scrollTop = 0;
  }, []);

  useLayoutEffect(() => {
    if (selected) focusCase();
    else if (previous.current) {
      const origin = previous.current;
      previous.current = null;
      // A pin may have been replaced by a cluster while zooming out.
      const target = origin.isConnected && origin.closest(".case-list")
        ? origin : document.querySelector<HTMLElement>(".case-list input, .case-list select, .fit");
      target?.focus();
    }
  }, [selected, focusCase]);

  function select(id: SiteId | null) {
    if (id === selected) {
      if (id) focusCase();
      return;
    }
    if (id && document.activeElement instanceof HTMLElement) previous.current = document.activeElement;
    const url = new URL(window.location.href);
    if (id) url.searchParams.set("case", id);
    else url.searchParams.delete("case");
    window.history.replaceState(window.history.state, "", url);
    setSelected(id);
  }

  const map = (
    <SiteMap selected={selected} onSelect={select} selectedReportCount={record?.alerts.length}
      groups={selected ? groups : filters.matches} filtered={!selected && filters.filtered} labels={run ? reviewLabels : queues} />
  );

  return (
    <>
      <header className="masthead">
        <span className="brand">
          <svg aria-hidden="true" viewBox="0 0 40 40" fill="currentColor">
            <path d="M20 2 5 20l15-7 15 7z"/>
            <path d="m20 16-17 8v6l17-8 17 8v-6z" opacity=".85"/>
            <path d="m20 25-15 7 15 6 15-6z" opacity=".6"/>
          </svg>
          Demeter
        </span>
        <h1 className="product">Forest alert review</h1>
        <span className="sensor"><Satellite size={17} aria-hidden="true" />Sentinel-2 L2A</span>
        {practice && <span className="sample"><Layers size={15} aria-hidden="true" />{run ? "Model queue" : "Demo queue"}</span>}
        {selected && <button className="back" type="button" onClick={() => select(null)}>
          <ArrowLeft size={16} aria-hidden="true" /> All sites
        </button>}
      </header>
      <main ref={workspace} className={selected ? "workspace reviewing" : gallery ? "workspace gallery" : "workspace"}>
        {groups ? <CaseList filters={filters} selected={selected} onSelect={select} groups={groups}
          gallery={gallery && !selected} onGalleryChange={setGallery}
          labels={run ? reviewLabels : queues} imageryOnly={!practice && !run} /> : (
          <aside className="case-list">
            <h2>Review queue</h2>
            {offline ? <>
              <div className="service-note">
                <span role="status">Queues unavailable</span>
                <button type="button" onClick={() => setQueueAttempt(n => n + 1)}>Retry queues</button>
              </div>
              <label className="offline-site">Site
                <select value={selected ?? ""} onChange={event => {
                  select(siteIds.find(id => id === event.target.value) ?? null);
                }}>
                  <option value="">All sites</option>
                  {siteIds.map(id => <option key={id} value={id}>{siteLabel(id)}</option>)}
                </select>
              </label>
            </> : <p role="status">Loading cases…</p>}
          </aside>
        )}
        {(!gallery || selected) && <div className="canvas" ref={canvas}>
          {selected ? (
            <details className="location">
              <summary>
                <MapPin size={16} aria-hidden="true" /> Site map
                <span>{sites[selected].latitude.toFixed(4)}°, {sites[selected].longitude.toFixed(4)}°</span>
              </summary>
              {map}
            </details>
          ) : map}
          {!selected && <Benchmark />}
          {selected && !practice && (
            <section id="case-evidence" className="detail" tabIndex={-1} aria-label="Case details">
              <div className="detail-heading">
                <h2>{siteLabel(selected)}</h2>
                <span className="case-id">{sites[selected].source}</span>
              </div>
              <ImageInspection key={selected} caseId={selected} frames={sites[selected].frames} run={run} practice={false} />
            </section>
          )}
          {selected && result && <CaseDetail selected={selected} run={run}
            placement={placement}
            labels={run ? reviewLabels : queues}
            result={result} onRetry={() => setCaseAttempt(n => n + 1)} />}
        </div>}
      </main>
    </>
  );
}
