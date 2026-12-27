import { ArrowLeft, Trees } from "lucide-react";
import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { CaseDetail } from "./CaseDetail";
import { CaseList } from "./CaseList";
import { siteLabel } from "./cases";
import { EvidenceMetrics } from "./EvidenceMetrics";
import { SiteMap } from "./SiteMap";
import { SourceReports } from "./SourceReports";
import { useCase } from "./useCase";
import { queueNames, useQueues } from "./useQueues";
import { type SiteId, siteIds } from "./sites";

function initialCase() {
  const id = new URLSearchParams(window.location.search).get("case");
  return siteIds.find(site => site === id) ?? null;
}

export function App() {
  const [selected, setSelected] = useState(initialCase);
  const [queueAttempt, setQueueAttempt] = useState(0);
  const [caseAttempt, setCaseAttempt] = useState(0);
  const result = useCase(selected, caseAttempt);
  const { groups, offline } = useQueues(queueAttempt);
  const placement = selected && groups && queueNames.find(state => groups[state].includes(selected));
  const record = result?.status === "ready" ? result.record : undefined;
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

  return (
    <>
      <header className="masthead">
        <span className="brand"><Trees aria-hidden="true" />Demeter</span>
        <h1 className="product">Forest alert review</h1>
        <span className="sample">Sample data</span>
        {selected && <button className="back" type="button" onClick={() => select(null)}>
          <ArrowLeft size={16} aria-hidden="true" /> All sites
        </button>}
      </header>
      <main ref={workspace} className={selected ? "workspace reviewing" : "workspace"}>
        {groups ? <CaseList selected={selected} onSelect={select} groups={groups} /> : (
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
        <div className="canvas" ref={canvas}>
          <SiteMap selected={selected} onSelect={select} selectedReportCount={record?.alerts.length} />
          {selected && <CaseDetail selected={selected} placement={record?.queue_state ?? placement ?? null} record={record}>
            {result && <SourceReports result={result} onRetry={() => setCaseAttempt(n => n + 1)} />}
            {record && <EvidenceMetrics record={record} />}
          </CaseDetail>}
        </div>
      </main>
    </>
  );
}
