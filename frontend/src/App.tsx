import { FollowUpCenter } from "./followup/FollowUpCenter";
import { ChartColumn, FlaskConical, Trees } from "lucide-react";
import { Analytics } from "./Analytics";
import { useLayoutEffect, useRef, useState } from "react";
import { Deployment } from "./Deployment";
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
  if (id === "all") return null;
  return siteIds.find(site => site === id);
}

export function App() {
  const [initial] = useState(initialCase);
  const [selected, setSelected] = useState<SiteId | null>(initial === undefined ? "BR051" : initial);
  const [overview, setOverview] = useState(initial == null);
  const [queueAttempt, setQueueAttempt] = useState(0);
  const [caseAttempt, setCaseAttempt] = useState(0);
  const caseResult = useCase(selected, caseAttempt);
  const [analytics, setAnalytics] = useState(false);
  const { groups, offline, data } = useQueues(queueAttempt);
  const placement = selected && groups && queueNames.find(state => groups[state].includes(selected));
  const record = caseResult?.status === "ready" ? caseResult.record : undefined;

  const fromQueue = useRef(false);
  useLayoutEffect(() => {
    if (selected && fromQueue.current) {
      document.getElementById("case-evidence")?.focus();
      fromQueue.current = false;
    }
  }, [selected]);

  function openFromQueue(id: SiteId) {
    // On narrow screens the list comes after the case. Move to the updated
    // evidence even when the selected row is activated a second time.
    if (id === selected) document.getElementById("case-evidence")?.focus();
    else fromQueue.current = true;
    select(id);
  }

  function select(id: SiteId | null) {
    setAnalytics(false);
    const url = new URL(window.location.href);
    url.searchParams.set("case", id ?? "all");
    window.history.replaceState(window.history.state, "", url);
    setSelected(id);
    setOverview(id === null);
  }
  return (
    <>
      <header className="masthead">
        <span className="brand"><Trees aria-hidden="true" />Demeter</span>
        <span className="product">Forest Guard</span>
        <span className="sample"><FlaskConical size={15} aria-hidden="true" />Sample data</span>
        <Deployment />
      </header>
      <main>
        <div className="toolbar">
          <div>
            <h1>Forest alert review</h1>
            <p>Brazil · {siteIds.length} sites · {groups ? "API queues for indexed sites" : "Site index"}</p>
          </div>
          <label>Site
            <select value={selected ?? ""} onChange={event => {
              select(siteIds.find(id => id === event.target.value) ?? null);
            }}>
              <option value="">All sites</option>
              {siteIds.map(id => <option key={id} value={id}>{siteLabel(id)}</option>)}
            </select>
          </label>
          {selected && <a className="skip-to-case" href="#case-evidence">Skip to case evidence</a>}
          <a className="visit-link" href="?visits" target="_blank" rel="noopener">Plan field visits ↗</a>
          <button type="button" className="analytics-toggle" aria-expanded={analytics} onClick={() => {
            if (!analytics) setQueueAttempt(n => n + 1);
            setAnalytics(!analytics);
          }}>
            <ChartColumn size={18} aria-hidden="true" /> {analytics ? "Close analytics" : "Monitoring analytics"}
          </button>
        </div>
        {!groups && (
          <div className="service-note">
            <span role="status">{offline
              ? "Queues unavailable. Select a site on the map or from the site menu."
              : "Loading live queues…"}</span>
            {offline && <button type="button" onClick={() => setQueueAttempt(n => n + 1)}>Retry queues</button>}
          </div>
        )}
        {analytics && <Analytics data={data} offline={offline} onSelect={openFromQueue}
          refresh={() => setQueueAttempt(n => n + 1)} />}
        <div className="workspace">
          {groups ? <CaseList selected={selected} onSelect={openFromQueue} groups={groups} />
            : <aside className="case-list">Rankings appear when the queue service responds.</aside>}
          <SiteMap selected={selected} overview={overview} onSelect={select}
            selectedReportCount={caseResult?.status === "ready" ? caseResult.record.alerts.length : undefined} />
          <CaseDetail selected={selected} placement={record?.queue_state ?? placement ?? null} record={record}>
            {caseResult && <SourceReports result={caseResult} onRetry={() => setCaseAttempt(n => n + 1)} />}
            {caseResult?.status === "ready" && <EvidenceMetrics record={caseResult.record} />}
          </CaseDetail>
        </div>
        <FollowUpCenter onSelect={openFromQueue} />
      </main>
    </>
  );
}
