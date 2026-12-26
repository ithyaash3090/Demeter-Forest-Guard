import { FlaskConical, Trees } from "lucide-react";
import { useState } from "react";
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
  const caseResult = useCase(selected);
  const { groups, sample, offline } = useQueues();
  const placement = selected && queueNames.find(state => groups[state].includes(selected));
  const record = caseResult?.status === "ready" ? caseResult.record : undefined;

  function select(id: SiteId | null) {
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
      </header>
      <main>
        <div className="toolbar">
          <div>
            <h1>Forest alert review</h1>
            <p>Brazil · {siteIds.length} sites · {sample ? "Simulated review queues" : "API queues for indexed sites"}</p>
          </div>
          <label>Site
            <select value={selected ?? ""} onChange={event => {
              select(siteIds.find(id => id === event.target.value) ?? null);
            }}>
              <option value="">All sites</option>
              {siteIds.map(id => <option key={id} value={id}>{siteLabel(id)}</option>)}
            </select>
          </label>
        </div>
        <div className="workspace">
          <CaseList selected={selected} onSelect={select} groups={groups} offline={offline} />
          <SiteMap selected={selected} overview={overview} onSelect={select}
            selectedReportCount={caseResult?.status === "ready" ? caseResult.record.alerts.length : undefined} />
          <CaseDetail selected={selected} placement={placement ?? null} record={record}>
            {caseResult && <SourceReports result={caseResult} />}
            {caseResult?.status === "ready" && <EvidenceMetrics record={caseResult.record} />}
          </CaseDetail>
        </div>
      </main>
    </>
  );
}
