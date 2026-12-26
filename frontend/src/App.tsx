import { FlaskConical, Trees } from "lucide-react";
import { useState } from "react";
import { CaseList, titles } from "./CaseList";
import { SiteMap } from "./SiteMap";
import { type SiteId, siteIds } from "./sites";

export function App() {
  const [selected, select] = useState<SiteId | null>(null);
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
            <p>Brazil · Sentinel-2 imagery</p>
          </div>
          <label>Site
            <select value={selected ?? ""} onChange={event => {
              select(siteIds.find(id => id === event.target.value) ?? null);
            }}>
              <option value="">All sites</option>
              {siteIds.map(id => <option key={id} value={id}>{id} · {titles[id]}</option>)}
            </select>
          </label>
        </div>
        <div className="workspace">
          <CaseList selected={selected} onSelect={select} />
          <SiteMap selected={selected} onSelect={select} />
        </div>
      </main>
    </>
  );
}
