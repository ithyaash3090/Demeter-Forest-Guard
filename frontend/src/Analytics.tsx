import { Download, RefreshCw } from "lucide-react";
import { useState } from "react";
import { queues, samples } from "./cases";
import { actions } from "./decisions";
import { type MonitoringRow, monitoringCsv, rankings } from "./monitoring";
import { type SiteId, siteIds } from "./sites";
import "./analytics.css";

function download(rows: MonitoringRow[]) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([monitoringCsv(rows)], { type: "text/csv;charset=utf-8" }));
  link.download = "forest-monitoring.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function percent(rate: number | null) {
  return rate === null ? "—" : `${(rate * 100).toFixed(1)}%`;
}

export function Analytics({ data, offline, onSelect, refresh }: {
  data?: MonitoringRow[];
  offline: boolean;
  onSelect: (id: SiteId) => void;
  refresh: () => void;
}) {
  const [filter, setFilter] = useState("");
  if (!data) return <p className="analytics">{offline
    ? "Monitoring statistics require the case service. Retry queues above."
    : "Loading monitoring statistics…"}</p>;

  const pending = data.filter(row => row.decision === "Pending").length;
  const unknown = data.filter(row => row.decision === "Unknown").length;
  const reviewed = data.length - pending - unknown;
  const ranked = rankings(data);
  const positions = new Map(ranked.map((row, i) => [row.id, i + 1]));
  const ordered = [...ranked, ...data.filter(row => !positions.has(row.id))];
  const matches = (row: MonitoringRow, label: string) =>
    queues[row.queue] === label || row.decision === label;
  const visible = filter ? ordered.filter(row => matches(row, filter)) : ordered;

  function bar(label: string) {
    const count = ordered.filter(row => matches(row, label)).length;
    return <button type="button" key={label} aria-label={`${label} ${count}`} aria-pressed={filter === label}
      onClick={() => setFilter(filter === label ? "" : label)}>
      {label}<span className="track"><span style={{ width: `${100 * count / (ordered.length || 1)}%` }} /></span>
      <strong>{count}</strong>
    </button>;
  }

  return (
    <section className="analytics" aria-label="Forest monitoring analytics">
      <div className="analytics-head">
        <h2>Forest monitoring</h2>
        <button type="button" onClick={refresh}><RefreshCw size={15} />Refresh</button>
        <button type="button" className="download" disabled={!data.length} onClick={() => download(ordered)}>
          <Download size={16} />Export CSV ({data.length})
        </button>
      </div>
      {offline && <p role="alert">Refresh failed. Showing the last successful snapshot.</p>}
      <div className="analytics-grid">
        <div>
          <h3>Investigation progress</h3>
          <strong className="progress-total">{reviewed} / {data.length}</strong>
          <p>Sites with a saved decision · {pending} pending{unknown > 0 && ` · ${unknown} unknown`}</p>
          <progress aria-label="Sites reviewed" value={reviewed} max={data.length || 1} />
          <p>{data.length} of {siteIds.length} indexed sites reporting</p>
        </div>
        <div><h3>Review queues</h3>{Object.values(queues).map(bar)}</div>
        <div><h3>Latest simulated decisions</h3>{[...Object.values(actions), "Pending"].map(bar)}
          {unknown > 0 && bar("Unknown")}
        </div>
      </div>
      <div className="analytics-head">
        <h3>Persistent change rankings</h3>
        {filter && <button type="button" onClick={() => setFilter("")}>Clear filter · {filter} ×</button>}
      </div>
      <p>Select a bar to filter sites. Ranked sites are ordered by the share of visible flagged pixels still changed at follow-up. This does not establish forest loss.</p>
      <div className="analytics-scroll">
        <table>
          <thead><tr><th>Rank</th><th>Site</th><th>Persistence</th><th>Persistent / visible</th><th>Queue</th><th>Decision</th></tr></thead>
          <tbody>
            {visible.map(row => <tr key={row.id}>
              <td>{positions.get(row.id) ?? "—"}</td>
              <td><button type="button" onClick={() => onSelect(row.id)}>{samples[row.id].label}</button></td>
              <td>{percent(row.rate)}</td>
              <td>{row.persistent ?? "—"} / {row.visible ?? "—"}</td>
              <td>{queues[row.queue]}</td><td>{row.decision}</td>
            </tr>)}
          </tbody>
        </table>
        {!visible.length && <p>No matching sites.</p>}
      </div>
    </section>
  );
}
