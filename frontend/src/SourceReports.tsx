import type { CaseResult } from "./caseApi";
import { dateLabel } from "./sites";

export function SourceReports({ result }: { result: CaseResult }) {
  return (
    <section className="source-reports" aria-label="Source reports">
      <h3>Source reports</h3>
      {result.status === "loading" && <p role="status">Loading source reports…</p>}
      {result.status === "unavailable" && <p>Source reports are unavailable. Sample acquisition dates remain visible.</p>}
      {result.status === "ready" && (
        <>
          <p>Case source <code>{result.record.source_id}</code> · {result.record.source}</p>
          {result.record.alerts.length === 0 ? <p>No reports linked to this case.</p> : (
            <ul>{result.record.alerts.map(report => (
              <li key={report.source_alert_id}>
                <strong>{report.source_alert_id}</strong>
                <span>{report.source}</span>
                <time dateTime={report.alert_date}>{dateLabel(report.alert_date)}</time>
              </li>
            ))}</ul>
          )}
        </>
      )}
    </section>
  );
}
