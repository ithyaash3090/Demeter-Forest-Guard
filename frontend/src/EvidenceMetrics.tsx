import type { CaseRecord } from "./caseApi";
import { Priority } from "./Priority";

const DEFAULT_COVERAGE_GATE = 0.7;
type Metric = number | null | undefined;

function percentage(value: Metric, threshold?: number) {
  if (value == null || !Number.isFinite(value) || value < 0 || value > 1) return "Unavailable";
  if (threshold != null && value < threshold && Number((value * 100).toFixed(1)) >= threshold * 100) {
    return `<${threshold * 100}%`;
  }
  return new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 }).format(value);
}

function count(value: Metric) {
  return value == null || !Number.isSafeInteger(value) || value < 0 ? "—" : value.toLocaleString("en");
}

export function EvidenceMetrics({ record }: { record: CaseRecord }) {
  const metrics = record.metrics;
  const breakdown = record.coverage_breakdown;
  const threshold = breakdown?.threshold_pct;
  const gate = typeof threshold === "number" && threshold > 0 && threshold <= 100
    ? threshold / 100 : DEFAULT_COVERAGE_GATE;
  const reasons = Array.isArray(breakdown?.hold_reasons)
    ? breakdown.hold_reasons.filter(reason => typeof reason === "string") : [];
  return (
    <section className="evidence-metrics" aria-label="Evidence quality">
      <h3>Evidence quality</h3>
      <p>{record.source} · Evidence v{record.version}</p>
      {record.source.startsWith("simulated") && <p>Practice alert. The review metrics and priority below
        belong to the simulated record. Use the satellite comparison above for measured areas.</p>}
      <dl>
        <div>
          <dt>Baseline and comparison coverage</dt>
          <dd>{percentage(metrics?.coverage_ab, gate)}</dd>
          <dd className="metric-description">Share of the tile usable in both A and B.</dd>
        </div>
        <div>
          <dt>Follow-up coverage</dt>
          <dd>{percentage(metrics?.coverage_followup, gate)}</dd>
          <dd className="metric-description">{count(metrics?.visible)} / {count(metrics?.flagged)} initially flagged pixels visible in C.</dd>
        </div>
        <div>
          <dt>Persistence</dt>
          <dd>{percentage(metrics?.persistence)}</dd>
          <dd className="metric-description">{count(metrics?.persistent)} / {count(metrics?.visible)} visible flagged pixels still changed in C.</dd>
        </div>
        <div>
          <dt>Calibrated confidence</dt>
          <dd>{percentage(record.confidence_available === false ? null : record.calibrated_confidence)}</dd>
          {(record.confidence_available === false || record.calibrated_confidence == null) && (
            <dd className="metric-description">Uncalibrated — no field-verified loss labels exist for these scenes.</dd>
          )}
        </div>
        {record.model_score != null && Number.isFinite(record.model_score) && (
          <div>
            <dt>{record.source.startsWith("simulated") ? "Practice score" : "Raw change score"}</dt>
            <dd>{record.model_score.toLocaleString("en", { maximumFractionDigits: 4 })}</dd>
            <dd className="metric-description">Uncalibrated review input.</dd>
          </div>
        )}
      </dl>
      {reasons.length > 0 ? (
        <div>
          <p>Held for clearer imagery</p>
          <ul>{reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>
        </div>
      ) : metrics?.state === "needs_clearer_imagery" && (
        <p>Held for clearer imagery. Both coverage values must reach {percentage(gate)}.</p>
      )}
      {metrics?.state === "open_review" && metrics.flagged === 0 && (
        <p>The initial change mask is empty. Keep the alert open for review.</p>
      )}
      <Priority record={record} />
    </section>
  );
}
