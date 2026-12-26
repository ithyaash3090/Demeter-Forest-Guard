import type { CaseRecord } from "./caseApi";

export const COVERAGE_GATE = 0.7;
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
  return (
    <section className="evidence-metrics" aria-label="Evidence quality">
      <h3>Evidence quality</h3>
      <dl>
        <div>
          <dt>Baseline and comparison coverage</dt>
          <dd>{percentage(metrics?.coverage_ab, COVERAGE_GATE)}</dd>
          <dd className="metric-description">Share of the tile usable in both A and B.</dd>
        </div>
        <div>
          <dt>Follow-up coverage</dt>
          <dd>{percentage(metrics?.coverage_followup, COVERAGE_GATE)}</dd>
          <dd className="metric-description">{count(metrics?.visible)} / {count(metrics?.flagged)} initially flagged pixels visible in C.</dd>
        </div>
        <div>
          <dt>Persistence</dt>
          <dd>{percentage(metrics?.persistence)}</dd>
          <dd className="metric-description">{count(metrics?.persistent)} / {count(metrics?.visible)} visible flagged pixels still changed in C.</dd>
        </div>
        <div>
          <dt>Calibrated confidence</dt>
          <dd>{percentage(record.calibrated_confidence)}</dd>
        </div>
        {record.model_score != null && Number.isFinite(record.model_score) && (
          <div>
            <dt>Raw change score</dt>
            <dd>{record.model_score.toLocaleString("en", { maximumFractionDigits: 4 })}</dd>
            <dd className="metric-description">Uncalibrated model output.</dd>
          </div>
        )}
      </dl>
      {metrics?.state === "needs_clearer_imagery" && (
        <p>Held for clearer imagery. Coverage needs to be known and at least 70% for both comparisons.</p>
      )}
      {metrics?.state === "open_review" && metrics.flagged === 0 && (
        <p>The initial change mask is empty. Keep the alert open for review.</p>
      )}
    </section>
  );
}
