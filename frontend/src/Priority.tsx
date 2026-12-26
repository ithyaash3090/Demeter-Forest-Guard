import type { CaseRecord, PriorityFactor } from "./caseApi";
import "./priority.css";

const names: Record<string, string> = {
  change_strength: "Change strength",
  persistence: "Persistence",
  visible_area: "Visible area",
  repeat_alert_dates: "Distinct report dates",
  protected_area: "Protected area overlap",
};

function label(key: string) {
  return Object.hasOwn(names, key) ? names[key] : key.replaceAll("_", " ");
}

function validPoints(points: unknown, max: unknown): points is number {
  return typeof points === "number" && Number.isFinite(points) && points >= 0 &&
    typeof max === "number" && Number.isFinite(max) && max > 0 && points <= max;
}

function isFactor(item: PriorityFactor) {
  return typeof item?.factor === "string" && typeof item.detail === "string" &&
    typeof item.available === "boolean" && validPoints(0, item.max_points);
}

export function Priority({ record }: { record: CaseRecord }) {
  const {
    queue_state, priority_score, priority_max, raw_priority_points: raw,
    available_priority_max: available, priority_breakdown, missing_inputs,
  } = record;
  if (!queue_state) return null;
  const ranked = queue_state === "ranked" && record.metrics?.state === "eligible";
  const scored = ranked && validPoints(priority_score, priority_max);
  const factors = Array.isArray(priority_breakdown) ? priority_breakdown.filter(isFactor) : [];
  const missing = new Set(Array.isArray(missing_inputs)
    ? missing_inputs.filter(item => typeof item === "string") : []);
  for (const item of factors) {
    if (!item.available || !validPoints(item.awarded, item.max_points)) missing.add(item.factor);
  }
  // Some demo seeds supply a priority override. Keep the original API score visible.
  const showRaw = scored && available != null && validPoints(raw, available);
  const override = showRaw && priority_max != null &&
    Math.abs(priority_score - raw / available * priority_max) > 0.05 + 0.05 * priority_max / available;

  return (
    <section className="priority" aria-label="Investigation priority">
      <h3>Investigation priority</h3>
      {!ranked ? <p>Unranked · {queue_state === "open_review" ? "Open review" : "Needs clearer imagery"}</p>
        : !scored ? <p>Priority unavailable</p> : (
          <>
            <p><strong>{priority_score}/{priority_max}</strong> on the priority scale</p>
            {showRaw && <p>{raw}/{available} points from available inputs.</p>}
            {override && <p>The API priority differs from the normalized factor total.</p>}
            {factors.length > 0 && (
              <dl>
                {factors.map(item => (
                  <div key={item.factor}>
                    <dt>{label(item.factor)}</dt>
                    <dd>{missing.has(item.factor) ? "Excluded" : `${item.awarded}/${item.max_points}`}</dd>
                    {item.detail && <dd className="factor-detail">{item.detail}</dd>}
                  </div>
                ))}
              </dl>
            )}
          </>
        )}
      {missing.size > 0 && <p>Missing inputs · {Array.from(missing, label).join(", ")}</p>}
    </section>
  );
}
