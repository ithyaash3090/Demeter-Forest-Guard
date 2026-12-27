import { useEffect, useState } from "react";
import type { Prediction, Run } from "./predictions";
import { hectares, modelHtml, modelReport, percent, priorityNote } from "./modelReport";
import type { Role, SiteId } from "./sites";

const count = (n: number) => n.toLocaleString("en");

export function ModelOverlay({ url, checksum, entry, failed }: {
  url: string; checksum: string; entry: Prediction; failed: () => void;
}) {
  const [src, setSrc] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    let objectUrl = "";
    void (async () => {
      try {
        const response = await fetch(url, { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(12000)]) });
        if (!response.ok) throw new Error("Cannot retrieve mask");
        const bytes = await response.arrayBuffer();
        const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
        if (Array.from(hash, b => b.toString(16).padStart(2, "0")).join("") !== checksum) {
          throw new Error("Stale mask");
        }
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
        setSrc(objectUrl);
      } catch {
        if (!controller.signal.aborted) failed();
      }
    })();
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [url, checksum, failed]);

  return src ? <img className="preview-overlay" alt="Predicted change mask" src={src} onError={failed}
    onLoad={({ currentTarget: img }) => {
      if (img.naturalWidth !== entry.width || img.naturalHeight !== entry.height) failed();
      else img.style.visibility = "visible";
    }} /> : null;
}

export function ChangeResult({ caseId, run, entry, role, show, toggle, compare, series }: {
  series: readonly { usable_fraction?: number; cloud_fraction?: number }[];
  caseId: SiteId; run: Run; entry: Prediction; role: Role; show: boolean;
  toggle: (checked: boolean) => void; compare: () => void;
}) {
  const { total, flagged, visible, persistent, usable_ab, usable_ac, changed_ac } = entry.counts;
  const latest = role === "C";
  const changed = latest ? changed_ac : flagged;
  const compared = latest ? usable_ac : usable_ab;
  const snapshot = modelReport(caseId, run, series);
  const score = entry.screening?.priority;
  return (
    <section className="change-result" aria-label="Model prediction">
      <div className={`finding ${snapshot.state}`}>
        <div>Investigation priority <strong>{score == null ? "Unranked" : `${score.toFixed(1)} / 100`}</strong></div>
        <p>{snapshot.interpretation}</p>
      </div>
      <h3>Predicted change · A to {latest ? "C" : "B"}</h3>
      {compared ? <>
        <p><strong>{count(changed)}</strong> of {count(compared)} pixels flagged</p>
        {changed === 0 && <p>An empty mask cannot rule out change.</p>}
        {compared < total && <p>{count(total - compared)} pixels excluded for image quality.</p>}
      </> : <p>No usable comparison for this date.</p>}
      <dl className="model-metrics">
        <div><dt>Flagged area · {latest ? "C" : "B"}</dt><dd>{hectares(latest ? snapshot.changed_ac_ha : snapshot.flagged_ha)}</dd></div>
        <div><dt>Usable comparison</dt><dd>{percent(compared / total)}</dd></div>
        <div><dt>Flags visible at C</dt><dd>{percent(snapshot.visibility)}</dd></div>
        <div><dt>Persistence</dt><dd>{percent(snapshot.persistence)}</dd></div>
      </dl>
      {flagged > 0 && <p>{visible
        ? `${count(persistent)} of ${count(visible)} visible pixels flagged at B were flagged again at C.`
        : "Follow-up unavailable for the flagged pixels."}</p>}
      {role === "A" && !compared ? null : role === "A" ? <button type="button" onClick={compare}>View predicted change</button>
        : compared > 0 && <label className="mask-control">
          <input type="checkbox" checked={show} onChange={e => toggle(e.target.checked)} />
          Show predicted change
        </label>}
      {show && <p>{entry.screening
        ? <><span className="heat-key" /> Orange to red shows increasing change scores above the threshold. </>
        : "Orange marks model flags. "}Shaded pixels were excluded.</p>}
      <small>Siamese U-Net · Image change alone cannot confirm forest loss.</small>
      <nav aria-label="Model report" className="model-files">
        <span>Model report</span>
        <a download={`Demeter-${caseId}-prediction.html`} aria-label="Download model HTML"
          href={`data:text/html;charset=utf-8,${encodeURIComponent(modelHtml(snapshot))}`}>HTML</a>
        <a download={`Demeter-${caseId}-prediction.json`} aria-label="Download model result"
          href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(snapshot, null, 2))}`}>JSON</a>
      </nav>
      <details>
        <summary>Model details</summary>
        <p>Demeter aligns three Sentinel-2 images and excludes unusable areas. The model compares B and C separately with A. Persistence counts only the original flags still visible and flagged at C.</p>
        <p>At least 70% of A and B must be usable and 70% of the original flags visible at C for ranking.</p>
        {score != null && <p>{priorityNote} Priority does not measure confidence.</p>}
        {entry.pixel_area_m2 === 100 && <p>Each pixel covers 10 × 10 m. Persistent flagged area · {hectares(snapshot.persistent_ha)}</p>}
        <p>Forest-Change · Siamese U-Net · ResNet-34 · Platt-calibrated threshold {run.threshold}</p>
        <p>Each comparison uses baseline A. Only pixels usable on both dates count. Accuracy at these sites is unknown.</p>
        <p>Model SHA-256 · <code>{run.model_sha256}</code></p>
      </details>
    </section>
  );
}
