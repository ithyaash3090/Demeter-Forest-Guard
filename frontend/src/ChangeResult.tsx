import { useEffect, useState } from "react";
import { pairPriority, type Prediction, type Run } from "./predictions";
import type { Role } from "./sites";

const count = (n: number) => n.toLocaleString("en");

export function ModelOverlay({ url, checksum, entry, failed, alt = "Predicted change mask" }: {
  url: string; checksum: string; entry: Prediction; failed: () => void; alt?: string;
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

  return src ? <img className="preview-overlay" style={{ imageRendering: "pixelated" }} alt={alt} src={src} onError={failed}
    onLoad={({ currentTarget: img }) => {
      if (img.naturalWidth !== entry.width || img.naturalHeight !== entry.height) failed();
      else img.style.visibility = "visible";
    }} /> : null;
}

export function ChangeResult({ caseId, run, entry, role, show, toggle, compare, pixelArea }: {
  caseId: string; run: Run; entry: Prediction; role: Role; show: boolean;
  pixelArea?: number; toggle: (checked: boolean) => void; compare: () => void;
}) {
  const { total, flagged, visible, persistent, usable_ab, usable_ac, changed_ac } = entry.counts;
  const latest = role === "C";
  const changed = latest ? changed_ac : flagged;
  const compared = latest ? usable_ac : usable_ab;
  const hectares = (n: number, support: number) => pixelArea === 100 && support > 0 ? n / 100 : null;
  const affected = hectares(changed, compared);
  const snapshot = {
    priority_flagged_share: { ab: pairPriority(entry, "B"), ac: pairPriority(entry, "C") },
    heatmap_sha256: entry.heatmaps,
    predicted_hectares: { ab: hectares(flagged, usable_ab), ac: hectares(changed_ac, usable_ac),
      persistent: hectares(persistent, visible) },
    case_id: caseId, evidence_version: entry.version, frames: entry.frames,
    model: run.model, model_sha256: run.model_sha256, dataset_revision: run.dataset_revision,
    calibration: run.calibration, threshold_on_calibrated: run.threshold_on_calibrated,
    threshold: run.threshold, threshold_source: run.threshold_source, confidence_available: false,
    rgb_sha256: entry.images, mask_sha256: entry.masks, width: entry.width, height: entry.height,
    counts: { ...entry.counts, flagged: usable_ab ? flagged : null,
      changed_ac: usable_ac ? changed_ac : null, persistent: visible ? persistent : null },
    scope: "Predicted image change only. No field-verified loss labels for these sites.",
  };
  return (
    <section className="change-result" aria-label="Model prediction">
      <h3>Predicted change · A to {latest ? "C" : "B"}</h3>
      {compared ? <>
        <p><strong>{count(changed)}</strong> of {count(compared)} pixels flagged</p>
        {affected !== null && <p>{affected.toFixed(2)} ha of predicted image change</p>}
        {changed === 0 && <p>An empty mask cannot rule out change.</p>}
        {compared < total && <p>{count(total - compared)} pixels excluded for image quality.</p>}
      </> : <p>No usable comparison for this date.</p>}
      {flagged > 0 && <p>{visible
        ? `${count(persistent)} of ${count(visible)} visible pixels flagged at B were flagged again at C.`
        : "Follow-up unavailable for the flagged pixels."}</p>}
      {visible > persistent && <p>{count(visible - persistent)} visible B flags fell below the threshold at C.
        Check seasonal crops, image alignment and recovery before interpreting loss.</p>}
      {role === "A" && !compared ? null : role === "A" ? <button type="button" onClick={compare}>View predicted change</button>
        : compared > 0 && <label className="mask-control">
          <input type="checkbox" checked={show} onChange={e => toggle(e.target.checked)} />
          Show predicted change
        </label>}
      {show && <p>Orange marks model flags. Shaded pixels were excluded.</p>}
      <small>Siamese U-Net · Image change alone cannot confirm forest loss.</small>
      <details>
        <summary>Model details</summary>
        <p>Forest-Change · Siamese U-Net · ResNet-34 · Platt-calibrated threshold {run.threshold}</p>
        <p>Each comparison uses baseline A. Only pixels usable on both dates count. Accuracy at these sites is unknown.</p>
        <a download={`Demeter-${caseId}-prediction.json`}
          href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(snapshot, null, 2))}`}>
          Download model result
        </a>
        <p>Model SHA-256 · <code>{run.model_sha256}</code></p>
      </details>
    </section>
  );
}
