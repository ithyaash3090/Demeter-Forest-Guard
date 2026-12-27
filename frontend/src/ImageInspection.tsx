import { useCallback, useEffect, useState } from "react";
import { ChangeResult, ModelOverlay } from "./ChangeResult";
import type { Run } from "./predictions";
import { readSignal } from "./caseApi";
import { dateLabel, roles, type Observation, type Role, type SiteId, sites } from "./sites";

const labels = { A: "Baseline", B: "Comparison", C: "Follow-up" };
const baseLayers = {
  image: "Original imagery", cloud: "Cloud mask", outline: "Change outline",
  heatmap: "Heatmap", fire: "Fire detections",
};
const outcomes = {
  persistent: "Still above threshold",
  below: "Now below threshold",
  obscured: "Unusable at C",
};
const layers = { ...baseLayers, ...outcomes };
type Followup = {
  total: number;
  usable_ab: number;
  flagged: number;
  visible: number;
  persistent: number;
  state: "eligible" | "open_review" | "needs_clearer_imagery";
};
type Layer = keyof typeof layers;
type Preview = Observation & {
  layers: Partial<Record<Layer, string>>;
  usable_fraction?: number;
  usable_hectares?: number | null;
  cloud_fraction?: number;
  threshold?: number;
  fire_count?: number;
  followup?: Followup;
};

function layerPath(path: unknown) {
  return typeof path === "string" && /^[a-z0-9_-]+\.png$/i.test(path) ? path : null;
}

function ImageryReport({ caseId, series }: { caseId: SiteId; series: Preview[] }) {
  const site = sites[caseId];
  if (series.length !== 3 || !site.frames.every((f, i) => f.role === series[i]?.role &&
    f.acquired === series[i].acquired && f.stac_id === series[i].stac_id &&
    layerPath(series[i].layers?.image))) return null;
  const frames = site.frames.map((frame, i) => {
    const { cloud_fraction, usable_fraction, usable_hectares } = series[i];
    return { ...frame, cloud_fraction: fraction(cloud_fraction) === "Unavailable" ? null : cloud_fraction,
      usable_fraction: fraction(usable_fraction) === "Unavailable" ? null : usable_fraction,
      usable_hectares: typeof usable_hectares === "number" && Number.isFinite(usable_hectares) &&
        usable_hectares >= 0 ? usable_hectares : null };
  });
  const scope = "Satellite imagery only. Siamese U-Net predictions unavailable. Forest change remains unassessed.";
  const report = { ...site, frames, prediction: null, confidence_available: false, scope };
  const html = `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Demeter · ${caseId}</title><style>body{font:16px/1.6 system-ui;color:#113f32;max-width:44rem;margin:auto;padding:5%;overflow-wrap:anywhere}
    section{border-top:1px solid #dbe3dd}h2{font-size:18px;margin-bottom:4px}</style>
    <h1>Demeter · ${caseId}</h1><p>Sentinel-2 L2A · Evidence v${site.version} · ${site.latitude}, ${site.longitude}</p>
    <p>${scope}</p>${frames.map(f => `<section><h2>${f.role} · ${labels[f.role]} · ${f.acquired}</h2>
    <code>${f.stac_id.replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</code>
    <p>Cloud cover ${fraction(f.cloud_fraction)} · Usable tile ${fraction(f.usable_fraction)} · Usable area ${f.usable_hectares == null ? "unavailable" : `${f.usable_hectares.toFixed(2)} ha`}</p></section>`).join("")}
    <small>Contains modified Copernicus Sentinel data</small></html>`;
  return <nav className="model-files" aria-label="Imagery report">
    <span>Imagery report</span>
    <a download={`Demeter-${caseId}-imagery.html`} href={`data:text/html;charset=utf-8,${encodeURIComponent(html)}`}>HTML</a>
    <a download={`Demeter-${caseId}-imagery.json`} href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(report, null, 2))}`}>JSON</a>
  </nav>;
}

function fraction(value: unknown) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1) return "Unavailable";
  if (value > 0 && value < 0.001) return "<0.1%";
  if (value > 0.999 && value < 1) return ">99.9%";
  return new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 }).format(value);
}

// A C-only scene match is insufficient for a measurement spanning all three dates.
function checkedFollowup(series: Preview[], frames: readonly Observation[], pixels: number) {
  if (series.length !== 3 || frames.length !== 3 || !roles.every((role, i) =>
    series[i]?.role === role && frames[i].role === role &&
    series[i].acquired === frames[i].acquired && series[i].stac_id === frames[i].stac_id &&
    layerPath(series[i].layers?.image) && (!i || frames[i - 1].acquired < frames[i].acquired))) return null;
  const [, b, c] = series;
  if (!c.followup) return null;
  const { total, usable_ab, flagged, visible, persistent, state } = c.followup;
  const counts = [total, usable_ab, flagged, visible, persistent];
  if (total !== pixels || total <= 0 || counts.some((n, i) =>
    !Number.isSafeInteger(n) || n < 0 || (i > 0 && n > counts[i - 1]))) return null;
  if (usable_ab && (typeof b.threshold !== "number" || !(b.threshold >= 0 && b.threshold <= 1))) return null;
  if (visible && c.threshold !== b.threshold) return null;
  const held = usable_ab / total < 0.7 || (flagged > 0 && visible / flagged < 0.7);
  if (state !== (held ? "needs_clearer_imagery" : flagged ? "eligible" : "open_review")) return null;
  return { ...c.followup, threshold: b.threshold };
}

export function ImageInspection({ caseId, frames, run, practice = true }: { practice?: boolean; caseId: SiteId; frames: readonly Observation[]; run?: Run | null }) {
  const [role, setRole] = useState<Role>("A");
  const [showPrediction, setShowPrediction] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [manifest, setManifest] = useState<{ frames: Preview[]; sha256?: Record<string, string> } | null>(null);
  const previews = manifest?.frames ?? null;
  const folder = `${import.meta.env.BASE_URL}evidence/${encodeURIComponent(caseId)}`;

  useEffect(() => {
    setManifest(null);
    const controller = new AbortController();
    void (async () => {
      try {
        const response = await fetch(`${folder}/previews.json`, {
          signal: readSignal(controller.signal, attempt),
          cache: "no-store",
        });
        if (!response.ok) throw new Error("Preview index unavailable");
        const data = await response.json();
        if (!controller.signal.aborted) {
          setManifest(data?.case_id === caseId && Array.isArray(data.frames) ? data : { frames: [] });
        }
      } catch {
        if (!controller.signal.aborted) setManifest({ frames: [] });
      }
    })();
    return () => controller.abort();
  }, [caseId, folder, attempt]);

  const entry = run?.sites[caseId];
  const matchesInputs = entry && previews?.length === 3 && previews.every((item, i) =>
    item?.role === entry.frames[i].role && item.acquired === entry.frames[i].acquired &&
    item.stac_id === entry.frames[i].stac_id && manifest?.sha256?.[item.layers?.image ?? ""] === entry.images[i]);
  const frame = frames.find(entry => entry.role === role);
  const matches = previews?.filter(entry => entry?.role === role && frame &&
    entry.acquired === frame.acquired && entry.stac_id === frame.stac_id);
  const preview = matches?.length === 1 && layerPath(matches[0].layers?.image) ? matches[0] : null;

  return (
    <section className="image-inspection" aria-label="Image inspection">
      <fieldset className="dates">
        <legend>Acquisition date</legend>
        {frames.map((entry, i) => {
          const item = previews?.[i];
          const thumb = item && entry.role === item.role && entry.acquired === item.acquired &&
            entry.stac_id === item.stac_id && layerPath(item.layers?.image);
          return (
            <label key={entry.role}>
              {thumb &&
                <img alt="" className="date-preview" src={`${folder}/${thumb}`}
                  onError={event => { event.currentTarget.hidden = true; }} />}
              <input type="radio" name={`acquisition-${caseId}`} value={entry.role}
                checked={role === entry.role} onChange={() => { setShowPrediction(false); setRole(entry.role); }} />
              <span>{entry.role} · {labels[entry.role]}
                <time dateTime={entry.acquired}>{dateLabel(entry.acquired)}</time>
                {thumb && <small>Cloud {fraction(item.cloud_fraction)}</small>}
              </span>
            </label>
          );
        })}
      </fieldset>
      {previews === null && <p role="status">Loading imagery…</p>}
      {previews !== null && !preview && (
        <div className="service-note">
          <span role="status">No matching preview is available for this acquisition.</span>
          <button type="button" onClick={() => setAttempt(n => n + 1)}>Retry imagery</button>
        </div>
      )}
      {preview && previews && <PreviewLayers key={`${folder}/${role}/${attempt}`} caseId={caseId} folder={folder} preview={preview}
        practice={practice} series={previews} frames={frames} run={matchesInputs ? run : null}
        startWithMask={showPrediction || Boolean(matchesInputs && entry.screening &&
          (role === "B" ? entry.counts.usable_ab : role === "C" && entry.counts.usable_ac))}
        compare={() => { setShowPrediction(true); setRole("B"); }}
        onRetry={() => setAttempt(n => n + 1)} />}
    </section>
  );
}

function PreviewLayers({ practice, caseId, folder, preview, series, frames, onRetry, run, compare, startWithMask }: {
  practice: boolean; startWithMask: boolean; run?: Run | null; compare: () => void; caseId: SiteId; folder: string; preview: Preview; series: Preview[]; frames: readonly Observation[]; onRetry: () => void;
}) {
  const [enabled, setEnabled] = useState<Layer[]>(["image"]);
  const [failed, setFailed] = useState<Layer[]>([]);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  const [show, setShow] = useState(startWithMask);
  const [maskError, setMaskError] = useState(false);
  const failedMask = useCallback(() => { setShow(false); setMaskError(true); }, []);
  const entry = run?.sites[caseId];
  const matched = size && size.width === entry?.width && size.height === entry.height;
  const available = Object.keys(layers) as Layer[];
  const noImage = failed.includes("image");
  const outline = enabled.includes("outline") && !failed.includes("outline");
  const heat = enabled.includes("heatmap") && !failed.includes("heatmap");
  const inspect = preview.role === "C" && preview.followup && size && !noImage;
  const result = inspect ? checkedFollowup(series, frames, size.width * size.height) : null;

  function control(layer: Layer, count?: number) {
    const disabled = noImage || !layerPath(preview.layers[layer]) || count === 0 ||
      (layer !== "image" && !size) || failed.includes(layer);
    return <label key={layer}>
      <input type="checkbox" disabled={disabled} checked={!disabled && enabled.includes(layer)}
        onChange={event => {
          setShow(false);
          setEnabled(event.target.checked ? [...enabled, layer] : enabled.filter(item => item !== layer));
        }} />
      {count !== undefined && <span className={`pixel-key ${layer}`} aria-hidden="true" />}
      {layers[layer]}{" "}
      {count !== undefined && <strong>{count.toLocaleString("en")}</strong>}
      {disabled && count !== 0 && <small>Unavailable</small>}
    </label>;
  }

  return (
    <div className="inspection-body">
      <figure>
        {noImage ? (
          <div className="service-note">
            <span role="status">Image unavailable. Switch dates to continue reviewing.</span>
            <button type="button" onClick={onRetry}>Retry imagery</button>
          </div>
        ) : (
          <div className="preview-stack">
            <img src={`${folder}/${preview.layers.image}`} alt={`${labels[preview.role]} satellite RGB preview`}
              style={{ visibility: enabled.includes("image") ? "visible" : "hidden" }}
              onLoad={event => setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })}
              onError={() => setFailed(items => [...items, "image"])} />
            {matched && entry && show && preview.role !== "A" && <ModelOverlay
              url={`${folder}/model-${preview.role}.png`} checksum={entry.masks[preview.role === "B" ? 0 : 1]}
              entry={entry} failed={failedMask} />}
            {size && available.filter(layer => layer !== "image" && enabled.includes(layer) && !failed.includes(layer)).map(layer => (
              <img className="preview-overlay" key={layer} src={`${folder}/${preview.layers[layer]}`} alt={layers[layer]}
                onLoad={event => {
                  const img = event.currentTarget;
                  if (img.naturalWidth === size.width && img.naturalHeight === size.height) {
                    img.style.visibility = "visible";
                  } else {
                    setFailed(items => [...items, layer]);
                  }
                }}
                onError={() => setFailed(items => [...items, layer])} />
            ))}
          </div>
        )}
        <figcaption>Contains modified Copernicus Sentinel data · {preview.acquired.slice(0, 4)}</figcaption>
      </figure>
      <div className="analysis-panel">
        {!noImage && size && (matched && entry && run
          ? <ChangeResult caseId={caseId} entry={entry} run={run} series={series} role={preview.role} show={show} compare={compare}
              toggle={value => { setEnabled(["image"]); setMaskError(false); setShow(value); }} />
          : practice ? <p role="status">No verified model result. RGB comparison only.</p>
            : <div className="finding open_review">
              <div><strong>{labels[preview.role]} · {dateLabel(preview.acquired)}</strong></div>
              <p role="status">No Siamese U-Net prediction for this site.</p>
              <p>{preview.role === "A" ? "Select B or C to compare colours against this baseline." : "Use the RGB layers to inspect colour differences from A."}</p>
            </div>)}
        {maskError && <p role="alert">Could not verify this model mask.</p>}
        {preview.usable_fraction === 0 && <p role="status">No usable pixels on this date.</p>}
        <dl className="scene-quality">
          <div><dt>Usable tile</dt><dd>{fraction(preview.usable_fraction)}</dd></div>
          <div><dt>Cloud cover</dt><dd>{fraction(preview.cloud_fraction)}</dd></div>
          <div><dt>Usable area</dt><dd>{typeof preview.usable_hectares === "number" &&
            Number.isFinite(preview.usable_hectares) && preview.usable_hectares >= 0
            ? `${preview.usable_hectares.toFixed(2)} ha` : "Unavailable"}</dd></div>
        </dl>
        {!practice && !noImage && size && !matched && <ImageryReport caseId={caseId} series={series} />}
        <details className="image-tools">
        <summary>Image quality and RGB layers</summary>
        <p>Cloud masks use Sentinel-2 scene classes. RGB differences show colour changes only.</p>
        <fieldset className="layer-controls">
          <legend>Satellite imagery and RGB differences</legend>
          {(Object.keys(baseLayers) as Layer[])
            .filter(layer => layer !== "fire" || preview.layers.fire)
            .filter(layer => preview.role !== "A" || (layer !== "outline" && layer !== "heatmap"))
            .map(layer => control(layer))}
        </fieldset>
        {enabled.includes("cloud") && <p>White marks cloud and cirrus.</p>}
        {heat && <p>Yellow to red shows increasing raw RGB difference from A on usable pixels.</p>}
        {outline && typeof preview.threshold === "number" &&
          <p>Cyan outlines mark RGB differences from A of {preview.threshold} or higher.</p>}
        {enabled.includes("fire") && typeof preview.fire_count === "number" &&
          <p>{preview.fire_count} VIIRS detections in the Pará sample from B through C.</p>}
        {enabled.length === 0 && <p role="status">Select a layer to display.</p>}
        {!noImage && failed.length > 0 && (
          <div className="service-note">
            <span role="status">A layer could not load or did not match the image dimensions.</span>
            <button type="button" onClick={onRetry}>Reload imagery</button>
          </div>
        )}
        </details>
      </div>
      {inspect && !result && <p role="status">Three-date counts could not be verified. Restage the previews.</p>}
      {result && <details className="rgb-tools"><summary>RGB baseline comparison</summary>
      <section className="rgb-followup" aria-label="Three-date RGB comparison">
        <h3>Three-date RGB comparison</h3>
        <p>Raw RGB preview{result.usable_ab > 0 && ` · threshold ${result.threshold}`}. These are colour differences, separate from the trained model.</p>
        <dl>
          <div><dt>Usable on A and B</dt><dd>{fraction(result.usable_ab / result.total)}</dd></div>
          <div><dt>Visible at C</dt><dd>{result.flagged
            ? `${result.visible.toLocaleString("en")} of ${result.flagged.toLocaleString("en")} · ${fraction(result.visible / result.flagged)}`
            : "Unavailable"}</dd></div>
          <div><dt>Persistent among visible</dt><dd>{result.visible
            ? fraction(result.persistent / result.visible) : "Unavailable"}</dd></div>
        </dl>
        {result.state === "needs_clearer_imagery" &&
          <p className="coverage-warning">Wait for clearer imagery. {result.usable_ab / result.total < 0.7
            ? "A and B share less than 70% usable coverage."
            : "Fewer than 70% of the original flags are visible at C."}</p>}
        {result.state === "open_review" && <p>No initial pixels crossed the threshold. Keep the alert open for review.</p>}
        {result.flagged > 0 && <fieldset className="layer-controls">
          <legend>Show original flags on C · pixels</legend>
          {result.visible > 0 && control("persistent", result.persistent)}
          {result.visible > 0 && control("below", result.visible - result.persistent)}
          {control("obscured", result.flagged - result.visible)}
        </fieldset>}
      </section></details>}
    </div>
  );
}
