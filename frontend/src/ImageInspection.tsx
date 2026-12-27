import { useCallback, useEffect, useRef, useState } from "react";
import { ChangeResult, ModelOverlay } from "./ChangeResult";
import { pairPriority, type Prediction, type Run } from "./predictions";
import { readSignal } from "./caseApi";
import { dateLabel, roles, type Observation, type Role, type SiteId } from "./sites";

const labels = { A: "Baseline", B: "Comparison", C: "Follow-up" };
const phaseTags = { A: "Before", B: "After", C: "Follow-up" };
const baseLayers = {
  image: "Original imagery", cloud: "Cloud mask", outline: "Change outline",
  heatmap: "Heatmap",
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
  pixel_area_m2?: number;
  comparison?: { total: number; usable: number; flagged: number | null };
  cloud_fraction?: number;
  threshold?: number;
  followup?: Followup;
};

function layerPath(path: unknown) {
  return typeof path === "string" && /^[a-z0-9_-]+\.png$/i.test(path) ? path : null;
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
  const [heatTarget, setHeatTarget] = useState<Role | null>(null);
  const inspection = useRef<HTMLElement>(null);
  useEffect(() => {
    if (heatTarget) inspection.current?.querySelector(".preview-stack")?.scrollIntoView?.({ block: "center" });
  }, [heatTarget]);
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
  const matchesInputs = entry && frames.length === 3 && frames.every((frame, i) =>
    frame.stac_id === entry.frames[i]?.stac_id && frame.acquired === entry.frames[i]?.acquired) && previews?.length === 3 && previews.every((item, i) =>
    item?.role === entry.frames[i].role && item.acquired === entry.frames[i].acquired &&
    item.stac_id === entry.frames[i].stac_id && manifest?.sha256?.[item.layers?.image ?? ""] === entry.images[i]);
  const frame = frames.find(entry => entry.role === role);
  const matches = previews?.filter(entry => entry?.role === role && frame &&
    entry.acquired === frame.acquired && entry.stac_id === frame.stac_id);
  const preview = matches?.length === 1 && layerPath(matches[0].layers?.image) ? matches[0] : null;
  const matchedFrames = frames.map(entry => {
    const items = previews?.filter(candidate => candidate?.role === entry.role &&
      candidate.acquired === entry.acquired && candidate.stac_id === entry.stac_id);
    const item = items?.length === 1 ? items[0] : null;
    const img = layerPath(item?.layers?.image);
    return img && item ? { entry, item, img } : null;
  });
  const hasGallery = matchedFrames.filter(Boolean).length > 1;
  const verified = matchesInputs ? entry : undefined;
  const baseline = matchedFrames[0]?.item;

  function selectDate(next: Role) {
    setShowPrediction(false);
    setHeatTarget(null);
    setRole(next);
  }

  return (
    <section ref={inspection} className="image-inspection" aria-label="Image inspection">
      <section className="date-gallery" aria-label="Before, after and follow-up satellite images">
        {frames.map((date, i) => {
          const card = matchedFrames[i];
          return (
            <label key={date.role} className={role === date.role ? "gallery-card active" : "gallery-card"}>
              <input type="radio" name={`acquisition-${caseId}`} value={date.role}
                aria-label={`${date.role} · ${labels[date.role]} · ${dateLabel(date.acquired)}`}
                checked={role === date.role} onChange={() => selectDate(date.role)}
                onClick={() => { if (date.role === role) selectDate(date.role); }} />
              {card && <img src={`${folder}/${card.img}`} alt={`${phaseTags[date.role]} preview (${dateLabel(date.acquired)})`} />}
              <span>
                <strong>{phaseTags[date.role]} ({date.role})</strong>
                <time dateTime={date.acquired}>{dateLabel(date.acquired)}</time>
                {card && <small>Cloud {fraction(card.item.cloud_fraction)}</small>}
              </span>
            </label>
          );
        })}
      </section>
      {hasGallery && <div className="heatmap-actions">
        <strong>{verified ? "Siamese U-Net" : "RGB difference"}</strong>
        {(["B", "C"] as const).map((target, i) => {
          const item = matchedFrames[i + 1]?.item;
          const available = verified ? pairPriority(verified, target) !== null :
            baseline && item && item.usable_fraction !== 0 && item.comparison?.usable !== 0 && layerPath(item.layers.heatmap);
          const active = heatTarget === target;
          return (
            <button type="button" key={target} className="heatmap-jump" disabled={!available}
              aria-pressed={active} aria-label={`${active ? "Hide" : "View"} change heatmap (${target})`}
              onClick={() => {
                setShowPrediction(false);
                setRole(target);
                setHeatTarget(active ? null : target);
              }}>
              A → {target} · {available ? active ? "Hide heatmap" : "Show heatmap" : "Unavailable"}
            </button>
          );
        })}
      </div>}
      {previews === null && <p role="status">Loading imagery…</p>}
      {previews !== null && !preview && (
        <div className="service-note">
          <span role="status">No matching preview is available for this acquisition.</span>
          <button type="button" onClick={() => setAttempt(n => n + 1)}>Retry imagery</button>
        </div>
      )}
      {preview && previews && <PreviewLayers key={`${folder}/${role}/${attempt}/${showPrediction}`} caseId={caseId} folder={folder} preview={preview}
        aligned={matchedFrames.every(Boolean) && previews.length === 3} practice={practice} series={previews} frames={frames} run={matchesInputs ? run : null} startWithMask={showPrediction}
        heatRequested={heatTarget === role} closeHeat={() => setHeatTarget(null)}
        compare={() => { setHeatTarget(null); setShowPrediction(true); setRole("B"); }}
        onRetry={() => setAttempt(n => n + 1)} />}
    </section>
  );
}

function area(frame: Preview, pixels: number | null, total: number, compact = false) {
  if (frame.pixel_area_m2 !== 100 || frame.usable_fraction == null ||
      frame.usable_hectares == null || frame.usable_hectares !== frame.usable_fraction * total / 100) {
    return "Unavailable (scale unverified)";
  }
  if (pixels === null || !Number.isSafeInteger(pixels) || pixels < 0 || pixels > total) return "Unavailable";
  const hectares = `${(pixels * frame.pixel_area_m2 / 10000).toFixed(2)} ha`;
  return compact ? hectares : `${hectares} (${pixels.toLocaleString("en")} px)`;
}

function rgbArea(frame: Preview, total: number, compact = false) {
  const pair = frame.comparison;
  if (!pair || pair.total !== total || !Number.isSafeInteger(pair.usable) || pair.usable < 1 ||
      pair.usable > total * (frame.usable_fraction ?? 0) || pair.flagged === null ||
      !Number.isSafeInteger(pair.flagged) || pair.flagged < 0 || pair.flagged > pair.usable ||
      frame.threshold !== 0.5 || !layerPath(frame.layers.heatmap)) return null;
  return area(frame, pair.flagged, total, compact);
}

function PairArea({ frame, total }: { frame: Preview; total: number }) {
  const pair = frame.comparison;
  if (frame.role === "A") return null;
  if (frame.usable_fraction === 0 || pair?.usable === 0) {
    return <p className="coverage-warning">No joint coverage with A. Change area is unknown.</p>;
  }
  const measurement = rgbArea(frame, total);
  if (!pair || !measurement) {
    return <p>RGB change area unavailable for this pair.</p>;
  }
  return <section className="pair-area" aria-label="RGB area measurement">
    <h3>RGB change · A → {frame.role}</h3>
    <strong>{measurement}</strong>
    <p>RGB difference of {frame.threshold} or more in pixels usable on both dates.</p>
    <p>Colour changes can include crops and seasonal variation. Forest loss is unverified.</p>
  </section>;
}

function PairPriorities({ entry, series, total, role }: {
  entry?: Prediction; series?: Preview[]; total: number; role: Role;
}) {
  if (!entry) {
    return <section className="pair-priorities" aria-label="Investigation priority">
      <h3>Siamese U-Net unavailable</h3>
      <p role="status">No verified model result for this site. Priority and predicted change area are unavailable.</p>
      {role === "A" && series && <section className="rgb-overview" aria-label="RGB measurements">
        <h3>Satellite colour change</h3>
        <div className="comparison-values">
          {(["B", "C"] as const).map(target => {
            const frame = series.find(item => item.role === target);
            return <div key={target}>
              <span>A → {target}</span>
              <strong>{frame && frame.comparison?.usable === 0 ? "No coverage" :
                (frame && rgbArea(frame, total, true)) ?? "Unavailable"}</strong>
            </div>;
          })}
        </div>
        <p>RGB differences only. Forest loss is unverified.</p>
      </section>}
    </section>;
  }
  return <section className="pair-priorities" aria-label="Investigation priority">
    <h3>Siamese U-Net · predicted change</h3>
    <div className="comparison-values priority-pairs">
      {(["B", "C"] as const).map(target => {
        const share = pairPriority(entry, target);
        const label = share === null ? "No coverage" :
          share > 0 && share < 0.0001 ? "<0.01%" : share < 1 && share > 0.9999 ? ">99.99%" : `${(100 * share).toFixed(2)}%`;
        const pixels = target === "B" ? entry.counts.flagged : entry.counts.changed_ac;
        const frame = series?.find(item => item.role === target);
        return <div key={target}>
          <span>A → {target}</span>
          <strong>{share === null ? label : frame ? area(frame, pixels, total, true) : "Area unavailable"}</strong>
          {share !== null && <>
            <small>Priority <b>{label}</b></small>
            <meter min={0} max={1} value={share} aria-label={`A to ${target} flagged share`} />
          </>}
        </div>;
      })}
    </div>
    <p>Priority is the share of usable pixels flagged by the model. Site confidence is unverified.</p>
  </section>;
}

function PreviewLayers({ aligned, heatRequested, closeHeat, practice, caseId, folder, preview, series, frames, onRetry, run, compare, startWithMask }: {
  aligned: boolean; heatRequested: boolean; closeHeat: () => void;
  practice: boolean; startWithMask: boolean; run?: Run | null; compare: () => void; caseId: SiteId; folder: string; preview: Preview; series: Preview[]; frames: readonly Observation[]; onRetry: () => void;
}) {
  const [enabled, setEnabled] = useState<Layer[]>(["image"]);
  const [failed, setFailed] = useState<Layer[]>([]);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  const [maskSelected, setShow] = useState(startWithMask);
  const show = maskSelected && !heatRequested;
  const [maskError, setMaskError] = useState(false);
  const failedMask = useCallback(() => { setShow(false); setMaskError(true); }, []);
  const entry = run?.sites[caseId];
  const matched = size && size.width === entry?.width && size.height === entry.height;
  const available = Object.keys(layers) as Layer[];
  const noImage = failed.includes("image");
  const outline = enabled.includes("outline") && !failed.includes("outline");
  const heat = heatRequested && !failed.includes("heatmap") && !maskError;
  const modelHeat = heat && matched && entry && preview.role !== "A";
  const shown = heat ? (entry ? ["image"] : ["image", "heatmap"]) : enabled;
  const inspect = practice && preview.role === "C" && preview.followup && size && !noImage;
  const result = inspect ? checkedFollowup(series, frames, size.width * size.height) : null;

  function control(layer: Layer, count?: number) {
    const disabled = noImage || !layerPath(preview.layers[layer]) || count === 0 ||
      (layer !== "image" && !size) || failed.includes(layer);
    return <label key={layer}>
      <input type="checkbox" disabled={disabled} checked={!disabled && shown.includes(layer)}
        onChange={event => {
          if (heatRequested) closeHeat();
          setShow(false);
          setEnabled(event.target.checked ? [...(heatRequested ? ["image" as const] : enabled), layer] : enabled.filter(item => item !== layer));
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
            {modelHeat && entry && <ModelOverlay url={`${folder}/model-heat-${preview.role}.png`}
              checksum={entry.heatmaps[preview.role === "B" ? 0 : 1]} alt="Heatmap" entry={entry} failed={failedMask} />}
            {size && available.filter(layer => layer !== "image" && shown.includes(layer) && !failed.includes(layer)).map(layer => (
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
        {heat && (!entry || matched) && size && !noImage && <div className="heat-scale" role="img" aria-label={entry ? "Model change scale" : "RGB difference scale"}>
          <span>0</span><span className="heat-gradient" /><span>≥ {run?.threshold ?? preview.threshold}</span>
        </div>}
        <figcaption>Contains modified Copernicus Sentinel data · {preview.acquired.slice(0, 4)}</figcaption>
      </figure>
      <div>
        {!noImage && size && <PairPriorities entry={matched ? entry : undefined}
          series={aligned ? series : undefined} role={preview.role} total={size.width * size.height} />}
        {!noImage && size && matched && entry && run && <ChangeResult caseId={caseId} entry={entry} run={run} role={preview.role}
              pixelArea={series.every(item => item.pixel_area_m2 === 100) ? 100 : undefined} show={show} compare={compare}
              toggle={value => { setEnabled(["image"]); setMaskError(false); setShow(value); if (heatRequested) closeHeat(); }} />}
        {maskError && <p role="alert">Could not verify this model mask.</p>}
        {preview.usable_fraction === 0 && <p role="status">No usable pixels on this date.</p>}
        {size && !noImage && aligned && !entry && <PairArea frame={preview} total={size.width * size.height} />}
        {practice && <section className="image-tools" aria-label="Evidence quality">
          <details className="layer-options">
            <summary>Sentinel-2 image quality · {preview.role}</summary>
            <p>Scene classification for {dateLabel(preview.acquired)}. Coverage describes how much of the image can be assessed.</p>
            <dl className="scene-quality">
              <div><dt>Usable pixels</dt><dd>{fraction(preview.usable_fraction)}</dd></div>
              <div><dt>Cloud cover</dt><dd>{fraction(preview.cloud_fraction)}</dd></div>
              <div><dt>Usable image footprint</dt><dd>{typeof preview.usable_hectares === "number" &&
                Number.isFinite(preview.usable_hectares) && preview.usable_hectares >= 0
                ? `${preview.usable_hectares.toFixed(2)} ha` : "Unavailable"}</dd></div>
            </dl>
            <fieldset className="layer-controls">
              <legend>Reference layers</legend>
              {control("cloud")}
              {!entry && preview.role !== "A" && control("outline")}
            </fieldset>
            {shown.includes("cloud") && <p>White marks cloud and cirrus.</p>}
            {outline && !heat && <p>Cyan outlines mark RGB differences of {preview.threshold} or higher.</p>}
          </details>
          {!noImage && failed.length > 0 && (
            <div className="service-note">
              <span role="status">A layer could not load or did not match the image dimensions.</span>
              <button type="button" onClick={onRetry}>Reload imagery</button>
            </div>
          )}
          {inspect && !result && <p role="status">Three-date counts could not be verified. Restage the previews.</p>}
          {result && !entry && <details className="rgb-tools rgb-followup">
            <summary>RGB baseline comparison</summary>
            <section aria-label="Three-date RGB comparison">
            <p>Raw RGB preview{result.usable_ab > 0 && ` · threshold ${result.threshold}`}. These are colour differences, separate from the trained model.</p>
            <dl>
              <div><dt>Usable on A and B</dt><dd>{fraction(result.usable_ab / result.total)}</dd></div>
              <div><dt>Visible at C</dt><dd>{result.flagged
                ? `${result.visible.toLocaleString("en")} of ${result.flagged.toLocaleString("en")} · ${fraction(result.visible / result.flagged)}`
                : "Unavailable"}</dd></div>
              <div><dt>Persistent RGB area</dt><dd>{result.visible && size
                ? area(preview, result.persistent, size.width * size.height) : "Unavailable"}</dd></div>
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
        </section>}
      </div>
    </div>
  );
}
