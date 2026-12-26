import { useEffect, useState } from "react";
import { readSignal } from "./caseApi";
import { dateLabel, type Observation, type Role } from "./sites";

const labels = { A: "Baseline", B: "Comparison", C: "Follow-up" };
const layers = {
  image: "Original imagery", cloud: "Cloud mask", outline: "Change outline",
  heatmap: "Heatmap", fire: "Fire detections",
};
const descriptions = {
  A: "Use A as the baseline. Coverage for A and B counts pixels usable on both dates.",
  B: "Compare B with A. The initial change mask covers only pixels usable on both dates.",
  C: "Follow-up coverage counts visible flagged pixels. Persistence counts how many of those still show change.",
};
type Layer = keyof typeof layers;
type Preview = Observation & {
  layers: Partial<Record<Layer, string>>;
  usable_fraction?: number;
  cloud_fraction?: number;
  threshold?: number;
  fire_count?: number;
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

export function ImageInspection({ caseId, frames }: { caseId: string; frames: readonly Observation[] }) {
  const [role, setRole] = useState<Role>("A");
  const [attempt, setAttempt] = useState(0);
  const [previews, setPreviews] = useState<Preview[] | null>(null);
  const folder = `${import.meta.env.BASE_URL}evidence/${encodeURIComponent(caseId)}`;

  useEffect(() => {
    setPreviews(null);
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
          setPreviews(data?.case_id === caseId && Array.isArray(data.frames) ? data.frames : []);
        }
      } catch {
        if (!controller.signal.aborted) setPreviews([]);
      }
    })();
    return () => controller.abort();
  }, [caseId, folder, attempt]);

  const frame = frames.find(entry => entry.role === role);
  const matches = previews?.filter(entry => entry?.role === role && frame &&
    entry.acquired === frame.acquired && entry.stac_id === frame.stac_id);
  const preview = matches?.length === 1 && layerPath(matches[0].layers?.image) ? matches[0] : null;

  return (
    <section className="image-inspection" aria-label="Image inspection">
      <fieldset className="dates">
        <legend>Acquisition date</legend>
        {frames.map(entry => (
          <label key={entry.role}>
            <input type="radio" name={`acquisition-${caseId}`} value={entry.role}
              checked={role === entry.role} onChange={() => setRole(entry.role)} />
            <span>{entry.role} · {labels[entry.role]}
              <time dateTime={entry.acquired}>{dateLabel(entry.acquired)}</time>
            </span>
          </label>
        ))}
      </fieldset>
      <p aria-live="polite">{descriptions[role]}</p>
      {previews === null && <p role="status">Loading imagery…</p>}
      {previews !== null && !preview && (
        <div className="service-note">
          <span role="status">No matching preview is available for this acquisition.</span>
          <button type="button" onClick={() => setAttempt(n => n + 1)}>Retry imagery</button>
        </div>
      )}
      {preview && <PreviewLayers key={`${folder}/${role}/${attempt}`} folder={folder} preview={preview}
        onRetry={() => setAttempt(n => n + 1)} />}
    </section>
  );
}

function PreviewLayers({ folder, preview, onRetry }: { folder: string; preview: Preview; onRetry: () => void }) {
  const [enabled, setEnabled] = useState<Layer[]>(["image"]);
  const [failed, setFailed] = useState<Layer[]>([]);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  const available = Object.keys(layers) as Layer[];
  const noImage = failed.includes("image");
  const outline = enabled.includes("outline") && !failed.includes("outline");
  const heat = enabled.includes("heatmap") && !failed.includes("heatmap");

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
      <div>
        <dl className="scene-quality">
          <div><dt>Usable tile</dt><dd>{fraction(preview.usable_fraction)}</dd></div>
          <div><dt>Cloud cover</dt><dd>{fraction(preview.cloud_fraction)}</dd></div>
        </dl>
        {preview.usable_fraction === 0 && <p role="status">No usable pixels on this date. Wait for clearer imagery.</p>}
        <fieldset className="layer-controls">
          <legend>Layers</legend>
          {available.map(layer => {
            const disabled = noImage || !layerPath(preview.layers[layer]) ||
              (layer !== "image" && !size) || failed.includes(layer);
            return <label key={layer}>
              <input type="checkbox" disabled={disabled} checked={!disabled && enabled.includes(layer)}
                onChange={event => setEnabled(event.target.checked
                  ? [...enabled, layer] : enabled.filter(item => item !== layer))} />
              {layers[layer]}{disabled && <small>Unavailable</small>}
            </label>;
          })}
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
      </div>
    </div>
  );
}
