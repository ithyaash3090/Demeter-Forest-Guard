import { useEffect, useState } from "react";
import { dateLabel, type Observation, type Role, roles } from "./sites";

const labels = { A: "Baseline", B: "Comparison", C: "Follow-up" };
const layers = { image: "Original imagery", cloud: "Cloud mask", outline: "Change outline", heatmap: "Heatmap", fire: "Fire detections" } as const;
type Layer = keyof typeof layers;
type Preview = { role: Role; acquired: string; stac_id: string; layers: Partial<Record<Layer, string>> };

function isPreview(value: unknown): value is Preview {
  if (!value || typeof value !== "object") return false;
  const preview = value as Partial<Preview>;
  return typeof preview.acquired === "string" && typeof preview.stac_id === "string" &&
    roles.some(role => role === preview.role) && !!preview.layers && typeof preview.layers === "object";
}

function layerPath(path: string | undefined) {
  return typeof path === "string" && /^[a-z0-9_-]+\.png$/i.test(path) ? path : null;
}

export function ImageInspection({ caseId, frames }: { caseId: string; frames: readonly Observation[] }) {
  const [role, setRole] = useState<Role>("A");
  const [previews, setPreviews] = useState<Preview[] | null>(null);
  const folder = `${import.meta.env.BASE_URL}evidence/${encodeURIComponent(caseId)}`;

  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        const response = await fetch(`${folder}/previews.json`, { signal: controller.signal });
        if (!response.ok) throw new Error("Preview index unavailable");
        const data = await response.json();
        if (!controller.signal.aborted) {
          setPreviews(data?.case_id === caseId && Array.isArray(data.frames) ? data.frames.filter(isPreview) : []);
        }
      } catch {
        if (!controller.signal.aborted) setPreviews([]);
      }
    })();
    return () => controller.abort();
  }, [caseId, folder]);

  const frame = frames.find(entry => entry.role === role);
  const preview = previews?.find(entry => entry.role === role &&
    entry.acquired === frame?.acquired && entry.stac_id === frame.stac_id);

  return (
    <section className="image-inspection" aria-label="Image inspection">
      <h3>Compare acquisitions</h3>
      <fieldset>
        <legend>Acquisition date</legend>
        {frames.map(entry => (
          <label key={entry.role}>
            <input type="radio" name={`acquisition-${caseId}`} value={entry.role}
              checked={role === entry.role} onChange={() => setRole(entry.role)} />
            {entry.role} · {labels[entry.role]} · {dateLabel(entry.acquired)}
          </label>
        ))}
      </fieldset>
      {previews === null && <p role="status">Loading imagery…</p>}
      {previews !== null && !preview && <p role="status">No matching preview is available for this acquisition.</p>}
      {preview && <PreviewLayers key={`${folder}/${role}`} folder={folder} preview={preview} />}
    </section>
  );
}

function PreviewLayers({ folder, preview }: { folder: string; preview: Preview }) {
  const [enabled, setEnabled] = useState<Layer[]>(["image"]);
  const [failed, setFailed] = useState<Layer[]>([]);
  const available = Object.keys(layers) as Layer[];
  const original = layerPath(preview.layers.image);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);

  return (
    <>
      <fieldset className="layer-controls">
        <legend>Layers</legend>
        {available.map(layer => {
          const present = !!layerPath(preview.layers[layer]) && (layer === "image" || !!size);
          const disabled = !present || failed.includes(layer);
          return <label key={layer}>
            <input type="checkbox" disabled={disabled} checked={!disabled && enabled.includes(layer)}
              onChange={event => setEnabled(event.target.checked
                ? [...enabled, layer] : enabled.filter(item => item !== layer))} />
            {layers[layer]}{disabled ? " (unavailable)" : ""}
          </label>;
        })}
      </fieldset>
      {original && !failed.includes("image") && (
        <figure className="preview-stack">
          <img src={`${folder}/${original}`} alt={`${labels[preview.role]} satellite RGB preview`}
            style={{ visibility: enabled.includes("image") ? "visible" : "hidden" }}
            onLoad={event => setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })}
            onError={() => setFailed(items => [...items, "image"])} />
          {size && enabled.filter(layer => layer !== "image" && !failed.includes(layer)).map(layer => (
            <img className="preview-overlay" key={layer} src={`${folder}/${layerPath(preview.layers[layer])}`} alt={layers[layer]}
              onLoad={event => {
                if (event.currentTarget.naturalWidth !== size.width || event.currentTarget.naturalHeight !== size.height) {
                  setFailed(items => [...items, layer]);
                }
              }}
              onError={() => setFailed(items => [...items, layer])} />
          ))}
          <figcaption>Contains modified Copernicus Sentinel data · {dateLabel(preview.acquired)}</figcaption>
        </figure>
      )}
      {failed.length > 0 && <p role="status">Some layers failed to load or did not match the image dimensions.</p>}
    </>
  );
}
