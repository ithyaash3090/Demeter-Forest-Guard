import { type SiteId, siteIds } from "./sites";

export const queues = {
  ranked: "Ranked",
  needs_clearer_imagery: "Needs clearer imagery",
  open_review: "Open review",
} as const;

export type QueueState = keyof typeof queues;

interface Sample {
  title: string;
  label: string;
  queue_state: QueueState;
  prompt: string;
  alert?: { source: "simulated-seed"; source_id: string; alert_date: string };
}

// The order and review prompts are illustrative. Only the backend assigns priority.
const demo: Partial<Record<SiteId, Sample>> = {
  BR051: {
    title: "Seasonal fields",
    label: "BR051",
    queue_state: "ranked",
    alert: { source: "simulated-seed", source_id: "SEED-BR051-01", alert_date: "2024-07-24" },
    prompt: "Compare the fields with the forest edge. Vegetation cover also includes crops and grass.",
  },
  BR012: {
    title: "Forest boundary",
    label: "BR012",
    queue_state: "ranked",
    alert: { source: "simulated-seed", source_id: "SEED-BR012-01", alert_date: "2024-07-25" },
    prompt: "Check whether the change along the forest edge remains visible in the follow-up.",
  },
  BR021: {
    title: "Grove perimeter",
    label: "BR021",
    queue_state: "ranked",
    alert: { source: "simulated-seed", source_id: "SEED-BR021-01", alert_date: "2024-07-22" },
    prompt: "Check whether the stripes in the fields extend into the central grove.",
  },
  para_hotspot_xingu: {
    title: "Xingu",
    label: "Xingu",
    queue_state: "needs_clearer_imagery",
    prompt: "Clouds obscure the follow-up. Keep this case unranked until a clearer image is available.",
  },
  tumucumaque_pa: {
    title: "Tumucumaque",
    label: "Tumucumaque",
    queue_state: "open_review",
    prompt: "Review the images directly. A historical record through 2024 cannot establish conditions in 2026.",
  },
};

export const samples = siteIds.reduce((all, id) => {
  all[id] = demo[id] ?? {
    title: `Sentinel-2 · ${id}`,
    label: id,
    queue_state: "open_review",
    prompt: "Compare the three July images. The review alert is simulated. The RGB measurements describe visible change and cannot establish forest loss.",
  };
  return all;
}, {} as Record<SiteId, Sample>);

export function siteLabel(id: SiteId) {
  const { label, title } = samples[id];
  return title.endsWith(id) || label === title ? title : `${label} · ${title}`;
}
