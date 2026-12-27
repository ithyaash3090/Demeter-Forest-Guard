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
}

const demo: Partial<Record<SiteId, Sample>> = {
  BR051: {
    title: "Seasonal fields",
    label: "BR051",
  },
  BR012: {
    title: "Forest boundary",
    label: "BR012",
  },
  BR021: {
    title: "Grove perimeter",
    label: "BR021",
  },
  para_hotspot_xingu: {
    title: "Xingu",
    label: "Xingu",
  },
  tumucumaque_pa: {
    title: "Tumucumaque",
    label: "Tumucumaque",
  },
};

export const samples = siteIds.reduce((all, id) => {
  all[id] = demo[id] ?? {
    title: `Sentinel-2 · ${id}`,
    label: id,
  };
  return all;
}, {} as Record<SiteId, Sample>);

export function siteLabel(id: SiteId) {
  const { label, title } = samples[id];
  return title.endsWith(id) || label === title ? title : `${label} · ${title}`;
}
