import primary from "./sites.json";
import additional from "./additional.json";

const index = { ...primary, ...additional };
export function isArchiveSite(id: string) {
  return Object.hasOwn(additional, id);
}

export type SiteId = keyof typeof index;
export const roles = ["A", "B", "C"] as const;
export type Role = (typeof roles)[number];

export interface Observation {
  role: Role;
  acquired: string;
  stac_id: string;
}

export interface Site {
  case_id: SiteId;
  source: "Sentinel-2 L2A";
  version: number;
  latitude: number;
  longitude: number;
  frames: readonly [Observation, Observation, Observation];
}

export const siteIds = Object.keys(index) as SiteId[];

function validateSite(id: SiteId, site: (typeof index)[SiteId]): asserts site is (typeof index)[SiteId] & Site {
  if (site.case_id !== id || site.source !== "Sentinel-2 L2A" ||
      site.frames.length !== roles.length ||
      roles.some((role, i) => site.frames[i].role !== role)) {
    throw new Error(`Invalid site metadata for ${id}`);
  }
}

export const sites = siteIds.reduce((result, id) => {
  const site = index[id];
  validateSite(id, site);
  result[id] = site;
  return result;
}, {} as Record<SiteId, Site>);

const shortDate = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});

export function dateLabel(iso: string) {
  return shortDate.format(new Date(iso));
}
