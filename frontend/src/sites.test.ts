import { describe, expect, it } from "vitest";
import { isArchiveSite, dateLabel, roles, siteIds, sites } from "./sites";

describe("Sentinel-2 site handoff", () => {
  it("keeps the five demo sites and fifteen distinct source scenes", () => {
    const primary = siteIds.filter(id => !isArchiveSite(id));
    expect(primary.sort()).toEqual(["BR012", "BR021", "BR051", "para_hotspot_xingu", "tumucumaque_pa"]);
    expect(siteIds.flatMap(id => sites[id].frames)).toHaveLength(306);
    const scenes = primary.flatMap(id => sites[id].frames.map(frame => frame.stac_id));
    expect(new Set(scenes).size).toBe(15);
  });

  it.each(siteIds)("%s has ordered dates and WGS84 coordinates in Brazil", (id) => {
    const { latitude, longitude, frames } = sites[id];
    expect(latitude).toBeGreaterThan(-34);
    expect(latitude).toBeLessThan(6);
    expect(longitude).toBeGreaterThan(-74);
    expect(longitude).toBeLessThan(-34);
    let previous = "";
    expect(frames.map(frame => frame.role)).toEqual(roles);
    for (const { acquired, stac_id } of frames) {
      expect(acquired > previous).toBe(true);
      expect(new Date(acquired).toISOString().slice(0, 10)).toBe(acquired);
      expect(stac_id).toContain(`_${acquired.replaceAll("-", "")}`);
      previous = acquired;
    }
  });

  it("displays the acquisition day independent of the reviewer's time zone", () => {
    expect(dateLabel(sites.BR051.frames[0].acquired)).toBe("12 Jul 2023");
  });
});
