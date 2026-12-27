import { CRS, latLng, type Map as LeafletMap } from "leaflet";
import { expect, it } from "vitest";
import { groupSites } from "./SiteMap";
import { siteIds } from "./sites";

it("accounts for all 102 sites at every zoom and separates them at full zoom", () => {
  const map: Pick<LeafletMap, "project"> = {
    project: (coords, zoom = 4) => CRS.EPSG3857.latLngToPoint(latLng(coords), zoom),
  };
  expect(siteIds).toHaveLength(102);
  for (const zoom of [4, 6.25, 9, 12, 14, 18]) {
    const groups = groupSites(map, zoom);
    expect(groups.flat().sort()).toEqual([...siteIds].sort());
    if (zoom === 4) expect(groups.length).toBeLessThan(25);
    if (zoom >= 14) expect(groups).toHaveLength(102);
  }
});
