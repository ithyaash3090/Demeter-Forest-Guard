import { divIcon, point, type Map as LeafletMap, type FitBoundsOptions, latLngBounds, type LatLngTuple } from "leaflet";
import { Scan } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { MapContainer, Marker, TileLayer, useMap, ZoomControl } from "react-leaflet";
import { samples } from "./cases";
import { type SiteId, siteIds, sites } from "./sites";

function position(id: SiteId): LatLngTuple {
  const { latitude, longitude } = sites[id];
  return [latitude, longitude];
}

const bounds = latLngBounds(siteIds.map(position));
const fitOptions: FitBoundsOptions = { padding: [70, 62], animate: false };

function Viewport({ focus }: { focus: SiteId | null }) {
  const map = useMap();

  useEffect(() => {
    map.invalidateSize({ pan: false });
    if (focus) map.setView(position(focus), 14, { animate: false });
    else map.fitBounds(bounds, fitOptions);

    // Preserve a reviewer's pan and zoom when the layout or phone orientation changes.
    // Only the overview needs to refit every marker to the new dimensions.
    const resize = new ResizeObserver(() => {
      map.invalidateSize({ animate: false, pan: true });
      if (!focus) map.fitBounds(bounds, fitOptions);
    });
    resize.observe(map.getContainer());
    return () => resize.disconnect();
  }, [focus, map]);

  return null;
}

// Cluster by screen distance. This has no effect on source alert grouping or priority.
export function groupSites(map: Pick<LeafletMap, "project">, zoom: number) {
  const groups: SiteId[][] = [];
  for (const id of siteIds) {
    const pixel = map.project(position(id), zoom);
    const nearby = zoom < 18 && groups.find(group =>
      pixel.distanceTo(map.project(position(group[0]), zoom)) < 46);
    if (nearby) nearby.push(id);
    else groups.push([id]);
  }
  return groups;
}

function Markers({ selected, onSelect, selectedReportCount }: Omit<Props, "overview">) {
  const map = useMap();
  const [zoom, setZoom] = useState(map.getZoom() ?? 4);
  // Stay subscribed while Viewport synchronously changes zoom on selection.
  useEffect(() => {
    const update = () => setZoom(map.getZoom() ?? 4);
    map.on("zoomend", update);
    update();
    return () => { map.off("zoomend", update); };
  }, [map]);
  const groups = useMemo(() => groupSites(map, zoom), [map, zoom]);
  return groups.map(group => {
    const id = group[0];
    if (group.length === 1) {
      return <Marker key={id} position={position(id)} title={`View site ${id}`}
        zIndexOffset={id === selected ? 1000 : 0}
        icon={pin(id, id === selected, id === selected ? selectedReportCount : undefined)}
        eventHandlers={{ click: () => onSelect(id) }} />;
    }
    const area = latLngBounds(group.map(position));
    const active = selected && group.includes(selected);
    const title = `Zoom to ${group.length} sites${active ? ` including ${selected}` : ""}`;
    return <Marker key={group.join("-")} title={title} alt={title} position={area.getCenter()}
      icon={divIcon({ className: active ? "site-cluster current" : "site-cluster",
        iconSize: [38, 38], html: String(group.length) })}
      eventHandlers={{ click: () => {
        const target = map.getBoundsZoom(area, false, point(96, 96));
        map.setView(area.getCenter(), Math.min(18, Math.max(zoom + 1, target)), { animate: false });
      } }} />;
  });
}

function pin(id: SiteId, selected: boolean, reportCount?: number) {
  const label = document.createElement("span");
  label.textContent = reportCount && reportCount > 1
    ? `${samples[id].label} Â· ${reportCount} reports` : samples[id].label;
  // Offset the neighbouring labels so each marker remains selectable at overview zoom.
  if (id === "BR012" || id === "tumucumaque_pa") label.className = "west";
  if (id === "para_hotspot_xingu") label.className = "east";
  return divIcon({
    className: selected ? "pin active" : "pin",
    html: label,
    iconSize: [28, 28],
  });
}

interface Props {
  selected: SiteId | null;
  overview: boolean;
  selectedReportCount?: number;
  onSelect: (id: SiteId | null) => void;
}

export function SiteMap({ selected, overview, onSelect, selectedReportCount }: Props) {
  const [missingTiles, setMissingTiles] = useState(false);
  // Refit even when the user pans away from the overview and selects it again.
  const [reset, setReset] = useState(0);

  return (
    <section className="map" aria-label="Site map">
      <MapContainer bounds={bounds} boundsOptions={fitOptions} minZoom={4} zoomSnap={0.25}
        maxZoom={18} zoomControl={false} scrollWheelZoom={false}>
        <TileLayer
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          eventHandlers={{
            loading: () => setMissingTiles(false),
            tileerror: () => setMissingTiles(true),
          }}
        />
        <ZoomControl position="topleft" />
        <Viewport focus={overview ? null : selected} key={reset} />
        <Markers selected={selected} onSelect={onSelect} selectedReportCount={selectedReportCount} />
      </MapContainer>
      <button type="button" className="fit" onClick={() => {
        onSelect(null);
        setReset(value => value + 1);
      }}>
        <Scan size={17} aria-hidden="true" /> All sites
      </button>
      {overview && !missingTiles && <p className="cluster-guide">Select a number to zoom in · Each pin is one site</p>}
      {missingTiles && <p role="status" className="map-warning">Some map tiles are unavailable. Use the site list to continue.</p>}
    </section>
  );
}
