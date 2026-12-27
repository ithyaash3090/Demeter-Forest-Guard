import { divIcon, point, type Map as LeafletMap, type FitBoundsOptions, latLngBounds, type LatLngTuple } from "leaflet";
import { Scan } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { MapContainer, Marker, TileLayer, useMap, ZoomControl } from "react-leaflet";
import { samples, type QueueState } from "./cases";
import { queueNames } from "./useQueues";
import { type SiteId, siteIds, sites } from "./sites";

function position(id: SiteId): LatLngTuple {
  const { latitude, longitude } = sites[id];
  return [latitude, longitude];
}

const bounds = latLngBounds(siteIds.map(position));
const fitOptions: FitBoundsOptions = { padding: [70, 62], animate: false };

function fitOverview(map: LeafletMap, ids: SiteId[]) {
  // Leave room for the desktop legend below the southernmost sites.
  const padding = map.getSize().y > 300 ? 98 : 62;
  map.fitBounds(ids.length ? latLngBounds(ids.map(position)) : bounds, { ...fitOptions, maxZoom: 14, paddingBottomRight: [70, padding] });
}

function Viewport({ focus, ids }: { focus: SiteId | null; ids: SiteId[] }) {
  const map = useMap();

  useEffect(() => {
    map.invalidateSize({ pan: false });
    if (focus) map.setView(position(focus), 14, { animate: false });
    else fitOverview(map, ids);

    // Preserve a reviewer's pan and zoom when the layout or phone orientation changes.
    // Only the overview needs to refit every marker to the new dimensions.
    const resize = new ResizeObserver(() => {
      map.invalidateSize({ animate: false, pan: true });
      if (!focus) fitOverview(map, ids);
    });
    resize.observe(map.getContainer());
    return () => resize.disconnect();
  }, [focus, map, ids]);

  return null;
}

// Cluster by screen distance. This has no effect on source alert grouping or priority.
export function groupSites(map: Pick<LeafletMap, "project">, zoom: number, ids: SiteId[] = siteIds) {
  const groups: SiteId[][] = [];
  for (const id of ids) {
    const pixel = map.project(position(id), zoom);
    const nearby = zoom < 18 && groups.find(group =>
      pixel.distanceTo(map.project(position(group[0]), zoom)) < 46);
    if (nearby) nearby.push(id);
    else groups.push([id]);
  }
  return groups;
}

type Groups = Record<QueueState, SiteId[]>;

function clusterBadge(ids: SiteId[], queues?: Groups) {
  const badge = document.createElement("span");
  badge.textContent = String(ids.length);
  if (queues) {
    let start = 0;
    const segments = queueNames.map(state => {
      const count = ids.filter(id => queues[state].includes(id)).length;
      const end = start + count * 100 / ids.length;
      const segment = `var(--${state}) ${start}% ${end}%`;
      start = end;
      return segment;
    });
    segments.push(`var(--muted) ${start}% 100%`);
    badge.style.background = `conic-gradient(${segments.join(",")})`;
  }
  return badge;
}

function Markers({ selected, onSelect, selectedReportCount, groups: queues, ids }: Props & { ids: SiteId[] }) {
  const map = useMap();
  const [zoom, setZoom] = useState(map.getZoom() ?? 4);
  // Stay subscribed while Viewport synchronously changes zoom on selection.
  useEffect(() => {
    const update = () => setZoom(map.getZoom() ?? 4);
    map.on("zoomend", update);
    update();
    return () => { map.off("zoomend", update); };
  }, [map]);
  const groups = useMemo(() => groupSites(map, zoom, ids), [map, zoom, ids]);
  return groups.map(group => {
    const id = group[0];
    if (group.length === 1) {
      return <Marker key={id} position={position(id)} title={`View site ${id}`}
        zIndexOffset={id === selected ? 1000 : 0}
        icon={pin(id, id === selected, id === selected ? selectedReportCount : undefined,
          queues && queueNames.find(state => queues[state].includes(id)))}
        eventHandlers={{ click: () => onSelect(id) }} />;
    }
    const area = latLngBounds(group.map(position));
    const active = selected && group.includes(selected);
    const title = `Zoom to ${group.length} sites${active ? ` including ${selected}` : ""}`;
    return <Marker key={group.join("-")} title={title} alt={title} position={area.getCenter()}
      icon={divIcon({ className: active ? "site-cluster current" : "site-cluster",
        iconSize: [42, 42], html: clusterBadge(group, queues) })}
      eventHandlers={{ click: () => {
        const target = map.getBoundsZoom(area, false, point(96, 96));
        map.setView(area.getCenter(), Math.min(18, Math.max(zoom + 1, target)), { animate: false });
      } }} />;
  });
}

function pin(id: SiteId, selected: boolean, reportCount?: number, state?: QueueState) {
  const label = document.createElement("span");
  if (state) label.dataset.state = state;
  label.textContent = reportCount && reportCount > 1
    ? `${samples[id].label} · ${reportCount} reports` : samples[id].label;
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
  filtered?: boolean;
  groups?: Groups;
  labels?: Record<QueueState, string>;
  selected: SiteId | null;
  selectedReportCount?: number;
  onSelect: (id: SiteId) => void;
}

export function SiteMap({ filtered, selected, onSelect, selectedReportCount, groups, labels }: Props) {
  const ids = useMemo(() => filtered && groups ? Object.values(groups).flat() : siteIds, [filtered, groups]);
  const [missingTiles, setMissingTiles] = useState(false);
  // Refit even when the user pans away from the overview and selects it again.
  const [reset, setReset] = useState(0);

  return (
    <section className="map" aria-label="Site map">
      <MapContainer bounds={bounds} boundsOptions={fitOptions} minZoom={2} zoomSnap={0.25}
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
        <Viewport ids={ids} focus={selected} key={reset} />
        <Markers ids={ids} selected={selected} onSelect={onSelect} groups={groups} selectedReportCount={selectedReportCount} />
      </MapContainer>
      {filtered && !ids.length && <p className="map-warning">No sites match these filters.</p>}
      {!selected && groups && labels && <div className="map-key">
        {queueNames.map(state => <span key={state} data-state={state}>
          {labels[state]} <b>{groups[state].length}</b>
        </span>)}
      </div>}
      {!selected && <button type="button" className="fit" onClick={() => setReset(value => value + 1)}>
        <Scan size={17} aria-hidden="true" /> {filtered ? "Fit results" : "All sites"}
      </button>}
      {missingTiles && ids.length > 0 && <p role="status" className="map-warning">Some map tiles are unavailable. Use the site list to continue.</p>}
    </section>
  );
}
