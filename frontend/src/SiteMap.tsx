import { divIcon, type FitBoundsOptions, latLngBounds, type LatLngTuple } from "leaflet";
import { Scan } from "lucide-react";
import { useEffect, useState } from "react";
import { MapContainer, Marker, TileLayer, useMap, ZoomControl } from "react-leaflet";
import { type SiteId, siteIds, sites } from "./sites";

function position(id: SiteId): LatLngTuple {
  const { latitude, longitude } = sites[id];
  return [latitude, longitude];
}

const bounds = latLngBounds(siteIds.map(position));
const fitOptions: FitBoundsOptions = { padding: [52, 54], animate: false };

function Viewport({ focus }: { focus: SiteId | null }) {
  const map = useMap();

  useEffect(() => {
    function frameSites() {
      map.invalidateSize({ pan: false });
      if (focus) map.setView(position(focus), 10, { animate: false });
      else map.fitBounds(bounds, fitOptions);
    }
    frameSites();
    const resize = new ResizeObserver(frameSites);
    resize.observe(map.getContainer());
    return () => resize.disconnect();
  }, [focus, map]);

  return null;
}

function pin(id: SiteId, selected: boolean) {
  const label = document.createElement("span");
  label.textContent = id;
  return divIcon({
    className: selected ? "pin active" : "pin",
    html: label,
    iconSize: [34, 34],
  });
}

interface Props {
  selected: SiteId | null;
  onSelect: (id: SiteId | null) => void;
}

export function SiteMap({ selected, onSelect }: Props) {
  const [missingTiles, setMissingTiles] = useState(false);
  // Refit even when the user pans away from the overview and selects it again.
  const [reset, setReset] = useState(0);

  return (
    <section className="map" aria-label="Site map">
      <MapContainer bounds={bounds} boundsOptions={fitOptions} minZoom={3}
        maxZoom={18} zoomControl={false} scrollWheelZoom={false}>
        <TileLayer
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          eventHandlers={{
            loading: () => setMissingTiles(false),
            tileerror: () => setMissingTiles(true),
          }}
        />
        <ZoomControl position="bottomright" />
        <Viewport focus={selected} key={reset} />
        {siteIds.map((id) => (
          <Marker key={id} position={position(id)}
            title={`View site ${id}`} icon={pin(id, id === selected)}
            eventHandlers={{ click: () => onSelect(id) }}
          />
        ))}
      </MapContainer>
      <button type="button" className="fit" onClick={() => {
        onSelect(null);
        setReset(value => value + 1);
      }}>
        <Scan size={17} aria-hidden="true" /> All sites
      </button>
      {missingTiles && <p role="status" className="map-warning">Some map tiles are unavailable. Use the site list to continue.</p>}
    </section>
  );
}
