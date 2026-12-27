import { divIcon, type LatLngTuple } from "leaflet";
import { Download, Printer, Trees, Route, Search } from "lucide-react";
import { useEffect, useState } from "react";
import { MapContainer, Marker, Polyline, TileLayer, Tooltip, useMap } from "react-leaflet";
import { type SiteId, siteIds, sites } from "./sites";
import { Deployment } from "./Deployment";
import { useQueues } from "./useQueues";
import { planVisits, type Stop, toGpx, validPoint } from "./visits";
import "./visits.css";

const example: SiteId[] = ["BR041", "BR062", "BR065", "BR071", "BR082"];
const all = siteIds.slice().sort();
const km = (n: number) =>
  `${n.toLocaleString("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 })} km`;
const coords = (p: Omit<Stop, "id">) => [p.latitude, p.longitude].map((n) => n.toFixed(6)).join(", ");

export function VisitPage() {
  const { escalated, sample, offline } = useQueues();
  return (
    <VisitPlanner
      escalated={escalated}
      status={sample ? (offline ? "Queues offline" : "Loading queues") : "API queues"}
    />
  );
}

function VisitPins({ stops, positions }: { stops: Stop[]; positions: LatLngTuple[] }) {
  const map = useMap();
  const [zoom, setZoom] = useState(map.getZoom());
  useEffect(() => {
    const update = () => setZoom(map.getZoom());
    map.on("zoomend", update);
    return () => {
      map.off("zoomend", update);
    };
  }, [map]);
  const groups: number[][] = [];
  positions.forEach((pos, i) => {
    const pixel = map.project(pos, zoom);
    const group = groups.find((g) => pixel.distanceTo(map.project(positions[g[0]], zoom)) < 34);
    if (group) group.push(i);
    else groups.push([i]);
  });
  return groups.map((group) => {
    const first = group[0];
    const label =
      group.length > 2 ? `${first || "S"} +${group.length - 1}` : group.map((i) => i || "S").join("·");
    const title = group.map((i) => `${i || "S"} · ${stops[i].id}`).join(", ");
    return (
      <Marker
        key={first}
        title={title}
        position={positions[first]}
        eventHandlers={{
          click: () => {
            if (group.length > 1) map.setView(positions[first], Math.min(18, zoom + 3));
          },
        }}
        icon={divIcon({
          className: first ? "vpin" : "vpin origin",
          html: label,
          iconSize: [group.length > 1 ? 52 : 30, 30],
        })}
      >
        <Tooltip>{title}</Tooltip>
      </Marker>
    );
  });
}
function RouteMap({ stops }: { stops: Stop[] }) {
  const [failed, setFailed] = useState(false);
  const positions: LatLngTuple[] = stops.map((p) => [p.latitude, p.longitude]);
  return (
    <div className="vmap">
      <MapContainer
        bounds={positions}
        boundsOptions={{ padding: [36, 36], maxZoom: 15 }}
        maxZoom={18}
        scrollWheelZoom={false}
      >
        <TileLayer
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          eventHandlers={{ tileerror: () => setFailed(true) }}
        />
        <Polyline positions={positions} color="white" weight={8} />
        <Polyline positions={positions} color="#126654" weight={4} />
        <VisitPins stops={stops} positions={positions} />
      </MapContainer>
      {failed && <span>Some map tiles unavailable</span>}
    </div>
  );
}

export function VisitPlanner({
  escalated = [],
  status = "Standalone demo",
}: {
  escalated?: SiteId[];
  status?: string;
}) {
  const [lat, setLat] = useState("-10.8");
  const [lon, setLon] = useState("-63.9");
  const [ids, setIds] = useState<SiteId[]>(example);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("All");
  const [original, setOriginal] = useState(false);
  const start = { id: "Forest Office", latitude: Number(lat), longitude: Number(lon) };
  const valid = lat.trim() && lon.trim() && validPoint(start);
  const plan =
    valid && ids.length
      ? planVisits(
          start,
          ids.map((id) => ({ id, ...sites[id] })),
        )
      : null;
  const route = plan && (original ? plan.baseline : plan.optimized);
  const listed = (filter === "Selected" ? ids : filter === "Escalated" ? escalated : all).filter((id) =>
    id.toLowerCase().includes(query.trim().toLowerCase()),
  );
  function reset(selected: SiteId[]) {
    setIds(selected);
    setQuery("");
    setFilter("All");
    setOriginal(false);
  }
  return (
    <>
      <header className="masthead">
        <span className="brand">
          <Trees />
          Demeter
        </span>
        <span className="product">Forest Guard</span>
        <span className="sample">Sample data</span>
        <Deployment />
      </header>
      <main className="visits">
        <div className="vbar">
          <div>
            <h1>Field visit planner</h1>
            <p>Brazil · {ids.length} stops · One way from Forest Office · Sample data</p>
          </div>
          {plan && (
            <div className="vactions">
              <button type="button" onClick={() => window.print()}>
                <Printer size={17} />
                Print list
              </button>
              <a
                href={`data:application/gpx+xml;charset=utf-8,${encodeURIComponent(toGpx(plan.optimized.stops))}`}
                download="demeter-optimized.gpx"
              >
                <Download size={17} />
                Export GPX
              </a>
            </div>
          )}
        </div>
        <div className="vgrid">
          <aside>
            <h2>Forest Office</h2>
            <p>Replace the example start with your coordinates.</p>
            <div className="vinputs">
              <label>
                Latitude
                <input
                  type="number"
                  step="any"
                  min="-90"
                  max="90"
                  value={lat}
                  onChange={(e) => setLat(e.target.value)}
                />
              </label>
              <label>
                Longitude
                <input
                  type="number"
                  step="any"
                  min="-180"
                  max="180"
                  value={lon}
                  onChange={(e) => setLon(e.target.value)}
                />
              </label>
            </div>
            <div className="vbar">
              <h2>Investigations</h2>
              <button type="button" onClick={() => reset([])}>
                Clear all
              </button>
            </div>
            <label className="vsearch">
              <Search size={17} />
              <input
                type="search"
                aria-label="Search cases"
                placeholder="Search case ID"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <div className="vtabs">
              {["All", "Escalated", "Selected"].map((name, i) => (
                <button
                  type="button"
                  key={name}
                  aria-pressed={filter === name}
                  onClick={() => setFilter(name)}
                >
                  {name} {[all, escalated, ids][i].length}
                </button>
              ))}
            </div>
            <div className="vlist">
              {listed.map((id) => (
                <label key={id}>
                  <input
                    type="checkbox"
                    checked={ids.includes(id)}
                    onChange={(e) => setIds(e.target.checked ? [...ids, id] : ids.filter((x) => x !== id))}
                  />
                  <span>
                    {id}
                    <small>{coords(sites[id])}</small>
                  </span>
                  {ids.includes(id) && <b>{ids.indexOf(id) + 1}</b>}
                </label>
              ))}
              {!listed.length && (
                <p>
                  {filter === "Escalated" && status !== "API queues"
                    ? "Escalations require live queues."
                    : "No matching cases."}
                </p>
              )}
            </div>
            <p>{status} · Numbers show selection order.</p>
            <button
              type="button"
              onClick={() => {
                reset(example);
                setLat("-10.8");
                setLon("-63.9");
              }}
            >
              Restore five-stop example
            </button>
          </aside>
          <section aria-label="Route comparison">
            {plan && route ? (
              <>
                <div className="vstats" aria-live="polite">
                  <div>
                    Original<strong>{km(plan.baseline.km)}</strong>
                  </div>
                  <div>
                    Optimized<strong>{km(plan.optimized.km)}</strong>
                  </div>
                  <div>
                    Distance saved<strong>{km(plan.baseline.km - plan.optimized.km)}</strong>
                  </div>
                </div>
                <div className="vbar vmode">
                  <h2>
                    <Route size={19} />
                    Route map
                  </h2>
                  <div className="vtabs">
                    {["Original", "Optimized"].map((name, i) => (
                      <button
                        key={name}
                        type="button"
                        aria-pressed={original === !i}
                        onClick={() => setOriginal(!i)}
                      >
                        {name}
                      </button>
                    ))}
                  </div>
                </div>
                <RouteMap key={JSON.stringify([lat, lon, ids, original])} stops={route.stops} />
                <p>
                  S marks the start. <span className="map-tip">Zoom in to separate grouped stops. </span>{" "}
                  Distances are straight-line estimates. Check roads and site access separately.
                </p>
                <h2>Optimized visit list</h2>
                <p>Print and GPX use this order. The route ends at the final stop.</p>
                <table>
                  <thead>
                    <tr>
                      <th>Stop</th>
                      <th>Latitude, longitude</th>
                      <th>Leg</th>
                    </tr>
                  </thead>
                  <tbody>
                    {plan.optimized.stops.map((p, i) => (
                      <tr key={p.id}>
                        <td>
                          {i ? `☐ ${i}. ` : "S · "}
                          {p.id}
                        </td>
                        <td>{coords(p)}</td>
                        <td>{km(plan.optimized.legs[i])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="visit-notes">
                  <h2>Field notes</h2>
                  <p>Officer ____________________________　 Date _______________</p>
                  <div />
                  <div />
                  <div />
                  <div />
                </div>
              </>
            ) : (
              <p role="alert">
                {valid
                  ? "Select at least one investigation to plan a route."
                  : "Enter latitude from −90 to 90 and longitude from −180 to 180."}
              </p>
            )}
          </section>
        </div>
      </main>
    </>
  );
}
