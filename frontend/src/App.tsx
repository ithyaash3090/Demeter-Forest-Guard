import { FlaskConical, Trees } from "lucide-react";
import { dateLabel, siteIds, sites } from "./sites";

export function App() {
  return (
    <>
      <header className="masthead">
        <span className="brand"><Trees aria-hidden="true" />Demeter</span>
        <span className="product">Forest Guard</span>
        <span className="sample"><FlaskConical size={15} aria-hidden="true" />Sample data</span>
      </header>
      <main>
        <h1>Brazil site index</h1>
        <p>Sentinel-2 acquisition dates for the three review sites.</p>
        <div className="index">
          {siteIds.map((id) => (
            <section key={id}>
              <h2>{id}</h2>
              {sites[id].frames.map(({ role, acquired }) => {
                return <p key={role}>{role} · <time dateTime={acquired}>{dateLabel(acquired)}</time></p>;
              })}
            </section>
          ))}
        </div>
      </main>
    </>
  );
}
