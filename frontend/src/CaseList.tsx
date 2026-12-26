import { ChevronRight, MapPin } from "lucide-react";
import { dateLabel, type SiteId, siteIds, sites } from "./sites";

export const titles: Record<SiteId, string> = {
  BR051: "Seasonal fields",
  BR012: "Forest boundary",
  BR021: "Grove perimeter",
};

interface Props {
  selected: SiteId | null;
  onSelect: (id: SiteId) => void;
}

export function CaseList({ selected, onSelect }: Props) {
  return (
    <section className="case-list" aria-label="Sample cases">
      <h2>Review sites <span className="count">{siteIds.length}</span></h2>
      {siteIds.map((id) => (
        <button className="case-row" type="button" key={id}
          aria-label={`${id} ${titles[id]}, last image ${dateLabel(sites[id].frames[2].acquired)}`}
          aria-pressed={selected === id} onClick={() => onSelect(id)}>
          <MapPin size={20} aria-hidden="true" />
          <span>
            <small>{id}</small>
            <strong>{titles[id]}</strong>
            <span className="last-image">Last image · {dateLabel(sites[id].frames[2].acquired)}</span>
          </span>
          <ChevronRight size={18} aria-hidden="true"/>
        </button>
      ))}
    </section>
  );
}
