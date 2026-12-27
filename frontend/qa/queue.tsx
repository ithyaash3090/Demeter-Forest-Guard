import "@fontsource-variable/inter";
import "../src/styles.css";
import { useState } from "react";
import { createRoot } from "react-dom/client";
import { CaseList } from "../src/CaseList";
import { type QueueState, samples } from "../src/cases";
import { type SiteId, sites } from "../src/sites";

// Standalone test entry point. These synthetic IDs only exist in this bundle.
const groups: Record<QueueState, SiteId[]> = { ranked: [], needs_clearer_imagery: [], open_review: [] };
for (const state of Object.keys(groups) as QueueState[]) {
  for (let n = 1; n <= 100; n++) {
    const id = `SIM-${state}-${n}` as SiteId;
    groups[state].push(id);
    sites[id] = { ...sites.BR051, case_id: id };
    samples[id] = {
      title: `Synthetic forest sector ${n}`,
      label: id,
      prompt: "Synthetic UI test only",
      queue_state: state,
    };
  }
}

function Fixture() {
  const [selected, setSelected] = useState<SiteId | null>(null);
  return <CaseList selected={selected} groups={groups} onSelect={setSelected} />;
}

const root = document.getElementById("root");
if (!root) throw new Error("Missing test container");
createRoot(root).render(<Fixture />);
