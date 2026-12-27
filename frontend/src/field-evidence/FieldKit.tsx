import { useEffect, useState } from "react";
import type { Site } from "../sites";
import template from "./inspection.html?raw";

export function FieldKit({ site }: { site: Site }) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    const { case_id, latitude, longitude, version } = site;
    const metadata = JSON.stringify({ case_id, latitude, longitude, version }).replaceAll("<", "\\u003c");
    const html = template.replace("/*SITE*/null", () => metadata);
    const link = URL.createObjectURL(new Blob([html], { type: "text/html;charset=utf-8" }));
    setUrl(link);
    return () => URL.revokeObjectURL(link);
  }, [site]);
  return <details>
    <summary>Field inspection · offline kit</summary>
    <p>Download the form before leaving coverage. GPS needs device permission. Export photos and observations before clearing browser storage.</p>
    {url && <p><a href={url} target="_blank" rel="noreferrer">Open inspection</a> · <a
      href={url} download={`inspection-${site.case_id}.html`}>Download offline form</a></p>}
  </details>;
}
