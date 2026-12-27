import { ChevronDown, Clock3 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import "./deployment.css";

const zone = "Asia/Kolkata";
const clock = new Intl.DateTimeFormat("en-GB", {
  timeZone: zone, hour: "2-digit", minute: "2-digit",
});
const calendar = new Intl.DateTimeFormat("en-GB", {
  timeZone: zone, dateStyle: "medium", timeStyle: "medium",
});

export function Deployment() {
  const panel = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!open) return;
    function closeOutside(event: Event) {
      if (event.target instanceof Node && !panel.current?.contains(event.target)) setOpen(false);
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setOpen(false);
        trigger.current?.focus();
      }
    }
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("focusin", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("focusin", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open]);

  const stamp = document.querySelector<HTMLMetaElement>('meta[name="demeter-deployment"]');
  if (!stamp) return null;
  const { revision, environment } = stamp.dataset;
  const date = new Date(stamp.content);
  if (!revision || !environment || !Number.isFinite(date.getTime())) return null;

  return (
    <div className="deployment" ref={panel}>
      <button type="button" ref={trigger} aria-expanded={open}
        aria-label={`Latest deployment, ${calendar.format(date)} IST`}
        onClick={() => setOpen(!open)}>
        <Clock3 size={14} aria-hidden="true" />
        <span>Deployed</span>
        <time dateTime={stamp.content}>{clock.format(date)} IST</time>
        <ChevronDown size={13} aria-hidden="true" />
      </button>
      {open && (
        <section aria-label="Deployment details">
          <strong>Latest deployment</strong>
          <time dateTime={stamp.content}>{calendar.format(date)} IST</time>
          <dl>
            <dt>Environment</dt><dd>{environment}</dd>
            <dt>Revision</dt><dd><code>{revision}</code></dd>
          </dl>
          <small>Build time on Vercel</small>
        </section>
      )}
    </div>
  );
}
