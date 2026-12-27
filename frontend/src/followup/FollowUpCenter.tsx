import { useEffect, useState } from "react";
import { readSignal } from "../caseApi";
import type { SiteId } from "../sites";
import { calendar, localDay, type Reminder, schedule } from "./schedule";
import "./followup.css";

function savedDate(row: Reminder) {
  try {
    const due = localStorage.getItem(row.key);
    if (due && /^\d{4}-\d\d-\d\d$/.test(due)) return { ...row, due };
  } catch { /* Scheduling still works in memory. */ }
  return row;
}

export function FollowUpCenter({ onSelect }: { onSelect: (site: SiteId) => void }) {
  const [open, setOpen] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [rows, setRows] = useState<Reminder[]>([]);
  const [status, setStatus] = useState("");
  const [today, setToday] = useState(() => localDay());

  useEffect(() => {
    if (!open) return;
    const reload = () => setAttempt(n => n + 1);
    const controller = new AbortController();
    const timer = window.setInterval(() => setToday(localDay()), 60000);
    window.addEventListener("demeter:decision-saved", reload);
    async function refresh() {
      try {
        setStatus("Reading latest decisions…");
        setRows([]);
        const response = await fetch("/api/cases", {
          cache: "no-store", signal: readSignal(controller.signal, attempt),
        });
        if (!response.ok) throw new Error();
        const items = schedule(await response.json()).map(savedDate);
        if (!controller.signal.aborted) {
          setToday(localDay());
          setRows(items);
          setStatus(items.length ? "" : "No monitoring or imagery requests are pending.");
        }
      } catch {
        if (!controller.signal.aborted) setStatus("Follow-ups unavailable. Refresh to retry.");
      }
    }
    void refresh();
    return () => {
      controller.abort();
      window.clearInterval(timer);
      window.removeEventListener("demeter:decision-saved", reload);
    };
  }, [open, attempt]);

  function reschedule(row: Reminder, due: string) {
    if (!/^\d{4}-\d\d-\d\d$/.test(due)) return;
    setRows(previous => previous.map(item => item.key === row.key ? { ...item, due } : item));
    try {
      localStorage.setItem(row.key, due);
      setStatus(`${row.site} rescheduled on this device.`);
    } catch { setStatus("Storage unavailable. Date changed for this view only."); }
  }

  async function notify() {
    try {
      if (!("Notification" in window) || await Notification.requestPermission() !== "granted") {
        setStatus("Notifications unavailable. Use the calendar download instead.");
        return;
      }
      const count = rows.filter(row => row.due <= today).length;
      new Notification("Demeter follow-ups", { body: `${count} reviews due or overdue.` });
    } catch { setStatus("Notification unavailable on this device."); }
  }

  return <details className="followups" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Follow-up reminders</summary>
    <p>Latest decisions only · Check imagery after 3 days and monitored sites after 7. Dates use local time.
      Changes stay on this device. Import calendar files for alerts while away and replace them if dates change.</p>
    <button type="button" onClick={() => setAttempt(n => n + 1)}>Refresh</button>
    {rows.some(row => row.due <= today) && <button type="button" onClick={notify}>Notify me now</button>}
    <p role="status">{status}</p>
    {[...rows].sort((a,b) => a.due.localeCompare(b.due)).map(row =>
      <div key={row.key}>
        <span><strong>{row.due < today ? "Overdue" : row.due === today ? "Due today" : "Upcoming"}</strong>
          <br />{row.reason}</span>
        <button type="button" onClick={() => onSelect(row.site)}>Open {row.site}</button>
        <input type="date" aria-label={`Review date for ${row.site}`} value={row.due}
          onChange={event => reschedule(row, event.target.value)} />
        <button type="button" onClick={() => reschedule(row,
          localDay(new Date((row.due > today ? row.due : today) + "T12:00:00"),1))}>Snooze 1 day</button>
        <a download={`${row.site}-review.ics`} href={`data:text/calendar;charset=utf-8,${encodeURIComponent(calendar(row))}`}>Calendar (.ics)</a>
      </div>)}
  </details>;
}
