import { Download, FileText, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { CaseRecord } from "./caseApi";
import type { Decision } from "./decisions";
import type { ReviewerFeedbackEntry } from "./reportFiles";
import { loadReport } from "./reportFiles";
import "./handover.css";

interface Props {
  record: CaseRecord;
  rows: readonly Decision[];
  disabled: boolean;
  feedback?: readonly ReviewerFeedbackEntry[];
}

function triggerDownload(record: CaseRecord, format: "html" | "json", content: string) {
  const type = format === "html" ? "text/html" : "application/json";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], { type: `${type};charset=utf-8` }));
  link.download = `Demeter-${record.case_id}-v${record.version}.${format}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

export function Handover({ record, rows, disabled, feedback = [] }: Props) {
  const [open, setOpen] = useState(false);
  const [downloading, setDownloading] = useState<"html" | "json" | null>(null);
  const [error, setError] = useState("");
  const trigger = useRef<HTMLButtonElement>(null);

  function closePreview() {
    setOpen(false);
    // WebKit may leave the previous control focused after a pointer activation.
    // The dialog's native restore target can then be unrelated to the report.
    trigger.current?.focus();
  }

  async function directDownload(format: "html" | "json") {
    setDownloading(format);
    setError("");
    try {
      const files = await loadReport(record, rows, AbortSignal.timeout(15000), feedback);
      triggerDownload(record, format, files[format]);
    } catch {
      setError("Could not verify this report. Reload the case and check its history.");
    } finally {
      setDownloading(null);
    }
  }

  return (
    <>
      <div className="report-actions">
        <button ref={trigger} type="button" disabled={disabled} className="report-trigger" onClick={() => setOpen(true)}>
          <FileText aria-hidden="true" size={17} />Preview report
        </button>
        {(["html", "json"] as const).map(format => (
          <button key={format} type="button" disabled={disabled || downloading !== null}
            className="report-download" onClick={() => void directDownload(format)}>
            <Download aria-hidden="true" size={16} />
            {downloading === format ? `Preparing ${format.toUpperCase()}…` : `Download ${format.toUpperCase()}`}
          </button>
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
      {open && createPortal(
        <Preview record={record} rows={rows} feedback={feedback} onClose={closePreview} />, document.body,
      )}
    </>
  );
}

function Preview({ record, rows, feedback = [], onClose }: Omit<Props, "disabled"> & { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [format, setFormat] = useState<"html" | "json">("html");
  const [files, setFiles] = useState<Awaited<ReturnType<typeof loadReport>> | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    dialog.current?.showModal();
    const controller = new AbortController();
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]);
    void loadReport(record, rows, signal, feedback).then(setFiles, () => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [record, rows, feedback]);

  function download() {
    if (!files) return;
    triggerDownload(record, format, files[format]);
  }

  return (
    <dialog className="handover" ref={dialog} aria-labelledby="report-title" onClose={onClose}>
      <header>
        <h2 id="report-title">Handover report</h2>
        <button type="button" aria-label="Close report" onClick={() => dialog.current?.close()}>
          <X size={20} aria-hidden="true" />
        </button>
      </header>
      {failed ? <p role="alert">Could not verify this report. Reload the case and check its history.</p>
        : !files ? <p role="status">Checking saved decisions…</p> : (
          <>
            <p>{files.local ? "Browser snapshot of saved case" : "API export"} · {record.case_id}</p>
            {format === "html" ? (
              <iframe sandbox="" title="HTML preview" srcDoc={files.html} />
            ) : (
              <pre>{files.json}</pre>
            )}
            <footer>
              <div className="format-switch" data-format={format}>
                {(["html", "json"] as const).map(value => (
                  <button key={value} type="button" aria-pressed={format === value}
                    onClick={() => setFormat(value)}>{value.toUpperCase()}</button>
                ))}
              </div>
              <button type="button" className="download" onClick={download}>
                <Download size={16} aria-hidden="true" /> Download {format.toUpperCase()}
              </button>
            </footer>
          </>
        )}
    </dialog>
  );
}
