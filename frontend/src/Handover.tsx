import { Download, FileText, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { CaseRecord } from "./caseApi";
import type { Decision } from "./decisions";
import { loadReport } from "./reportFiles";
import "./handover.css";

interface Props {
  record: CaseRecord;
  rows: readonly Decision[];
  disabled: boolean;
}

export function Handover({ record, rows, disabled }: Props) {
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);

  function closePreview() {
    setOpen(false);
    // WebKit may leave the previous control focused after a pointer activation.
    // The dialog's native restore target can then be unrelated to the report.
    trigger.current?.focus();
  }
  return (
    <>
      <button ref={trigger} type="button" disabled={disabled} className="report-trigger" onClick={() => setOpen(true)}>
        <FileText aria-hidden="true" size={17} />Preview report
      </button>
      {open && createPortal(
        <Preview record={record} rows={rows} onClose={closePreview} />, document.body,
      )}
    </>
  );
}

function Preview({ record, rows, onClose }: Omit<Props, "disabled"> & { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [format, setFormat] = useState<"html" | "json">("html");
  const [files, setFiles] = useState<Awaited<ReturnType<typeof loadReport>> | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    dialog.current?.showModal();
    const controller = new AbortController();
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]);
    void loadReport(record, rows, signal).then(setFiles, () => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [record, rows]);

  function download() {
    if (!files) return;
    const type = format === "html" ? "text/html" : "application/json";
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([files[format]], { type: `${type};charset=utf-8` }));
    link.download = `Demeter-${record.case_id}-v${record.version}.${format}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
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
