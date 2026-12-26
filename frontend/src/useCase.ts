import { useEffect, useState } from "react";
import { type CaseResult, fetchCase, readSignal } from "./caseApi";

const loading = { status: "loading" } as const;

export function useCase(id: string | null, attempt = 0): CaseResult | null {
  const [request, setRequest] = useState<{ id: string; result: CaseResult } | null>(null);
  useEffect(() => {
    setRequest(null);
    if (!id) return;
    const controller = new AbortController();
    void fetchCase(id, readSignal(controller.signal, attempt)).then(
      record => {
        if (!controller.signal.aborted) setRequest({ id, result: { status: "ready", record } });
      },
      () => {
        if (!controller.signal.aborted) setRequest({ id, result: { status: "unavailable" } });
      },
    );
    return () => controller.abort();
  }, [id, attempt]);

  if (!id) return null;
  return request?.id === id ? request.result : loading;
}
