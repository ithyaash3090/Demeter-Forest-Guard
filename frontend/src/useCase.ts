import { useEffect, useState } from "react";
import { type CaseResult, fetchCase } from "./caseApi";

const loading = { status: "loading" } as const;

export function useCase(id: string | null): CaseResult | null {
  const [request, setRequest] = useState<{ id: string; result: CaseResult } | null>(null);
  useEffect(() => {
    setRequest(null);
    if (!id) return;
    const controller = new AbortController();
    void fetchCase(id, controller.signal).then(
      record => {
        if (!controller.signal.aborted) setRequest({ id, result: { status: "ready", record } });
      },
      () => {
        if (!controller.signal.aborted) setRequest({ id, result: { status: "unavailable" } });
      },
    );
    return () => controller.abort();
  }, [id]);

  if (!id) return null;
  return request?.id === id ? request.result : loading;
}
