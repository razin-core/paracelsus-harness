import type {
  BundleResumeRequestPayload,
  BundleResumeResponse,
  BundlesCatalogResponse,
  BundleStreamRequestPayload,
  CalculatorSourceResponse,
  CalculatorsResponse,
  CaseDetailResponse,
  CaseListResponse,
  CommentaryRequestPayload,
  ExportSummaryRequestPayload,
  ExportSummaryResponse,
  HealthResponse,
  LiveRunRequestPayload,
  LiveStatusResponse,
  LiveSuggestResponse,
  OutcomeType,
  ResumeRequestPayload,
  ResumeResponse,
  RunsResponse,
  TurnProgressEvent,
} from "../types/api";

async function parseJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = (await resp.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return parseJson<HealthResponse>(await fetch("/api/health"));
}

export async function fetchCalculators(): Promise<CalculatorsResponse> {
  return parseJson<CalculatorsResponse>(await fetch("/api/calculators"));
}

export async function fetchCalculatorSource(
  slug: string
): Promise<CalculatorSourceResponse> {
  return parseJson<CalculatorSourceResponse>(
    await fetch(`/api/calculators/${encodeURIComponent(slug)}/source`)
  );
}

export async function fetchRuns(): Promise<RunsResponse> {
  return parseJson<RunsResponse>(await fetch("/api/runs"));
}

export interface CaseFilterParams {
  outcome?: OutcomeType | null;
  calculator_id?: string | null;
  mode?: string | null;
  only_errors?: boolean;
  only_repaired?: boolean;
  only_warnings?: boolean;
  search?: string;
}

export async function fetchRunCases(
  runId: string,
  filters: CaseFilterParams = {}
): Promise<CaseListResponse> {
  const params = new URLSearchParams();
  if (filters.outcome) params.set("outcome", filters.outcome);
  if (filters.calculator_id) params.set("calculator_id", filters.calculator_id);
  if (filters.mode) params.set("mode", filters.mode);
  if (filters.only_errors) params.set("only_errors", "true");
  if (filters.only_repaired) params.set("only_repaired", "true");
  if (filters.only_warnings) params.set("only_warnings", "true");
  if (filters.search && filters.search.trim()) params.set("search", filters.search.trim());
  const qs = params.toString();
  const url = `/api/runs/${encodeURIComponent(runId)}/cases${qs ? `?${qs}` : ""}`;
  return parseJson<CaseListResponse>(await fetch(url));
}

export async function fetchCaseDetail(
  runId: string,
  caseId: string
): Promise<CaseDetailResponse> {
  const url = `/api/runs/${encodeURIComponent(runId)}/cases/${encodeURIComponent(caseId)}`;
  return parseJson<CaseDetailResponse>(await fetch(url));
}

export async function postResume(payload: ResumeRequestPayload): Promise<ResumeResponse> {
  return parseJson<ResumeResponse>(
    await fetch("/api/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function fetchLiveStatus(endpointUrl?: string): Promise<LiveStatusResponse> {
  const qs = endpointUrl ? `?endpoint_url=${encodeURIComponent(endpointUrl)}` : "";
  return parseJson<LiveStatusResponse>(await fetch(`/api/live/status${qs}`));
}

export async function postLiveRun(
  payload: LiveRunRequestPayload
): Promise<CaseDetailResponse> {
  return parseJson<CaseDetailResponse>(
    await fetch("/api/live/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function postLiveSuggest(
  patientNote: string,
  signal?: AbortSignal
): Promise<LiveSuggestResponse> {
  return parseJson<LiveSuggestResponse>(
    await fetch("/api/live/suggest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ patient_note: patientNote }),
      signal,
    })
  );
}

export async function postSaveLiveSession(
  caseId: string,
  patientNote: string,
  output: Record<string, unknown>
): Promise<CaseDetailResponse> {
  return parseJson<CaseDetailResponse>(
    await fetch("/api/runs/live_sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        case_id: caseId,
        patient_note: patientNote,
        output,
      }),
    })
  );
}

export async function deleteLiveSession(
  caseId: string
): Promise<{ deleted: boolean; run_id: string; case_id: string }> {
  return parseJson<{ deleted: boolean; run_id: string; case_id: string }>(
    await fetch(`/api/runs/live_sessions/${encodeURIComponent(caseId)}`, {
      method: "DELETE",
    })
  );
}

export async function fetchBundlesCatalog(): Promise<BundlesCatalogResponse> {
  return parseJson<BundlesCatalogResponse>(await fetch("/api/bundles"));
}

export async function postBundleResume(
  payload: BundleResumeRequestPayload
): Promise<BundleResumeResponse> {
  return parseJson<BundleResumeResponse>(
    await fetch("/api/bundle/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function postExportSummary(
  payload: ExportSummaryRequestPayload
): Promise<ExportSummaryResponse> {
  return parseJson<ExportSummaryResponse>(
    await fetch("/api/export/summary", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export interface SseEvent {
  event: string;
  data: Record<string, unknown>;
}

async function consumeSsePost(
  url: string,
  payload: unknown,
  onEvent: (ev: SseEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    let errorCode: string | undefined;
    try {
      const body = (await resp.json()) as { detail?: unknown; code?: unknown };
      if (typeof body.code === "string") {
        errorCode = body.code;
      }
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (body.detail) {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-json error
    }
    const err = new Error(detail) as Error & { status?: number; code?: string };
    err.status = resp.status;
    err.code = errorCode;
    throw err;
  }
  if (!resp.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const flushBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith(":")) {
        // Standard SSE comment / keepalive frame (e.g. ": keepalive") — ignore cleanly.
        continue;
      }
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    try {
      const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
      onEvent({ event: eventName, data: parsed });
    } catch {
      // skip malformed SSE chunk
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx = buffer.indexOf("\n\n");
    while (idx !== -1) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      flushBlock(block);
      idx = buffer.indexOf("\n\n");
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) {
    flushBlock(buffer);
  }
}

export interface StreamLiveBundleOptions {
  onTurnProgress?: (ev: TurnProgressEvent) => void;
}

export async function streamLiveBundle(
  payload: BundleStreamRequestPayload,
  onEvent: (ev: SseEvent) => void,
  signal?: AbortSignal,
  options?: StreamLiveBundleOptions
): Promise<void> {
  await consumeSsePost(
    "/api/live/bundle/stream",
    payload,
    (ev) => {
      if (ev.event === "turn_progress" && options?.onTurnProgress) {
        const d = ev.data;
        const phase = d.phase;
        if (
          typeof d.calculator_id === "string" &&
          typeof d.turn_index === "number" &&
          typeof d.max_turns === "number" &&
          (phase === "extracting" || phase === "repairing" || phase === "repair_queued")
        ) {
          options.onTurnProgress({
            calculator_id: d.calculator_id,
            turn_index: d.turn_index,
            max_turns: d.max_turns,
            phase,
            violations_count: typeof d.violations_count === "number" ? d.violations_count : 0,
          });
        }
      }
      onEvent(ev);
    },
    signal
  );
}

export async function streamLiveCommentary(
  payload: CommentaryRequestPayload,
  onEvent: (ev: SseEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  await consumeSsePost("/api/live/chat/commentary", payload, onEvent, signal);
}
