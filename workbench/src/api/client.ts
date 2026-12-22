import type {
  CalculatorSourceResponse,
  CalculatorsResponse,
  CaseDetailResponse,
  CaseListResponse,
  HealthResponse,
  LiveRunRequestPayload,
  LiveStatusResponse,
  LiveSuggestResponse,
  OutcomeType,
  ResumeRequestPayload,
  ResumeResponse,
  RunsResponse,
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
