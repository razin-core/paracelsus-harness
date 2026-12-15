import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Edit3,
  Play,
  RefreshCw,
  Server,
} from "lucide-react";
import { fetchLiveStatus, postLiveRun, postResume } from "../api/client";
import type {
  CalculatorInfo,
  CaseDetailResponse,
  LiveBackendName,
  LivePresetName,
  LiveStatusResponse,
} from "../types/api";
import { EvidenceNoteViewer } from "./EvidenceNoteViewer";
import { VerificationPanel } from "./VerificationPanel";

interface LiveModeWorkspaceProps {
  calculators: CalculatorInfo[];
  onSwitchToReplay: () => void;
}

export function LiveModeWorkspace({
  calculators,
  onSwitchToReplay,
}: LiveModeWorkspaceProps) {
  const [status, setStatus] = useState<LiveStatusResponse | null>(null);
  const [checkingStatus, setCheckingStatus] = useState(false);

  const [calculatorId, setCalculatorId] = useState<string>("cockcroft_gault_crcl");
  const [patientNote, setPatientNote] = useState<string>("");
  const [backend, setBackend] = useState<LiveBackendName>("openai_compat");
  const [preset, setPreset] = useState<LivePresetName>("coverage");
  const [abstainOnIncomplete, setAbstainOnIncomplete] = useState<boolean>(false);
  const [endpointUrl, setEndpointUrl] = useState<string>("http://127.0.0.1:8080");
  const [modelId, setModelId] = useState<string>("unsloth/medgemma-2-E4B-it-GGUF");
  const [litertModelPath, setLitertModelPath] = useState<string>("");
  const [litertDevice, setLitertDevice] = useState<"cpu" | "gpu" | "npu">("gpu");

  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  const [liveDetail, setLiveDetail] = useState<CaseDetailResponse | null>(null);
  const [originalDetail, setOriginalDetail] = useState<CaseDetailResponse | null>(null);
  const [isOverridden, setIsOverridden] = useState(false);
  const [editingNote, setEditingNote] = useState(true);

  const [submittingResume, setSubmittingResume] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);
  const [activeField, setActiveField] = useState<string | null>(null);
  const [lockedField, setLockedField] = useState<string | null>(null);

  const calculatorBySlug = useMemo(() => {
    const map = new Map<string, CalculatorInfo>();
    for (const c of calculators) map.set(c.slug, c);
    return map;
  }, [calculators]);

  const refreshStatus = useCallback(async (ep?: string) => {
    setCheckingStatus(true);
    try {
      const resp = await fetchLiveStatus(ep);
      setStatus(resp);
      if (!ep) {
        setEndpointUrl(resp.default_endpoint_url);
      }
      const firstLitert = resp.local_models.find((m) => m.format === "litertlm");
      if (firstLitert) {
        setLitertModelPath((prev) => prev || firstLitert.path);
      }
      if (resp.sample_presets.length > 0) {
        setPatientNote((prev) => {
          if (prev.trim()) return prev;
          setCalculatorId(resp.sample_presets[0].calculator_id);
          return resp.sample_presets[0].patient_note;
        });
      }
    } catch {
      // keep existing status on transient failure
    } finally {
      setCheckingStatus(false);
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  const handleRun = useCallback(async () => {
    if (!patientNote.trim() || running) return;
    setRunning(true);
    setRunError(null);
    setResumeError(null);
    setActiveField(null);
    setLockedField(null);
    try {
      const detail = await postLiveRun({
        patient_note: patientNote,
        calculator_id: calculatorId,
        backend,
        preset,
        abstain_on_incomplete: abstainOnIncomplete,
        endpoint_url: backend === "openai_compat" ? endpointUrl : undefined,
        model_id: backend === "openai_compat" ? modelId : undefined,
        litert_model_path: backend === "litert" ? litertModelPath : undefined,
        litert_device: backend === "litert" ? litertDevice : undefined,
      });
      setLiveDetail(detail);
      setOriginalDetail(detail);
      setIsOverridden(false);
      setEditingNote(false);
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Live run failed");
    } finally {
      setRunning(false);
    }
  }, [
    patientNote,
    running,
    calculatorId,
    backend,
    preset,
    abstainOnIncomplete,
    endpointUrl,
    modelId,
    litertModelPath,
    litertDevice,
  ]);

  const handleResume = useCallback(
    async (operatorInputs: Record<string, unknown>, allowOverwriteGrounded: boolean) => {
      if (!liveDetail) return;
      setSubmittingResume(true);
      setResumeError(null);
      try {
        const res = await postResume({
          previous_output: liveDetail.output,
          operator_inputs: operatorInputs,
          allow_overwrite_grounded: allowOverwriteGrounded,
          assume_canonical_units: false,
        });
        setLiveDetail((prev) =>
          prev
            ? {
                ...prev,
                outcome: res.outcome,
                result_completeness: res.result_completeness,
                calculated_answer: res.calculated_answer,
                provisional_answer: res.provisional_answer,
                answer_bounds: res.answer_bounds,
                unmentioned_fields: res.unmentioned_fields,
                parameter_provenance: res.parameter_provenance,
                normalized_params: res.normalized_params,
                verified_spans: res.verified_spans,
                violations: res.violations,
                warnings: res.warnings,
                turns: res.turns,
                is_correct: res.is_correct,
                output: res.output,
              }
            : null
        );
        setIsOverridden(true);
      } catch (err) {
        setResumeError(err instanceof Error ? err.message : "Resume failed");
      } finally {
        setSubmittingResume(false);
      }
    },
    [liveDetail]
  );

  const handleTextareaKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      void handleRun();
    }
  };

  const litertModels = useMemo(
    () => (status?.local_models ?? []).filter((m) => m.format === "litertlm"),
    [status]
  );

  const backendUnavailable =
    (backend === "openai_compat" && status !== null && !status.llama_server_reachable) ||
    (backend === "litert" && status !== null && !status.litert_lm_available);

  return (
    <main className="workspace-grid">
      <div className="split-workbench">
        {/* Left Column (45%): Live Note Composer OR Evidence Span Viewer */}
        {!editingNote && liveDetail ? (
          <div className="live-note-viewer-wrap">
            <div className="live-viewer-bar">
              <span className="mono muted">Live Extraction Result</span>
              <div className="live-viewer-actions">
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  onClick={() => setEditingNote(true)}
                >
                  <Edit3 size={12} aria-hidden="true" />
                  <span>Edit Note</span>
                </button>
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={running}
                  onClick={() => void handleRun()}
                >
                  <Play size={12} aria-hidden="true" />
                  <span>{running ? "Running…" : "Re-run"}</span>
                </button>
              </div>
            </div>
            <EvidenceNoteViewer
              detail={liveDetail}
              activeField={activeField}
              lockedField={lockedField}
              onHoverField={setActiveField}
              onSelectField={(field) =>
                setLockedField((prev) => (prev === field ? null : field))
              }
            />
          </div>
        ) : (
          <section className="pane pane-note live-composer" aria-label="Live Extraction Input">
            <header className="pane-header">
              <div className="pane-title-group">
                <Activity size={14} aria-hidden="true" />
                <h2 className="pane-title">Live Patient Note</h2>
                <span className="pill pill-muted mono">strict_clinical</span>
              </div>
              <div className="live-status-pill-group">
                {status && (
                  <span
                    className={`pill mono ${
                      backend === "openai_compat"
                        ? status.llama_server_reachable
                          ? "pill-pass"
                          : "pill-warn"
                        : status.litert_lm_available
                          ? "pill-pass"
                          : "pill-warn"
                    }`}
                  >
                    {backend === "openai_compat" ? (
                      status.llama_server_reachable ? (
                        <>
                          <CheckCircle2 size={11} aria-hidden="true" /> llama-server ready
                        </>
                      ) : (
                        <>
                          <Server size={11} aria-hidden="true" /> server offline
                        </>
                      )
                    ) : status.litert_lm_available ? (
                      "LiteRT-LM ready"
                    ) : (
                      "LiteRT-LM not installed"
                    )}
                  </span>
                )}
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => void refreshStatus(endpointUrl)}
                  disabled={checkingStatus}
                  title="Probe local inference status"
                  aria-label="Refresh backend status"
                >
                  <RefreshCw size={13} />
                </button>
              </div>
            </header>

            <div className="live-composer-body">
              {/* Synthetic 1-click Presets */}
              {status && status.sample_presets.length > 0 && (
                <div className="live-presets-block">
                  <span className="live-field-label">Synthetic OOD presets (1-click)</span>
                  <div className="live-presets-row">
                    {status.sample_presets.map((p) => (
                      <button
                        key={p.case_id}
                        type="button"
                        className={`preset-chip mono${
                          patientNote === p.patient_note ? " is-active" : ""
                        }`}
                        onClick={() => {
                          setCalculatorId(p.calculator_id);
                          setPatientNote(p.patient_note);
                          setRunError(null);
                        }}
                      >
                        {p.case_id}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Calculator + Controls */}
              <div className="live-controls-grid">
                <label className="live-control-col">
                  <span className="live-field-label">Calculator ({calculators.length})</span>
                  <select
                    className="live-select"
                    value={calculatorId}
                    onChange={(e) => setCalculatorId(e.target.value)}
                  >
                    {calculators.map((c) => (
                      <option key={c.slug} value={c.slug}>
                        {c.display_name} ({c.slug} · {c.domain})
                      </option>
                    ))}
                  </select>
                </label>

                <div className="live-control-col">
                  <span className="live-field-label">Operating Preset</span>
                  <div className="segmented-toggle" role="group" aria-label="Operating preset">
                    <button
                      type="button"
                      className={`seg-btn${preset === "safety" ? " is-active" : ""}`}
                      onClick={() => setPreset("safety")}
                    >
                      Safety (M2, K=0)
                    </button>
                    <button
                      type="button"
                      className={`seg-btn${preset === "coverage" ? " is-active" : ""}`}
                      onClick={() => setPreset("coverage")}
                    >
                      Coverage (M3, K=2)
                    </button>
                  </div>
                </div>
              </div>

              {/* Backend Selector */}
              <div className="live-controls-grid">
                <div className="live-control-col">
                  <span className="live-field-label">Local Backend</span>
                  <div className="segmented-toggle" role="group" aria-label="Inference backend">
                    <button
                      type="button"
                      className={`seg-btn${backend === "openai_compat" ? " is-active" : ""}`}
                      onClick={() => setBackend("openai_compat")}
                    >
                      llama-server
                    </button>
                    <button
                      type="button"
                      className={`seg-btn${backend === "litert" ? " is-active" : ""}`}
                      onClick={() => setBackend("litert")}
                    >
                      LiteRT-LM
                    </button>
                  </div>
                </div>

                {backend === "openai_compat" ? (
                  <label className="live-control-col">
                    <span className="live-field-label">Local Endpoint (loopback)</span>
                    <input
                      type="url"
                      className="live-input mono"
                      value={endpointUrl}
                      onChange={(e) => setEndpointUrl(e.target.value)}
                      placeholder="http://127.0.0.1:8080"
                    />
                  </label>
                ) : (
                  <label className="live-control-col">
                    <span className="live-field-label">Device</span>
                    <select
                      className="live-select mono"
                      value={litertDevice}
                      onChange={(e) =>
                        setLitertDevice(e.target.value as "cpu" | "gpu" | "npu")
                      }
                    >
                      <option value="gpu">gpu</option>
                      <option value="cpu">cpu</option>
                      <option value="npu">npu</option>
                    </select>
                  </label>
                )}
              </div>

              {backend === "openai_compat" ? (
                <label className="live-control-col">
                  <span className="live-field-label">Model Identifier</span>
                  <input
                    type="text"
                    className="live-input mono"
                    value={modelId}
                    onChange={(e) => setModelId(e.target.value)}
                  />
                </label>
              ) : (
                <label className="live-control-col">
                  <span className="live-field-label">Local .litertlm Model Path</span>
                  {litertModels.length > 0 ? (
                    <select
                      className="live-select mono"
                      value={litertModelPath}
                      onChange={(e) => setLitertModelPath(e.target.value)}
                    >
                      {litertModels.map((m) => (
                        <option key={m.path} value={m.path}>
                          {m.filename} ({m.size_mb} MB)
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="text"
                      className="live-input mono"
                      value={litertModelPath}
                      onChange={(e) => setLitertModelPath(e.target.value)}
                      placeholder="~/.cache/paracelsus/models/medgemma-2-e4b-it.litertlm"
                    />
                  )}
                </label>
              )}

              {/* Non-aggressive Offline Guidance */}
              {backendUnavailable && (
                <div className="live-offline-notice" role="status">
                  <AlertCircle size={14} aria-hidden="true" />
                  <div className="live-offline-text">
                    {backend === "openai_compat" ? (
                      <>
                        <span>
                          No local <code>llama-server</code> detected at{" "}
                          <code className="mono">{endpointUrl}</code>. Start one with{" "}
                          <code className="mono">
                            llama-server -m model.gguf --port 8080
                          </code>{" "}
                          or inspect saved traces offline.
                        </span>
                      </>
                    ) : (
                      <span>
                        Optional <code>litert-lm</code> extra is not installed. Run{" "}
                        <code className="mono">uv sync --extra litert</code> or switch to
                        Replay Mode.
                      </span>
                    )}
                    <button
                      type="button"
                      className="btn-link"
                      onClick={onSwitchToReplay}
                    >
                      Switch to Replay Mode →
                    </button>
                  </div>
                </div>
              )}

              {/* Note Textarea */}
              <label className="live-textarea-wrap">
                <div className="live-textarea-header">
                  <span className="live-field-label">Clinical Note (synthetic / de-identified)</span>
                  <span className="mono muted">Cmd+Enter to run</span>
                </div>
                <textarea
                  className="live-textarea"
                  value={patientNote}
                  onChange={(e) => setPatientNote(e.target.value)}
                  onKeyDown={handleTextareaKeyDown}
                  placeholder="Paste a synthetic or de-identified clinical note..."
                  rows={9}
                />
              </label>

              {runError && (
                <div className="inline-error" role="alert">
                  {runError}
                </div>
              )}

              <div className="live-footer-actions">
                <label className="live-checkbox-label">
                  <input
                    type="checkbox"
                    checked={abstainOnIncomplete}
                    onChange={(e) => setAbstainOnIncomplete(e.target.checked)}
                  />
                  <span>
                    <code>--abstain-on-incomplete</code> (route PARTIAL → ABSTAIN)
                  </span>
                </label>

                <div className="live-submit-group">
                  {liveDetail && (
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => setEditingNote(false)}
                    >
                      Back to Spans
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={running || !patientNote.trim()}
                    onClick={() => void handleRun()}
                  >
                    <Play size={13} aria-hidden="true" />
                    <span>{running ? "Running Gates 1–3…" : "Run Verification"}</span>
                  </button>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* Right Column (55%): Identical VerificationPanel with 0ms override + PARTIAL Resume */}
        {liveDetail ? (
          <VerificationPanel
            detail={liveDetail}
            calculator={calculatorBySlug.get(liveDetail.calculator_id)}
            activeField={activeField}
            lockedField={lockedField}
            isOverridden={isOverridden}
            submittingResume={submittingResume}
            resumeError={resumeError}
            onHoverField={setActiveField}
            onSelectField={(field) =>
              setLockedField((prev) => (prev === field ? null : field))
            }
            onResume={handleResume}
            onResetReplay={() => {
              if (originalDetail) {
                setLiveDetail(originalDetail);
                setIsOverridden(false);
                setResumeError(null);
              }
            }}
          />
        ) : (
          <section className="pane pane-verify">
            <div className="empty-state">
              <p className="empty-title">Live Verification Ready</p>
              <p className="muted" style={{ maxWidth: 420, textAlign: "center" }}>
                Select a calculator and synthetic note on the left, then click{" "}
                <strong>Run Verification</strong> (or press <kbd className="kbd-hint">Cmd+Enter</kbd>)
                to run Gates 1–3 locally. Results support instant 0ms operator overrides and
                interactive <code>PARTIAL</code> completion.
              </p>
            </div>
          </section>
        )}
      </div>
    </main>
  );
}
