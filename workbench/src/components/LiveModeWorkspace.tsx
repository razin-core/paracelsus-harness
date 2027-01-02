import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  BookmarkPlus,
  CheckCircle2,
  Code2,
  Cpu,
  Edit3,
  History,
  Play,
  RefreshCw,
  Server,
  Trash2,
} from "lucide-react";
import {
  fetchLiveStatus,
  postLiveRun,
  postLiveSuggest,
  postResume,
  postSaveLiveSession,
} from "../api/client";
import { useI18n } from "../i18n";
import type {
  CalculatorInfo,
  CaseDetailResponse,
  LiveBackendName,
  LivePresetName,
  LiveStatusResponse,
  LiveSuggestionItem,
} from "../types/api";
import { CalculatorPicker } from "./CalculatorPicker";
import { EvidenceNoteViewer } from "./EvidenceNoteViewer";
import { FormulaGatesModal } from "./FormulaGatesModal";
import { VerificationPanel } from "./VerificationPanel";

const LIVE_PREFS_KEY = "paracelsus_live_prefs_v1";
const LIVE_HISTORY_KEY = "paracelsus_live_history_v1";
const MAX_SESSION_HISTORY = 10;

interface LivePrefs {
  backend?: LiveBackendName;
  litertDevice?: "cpu" | "gpu" | "npu";
  preset?: LivePresetName;
  endpointUrl?: string;
  modelId?: string;
  litertModelPath?: string;
}

function readLivePrefs(): LivePrefs | null {
  try {
    const raw = window.localStorage.getItem(LIVE_PREFS_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as LivePrefs;
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

function writeLivePrefs(prefs: LivePrefs): void {
  try {
    window.localStorage.setItem(LIVE_PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage errors
  }
}

function readSessionHistory(): CaseDetailResponse[] {
  try {
    const raw = window.sessionStorage.getItem(LIVE_HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as CaseDetailResponse[]) : [];
  } catch {
    return [];
  }
}

function writeSessionHistory(items: CaseDetailResponse[]): void {
  try {
    window.sessionStorage.setItem(
      LIVE_HISTORY_KEY,
      JSON.stringify(items.slice(0, MAX_SESSION_HISTORY))
    );
  } catch {
    // ignore storage errors
  }
}

interface LiveModeWorkspaceProps {
  calculators: CalculatorInfo[];
  onSwitchToReplay: () => void;
  onLiveSessionSaved?: () => void;
}

export function LiveModeWorkspace({
  calculators,
  onSwitchToReplay,
  onLiveSessionSaved,
}: LiveModeWorkspaceProps) {
  const { t, calcName } = useI18n();
  const initialPrefsRef = useRef<LivePrefs | null>(readLivePrefs());
  const hasSavedPrefsRef = useRef<boolean>(initialPrefsRef.current !== null);

  const [status, setStatus] = useState<LiveStatusResponse | null>(null);
  const [checkingStatus, setCheckingStatus] = useState(false);

  const [calculatorId, setCalculatorId] = useState<string>("cockcroft_gault_crcl");
  const [patientNote, setPatientNote] = useState<string>("");
  const [backend, setBackend] = useState<LiveBackendName>(
    initialPrefsRef.current?.backend ?? "openai_compat"
  );
  const [preset, setPreset] = useState<LivePresetName>(
    initialPrefsRef.current?.preset ?? "coverage"
  );
  const [abstainOnIncomplete, setAbstainOnIncomplete] = useState<boolean>(false);
  const [endpointUrl, setEndpointUrl] = useState<string>(
    initialPrefsRef.current?.endpointUrl ?? "http://127.0.0.1:8080"
  );
  const [modelId, setModelId] = useState<string>(
    initialPrefsRef.current?.modelId ?? "unsloth/medgemma-2-E4B-it-GGUF"
  );
  const [litertModelPath, setLitertModelPath] = useState<string>(
    initialPrefsRef.current?.litertModelPath ?? ""
  );
  const [litertDevice, setLitertDevice] = useState<"cpu" | "gpu" | "npu">(
    initialPrefsRef.current?.litertDevice ?? "cpu"
  );

  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [savingToReplay, setSavingToReplay] = useState(false);
  const [savedCaseIds, setSavedCaseIds] = useState<Set<string>>(() => new Set());
  const [sessionHistory, setSessionHistory] = useState<CaseDetailResponse[]>(readSessionHistory);

  const [liveDetail, setLiveDetail] = useState<CaseDetailResponse | null>(null);
  const [originalDetail, setOriginalDetail] = useState<CaseDetailResponse | null>(null);
  const [isOverridden, setIsOverridden] = useState(false);
  const [editingNote, setEditingNote] = useState(true);
  const [formulaModalOpen, setFormulaModalOpen] = useState(false);

  const [submittingResume, setSubmittingResume] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);
  const [activeFields, setActiveFields] = useState<string[]>([]);
  const [lockedFields, setLockedFields] = useState<string[]>([]);
  const [suggestions, setSuggestions] = useState<LiveSuggestionItem[]>([]);
  const [autoSelectedCalc, setAutoSelectedCalc] = useState(false);

  const presetInitializedRef = useRef(false);
  const smartDefaultAppliedRef = useRef(false);
  const manualCalcSelectedRef = useRef(false);
  const pendingPasteAutoSelectRef = useRef(false);

  const toggleLockedFields = useCallback((fields: string[]) => {
    setLockedFields((prev) =>
      prev.length === fields.length && prev.every((f, idx) => f === fields[idx]) ? [] : fields
    );
  }, []);

  const calculatorBySlug = useMemo(() => {
    const map = new Map<string, CalculatorInfo>();
    for (const c of calculators) map.set(c.slug, c);
    return map;
  }, [calculators]);

  // Persist backend settings to localStorage whenever changed
  useEffect(() => {
    writeLivePrefs({
      backend,
      litertDevice,
      preset,
      endpointUrl,
      modelId,
      litertModelPath,
    });
  }, [backend, litertDevice, preset, endpointUrl, modelId, litertModelPath]);

  const refreshStatus = useCallback(async (ep?: string) => {
    setCheckingStatus(true);
    try {
      const resp = await fetchLiveStatus(ep);
      setStatus(resp);
      if (!ep && !hasSavedPrefsRef.current) {
        setEndpointUrl(resp.default_endpoint_url);
      }
      // Smart default on first run: if no saved prefs, llama-server offline & LiteRT available -> litert + cpu
      if (
        !smartDefaultAppliedRef.current &&
        !hasSavedPrefsRef.current &&
        !resp.llama_server_reachable &&
        resp.litert_lm_available
      ) {
        smartDefaultAppliedRef.current = true;
        setBackend("litert");
        setLitertDevice("cpu");
      }
      const firstLitert = resp.local_models.find((m) => m.format === "litertlm");
      if (firstLitert) {
        setLitertModelPath((prev) => prev || firstLitert.path);
      }
      if (!presetInitializedRef.current && resp.sample_presets.length > 0) {
        presetInitializedRef.current = true;
        setCalculatorId(resp.sample_presets[0].calculator_id);
        setPatientNote(resp.sample_presets[0].patient_note);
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

  // Debounced deterministic Auto-Suggest (280ms, 0 LLM calls)
  useEffect(() => {
    const trimmed = patientNote.trim();
    if (!trimmed) {
      setSuggestions([]);
      pendingPasteAutoSelectRef.current = false;
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      postLiveSuggest(patientNote, controller.signal)
        .then((resp) => {
          setSuggestions(resp.suggestions);
          if (
            pendingPasteAutoSelectRef.current &&
            !manualCalcSelectedRef.current &&
            resp.auto_select_id
          ) {
            setCalculatorId(resp.auto_select_id);
            setAutoSelectedCalc(true);
          }
          pendingPasteAutoSelectRef.current = false;
        })
        .catch(() => {
          // ignore aborted or transient suggest errors
        });
    }, 280);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [patientNote]);

  const handleRun = useCallback(async () => {
    if (!patientNote.trim() || running) return;
    setRunning(true);
    setRunError(null);
    setResumeError(null);
    setActiveFields([]);
    setLockedFields([]);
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
      setSessionHistory((prev) => {
        const next = [detail, ...prev.filter((item) => item.case_id !== detail.case_id)].slice(
          0,
          MAX_SESSION_HISTORY
        );
        writeSessionHistory(next);
        return next;
      });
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

  const handleSaveToReplay = useCallback(async () => {
    if (!liveDetail || savingToReplay) return;
    setSavingToReplay(true);
    setRunError(null);
    try {
      await postSaveLiveSession(liveDetail.case_id, liveDetail.patient_note, liveDetail.output);
      setSavedCaseIds((prev) => new Set(prev).add(liveDetail.case_id));
      onLiveSessionSaved?.();
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Failed to save session");
    } finally {
      setSavingToReplay(false);
    }
  }, [liveDetail, savingToReplay, onLiveSessionSaved]);

  const handleClearHistory = () => {
    setSessionHistory([]);
    writeSessionHistory([]);
  };

  const handleResume = useCallback(
    async (
      operatorInputs: Record<string, unknown>,
      allowOverwriteGrounded: boolean
    ): Promise<boolean> => {
      if (!liveDetail) return false;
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
                decision_sensitive_fields: res.decision_sensitive_fields,
                parameter_provenance: res.parameter_provenance,
                effective_criterion_status: res.effective_criterion_status,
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
        return true;
      } catch (err) {
        setResumeError(err instanceof Error ? err.message : "Resume failed");
        return false;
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

  const isCurrentSaved = liveDetail !== null && savedCaseIds.has(liveDetail.case_id);

  return (
    <main className="workspace-grid">
      <div className="split-workbench">
        {/* Left Column (45%): Live Note Composer OR Evidence Span Viewer */}
        {!editingNote && liveDetail ? (
          <div className="live-note-viewer-wrap">
            <div className="live-viewer-bar">
              <span className="mono muted">{t("liveResultBanner")}</span>
              <div className="live-viewer-actions">
                <button
                  type="button"
                  className={`btn btn-xs ${isCurrentSaved ? "btn-saved" : "btn-ghost"}`}
                  disabled={savingToReplay || isCurrentSaved}
                  onClick={() => void handleSaveToReplay()}
                >
                  <BookmarkPlus size={12} aria-hidden="true" />
                  <span>{isCurrentSaved ? t("liveSavedBadge") : t("liveSaveToReplay")}</span>
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  onClick={() => setEditingNote(true)}
                >
                  <Edit3 size={12} aria-hidden="true" />
                  <span>{t("liveEditNote")}</span>
                </button>
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={running}
                  onClick={() => void handleRun()}
                >
                  <Play size={12} aria-hidden="true" />
                  <span>{running ? t("liveRunning") : t("liveRerun")}</span>
                </button>
              </div>
            </div>
            <EvidenceNoteViewer
              detail={liveDetail}
              calculator={calculatorBySlug.get(liveDetail.calculator_id)}
              activeFields={activeFields}
              lockedFields={lockedFields}
              onHoverFields={setActiveFields}
              onSelectFields={toggleLockedFields}
            />
          </div>
        ) : (
          <section className="pane pane-note live-composer" aria-label={t("liveNoteTitle")}>
            <header className="pane-header pane-header-wrap">
              <div className="pane-title-group">
                <Activity size={14} aria-hidden="true" />
                <h2 className="pane-title">{t("liveNoteTitle")}</h2>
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
                          <CheckCircle2 size={11} aria-hidden="true" /> {t("liveServerReady")}
                        </>
                      ) : (
                        <>
                          <Server size={11} aria-hidden="true" /> {t("liveServerOffline")}
                        </>
                      )
                    ) : status.litert_lm_available ? (
                      t("liveLitertReady")
                    ) : (
                      t("liveLitertMissing")
                    )}
                  </span>
                )}
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => void refreshStatus(endpointUrl)}
                  disabled={checkingStatus}
                  title="Refresh"
                  aria-label="Refresh backend status"
                >
                  <RefreshCw size={13} />
                </button>
              </div>
            </header>

            <div className="live-composer-body">
              {status && status.sample_presets.length > 0 && (
                <div className="live-presets-block">
                  <span className="live-field-label">{t("livePresetsLabel")}</span>
                  <div className="live-presets-row">
                    {status.sample_presets.map((p) => (
                      <button
                        key={p.case_id}
                        type="button"
                        className={`preset-chip mono${
                          patientNote === p.patient_note ? " is-active" : ""
                        }`}
                        onClick={() => {
                          manualCalcSelectedRef.current = true;
                          setAutoSelectedCalc(false);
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

              <div className="live-controls-grid">
                <div className="live-control-col">
                  <span className="live-field-label live-label-row">
                    <span>
                      {t("liveCalculatorLabel")} ({calculators.length})
                    </span>
                    <span className="live-label-actions">
                      {autoSelectedCalc && (
                        <span className="pill pill-indigo mono">{t("liveAutoBadge")}</span>
                      )}
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => setFormulaModalOpen(true)}
                      >
                        <Code2 size={12} aria-hidden="true" />
                        <span>{t("viewFormulaGatesBtn")}</span>
                      </button>
                    </span>
                  </span>
                  <CalculatorPicker
                    calculators={calculators}
                    value={calculatorId}
                    onChange={(slug) => {
                      manualCalcSelectedRef.current = true;
                      setAutoSelectedCalc(false);
                      setCalculatorId(slug);
                    }}
                  />
                </div>

                <div className="live-control-col">
                  <span className="live-field-label">{t("liveOperatingPresetLabel")}</span>
                  <div
                    className="segmented-toggle"
                    role="group"
                    aria-label={t("liveOperatingPresetLabel")}
                  >
                    <button
                      type="button"
                      className={`seg-btn${preset === "safety" ? " is-active" : ""}`}
                      onClick={() => setPreset("safety")}
                    >
                      {t("livePresetSafety")}
                    </button>
                    <button
                      type="button"
                      className={`seg-btn${preset === "coverage" ? " is-active" : ""}`}
                      onClick={() => setPreset("coverage")}
                    >
                      {t("livePresetCoverage")}
                    </button>
                  </div>
                </div>
              </div>

              <div className="live-controls-grid">
                <div className="live-control-col">
                  <span className="live-field-label">{t("liveBackendLabel")}</span>
                  <div className="segmented-toggle" role="group" aria-label={t("liveBackendLabel")}>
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
                    <span className="live-field-label">{t("liveEndpointLabel")}</span>
                    <input
                      type="url"
                      className="live-input mono"
                      value={endpointUrl}
                      onChange={(e) => setEndpointUrl(e.target.value)}
                      placeholder="http://127.0.0.1:8080"
                    />
                  </label>
                ) : (
                  <div className="live-control-col">
                    <span className="live-field-label">{t("liveDeviceLabel")}</span>
                    <div
                      className="segmented-toggle segmented-toggle-3"
                      role="group"
                      aria-label={t("liveDeviceLabel")}
                    >
                      {(["cpu", "gpu", "npu"] as const).map((dev) => (
                        <button
                          key={dev}
                          type="button"
                          className={`seg-btn mono${litertDevice === dev ? " is-active" : ""}`}
                          onClick={() => setLitertDevice(dev)}
                        >
                          {dev.toUpperCase()}
                        </button>
                      ))}
                    </div>
                    <span className="live-field-hint">{t("liveDeviceHint")}</span>
                  </div>
                )}
              </div>

              {backend === "openai_compat" ? (
                <label className="live-control-col">
                  <span className="live-field-label">{t("liveModelIdLabel")}</span>
                  <input
                    type="text"
                    className="live-input mono"
                    value={modelId}
                    onChange={(e) => setModelId(e.target.value)}
                  />
                </label>
              ) : (
                <div className="live-control-col">
                  <span className="live-field-label">{t("liveLitertPathLabel")}</span>
                  {litertModels.length === 1 ? (
                    <div className="litert-model-pill mono">
                      <Cpu size={13} aria-hidden="true" />
                      <span className="litert-model-name">{litertModels[0].filename}</span>
                      <span className="muted">{litertModels[0].size_mb} MB</span>
                    </div>
                  ) : litertModels.length > 1 ? (
                    <div className="litert-model-list" role="radiogroup" aria-label={t("liveLitertPathLabel")}>
                      {litertModels.map((m) => (
                        <button
                          key={m.path}
                          type="button"
                          role="radio"
                          aria-checked={litertModelPath === m.path}
                          className={`litert-model-option mono${litertModelPath === m.path ? " is-active" : ""}`}
                          onClick={() => setLitertModelPath(m.path)}
                        >
                          <span className="litert-model-name">{m.filename}</span>
                          <span className="muted">{m.size_mb} MB</span>
                        </button>
                      ))}
                    </div>
                  ) : (
                    <input
                      type="text"
                      className="live-input mono"
                      value={litertModelPath}
                      onChange={(e) => setLitertModelPath(e.target.value)}
                      placeholder="~/.cache/paracelsus/models/medgemma-2-e4b-it.litertlm"
                    />
                  )}
                </div>
              )}

              {backendUnavailable && (
                <div className="live-offline-notice" role="status">
                  <AlertCircle size={14} aria-hidden="true" />
                  <div className="live-offline-text">
                    {backend === "openai_compat" ? (
                      <span>
                        {t("liveOfflineLlamaLead")}{" "}
                        <code className="mono">{endpointUrl}</code>.{" "}
                        {t("liveOfflineLlamaCmd")}{" "}
                        <code className="mono">llama-server -m model.gguf --port 8080</code>{" "}
                        {t("liveOfflineLlamaTail")}
                      </span>
                    ) : (
                      <span>
                        {t("liveOfflineLitert")}{" "}
                        <code className="mono">uv sync --extra litert</code>{" "}
                        {t("liveOfflineLitertTail")}
                      </span>
                    )}
                    <button type="button" className="btn-link" onClick={onSwitchToReplay}>
                      {t("liveSwitchReplay")}
                    </button>
                  </div>
                </div>
              )}

              <label className="live-textarea-wrap">
                <div className="live-textarea-header">
                  <span className="live-field-label">{t("liveNoteLabel")}</span>
                  <span className="mono muted">{t("liveCmdEnter")}</span>
                </div>
                <textarea
                  id="live-clinical-note"
                  name="clinical_note"
                  className="live-textarea"
                  value={patientNote}
                  onChange={(e) => setPatientNote(e.target.value)}
                  onPaste={() => {
                    pendingPasteAutoSelectRef.current = true;
                  }}
                  onKeyDown={handleTextareaKeyDown}
                  placeholder={t("liveTextareaPlaceholder")}
                  rows={8}
                />
              </label>

              {suggestions.length > 0 && (
                <div className="live-suggest-bar" aria-label={t("liveSuggestedLabel")}>
                  <span className="live-field-label">{t("liveSuggestedLabel")}:</span>
                  <div className="live-suggest-chips">
                    {suggestions.map((s) => {
                      const isCurrent = calculatorId === s.calculator_id;
                      return (
                        <button
                          key={s.calculator_id}
                          type="button"
                          className={`suggest-chip${s.all_required_matched ? " is-complete" : ""}${isCurrent ? " is-active" : ""}`}
                          title={`${s.calculator_id}: ${s.matched_fields.join(", ")}`}
                          onClick={() => {
                            manualCalcSelectedRef.current = true;
                            setAutoSelectedCalc(false);
                            setCalculatorId(s.calculator_id);
                          }}
                        >
                          <span>{calcName(s.calculator_id, s.display_name)}</span>
                          <span className="mono suggest-score">
                            {s.matched_count}/{s.total_required}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {sessionHistory.length > 0 && (
                <div className="live-history-bar">
                  <div className="live-history-head">
                    <span className="live-field-label live-history-label">
                      <History size={11} aria-hidden="true" /> {t("liveHistoryTitle")} (
                      {sessionHistory.length})
                    </span>
                    <button
                      type="button"
                      className="btn-link"
                      onClick={handleClearHistory}
                    >
                      <Trash2 size={11} aria-hidden="true" /> {t("liveHistoryClear")}
                    </button>
                  </div>
                  <div className="live-presets-row">
                    {sessionHistory.map((item) => (
                      <button
                        key={item.case_id}
                        type="button"
                        className={`preset-chip mono${liveDetail?.case_id === item.case_id ? " is-active" : ""}`}
                        onClick={() => {
                          setLiveDetail(item);
                          setOriginalDetail(item);
                          setPatientNote(item.patient_note);
                          setCalculatorId(item.calculator_id);
                          setIsOverridden(false);
                          setEditingNote(false);
                        }}
                      >
                        {item.calculator_id} · {item.outcome}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {runError && (
                <div className="inline-error" role="alert">
                  {runError}
                </div>
              )}

              <div className="live-footer-actions">
                <label className="live-checkbox-label">
                  <input
                    id="live-abstain-incomplete"
                    name="abstain_on_incomplete"
                    type="checkbox"
                    checked={abstainOnIncomplete}
                    onChange={(e) => setAbstainOnIncomplete(e.target.checked)}
                  />
                  <span>
                    <code>--abstain-on-incomplete</code> {t("liveAbstainLabel")}
                  </span>
                </label>

                <div className="live-submit-group">
                  {liveDetail && (
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => setEditingNote(false)}
                    >
                      {t("liveBackToSpans")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={running || !patientNote.trim()}
                    onClick={() => void handleRun()}
                  >
                    <Play size={13} aria-hidden="true" />
                    <span>{running ? t("liveRunBusy") : t("liveRunBtn")}</span>
                  </button>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* Right Column (55%) */}
        {liveDetail ? (
          <VerificationPanel
            detail={liveDetail}
            calculator={calculatorBySlug.get(liveDetail.calculator_id)}
            activeFields={activeFields}
            lockedFields={lockedFields}
            isOverridden={isOverridden}
            onRerun={() => void handleRun()}
            submittingResume={submittingResume}
            resumeError={resumeError}
            onHoverFields={setActiveFields}
            onSelectFields={toggleLockedFields}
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
              <p className="empty-title">{t("liveEmptyTitle")}</p>
              <p className="muted" style={{ maxWidth: 420, textAlign: "center" }}>
                {t("liveEmptyBody")}
              </p>
            </div>
          </section>
        )}
      </div>
      <FormulaGatesModal
        open={formulaModalOpen}
        slug={calculatorId}
        detail={liveDetail?.calculator_id === calculatorId ? liveDetail : null}
        onClose={() => setFormulaModalOpen(false)}
      />
    </main>
  );
}
