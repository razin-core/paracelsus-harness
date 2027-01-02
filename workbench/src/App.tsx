import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Command,
  FileText,
  Filter,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Trash2,
} from "lucide-react";
import {
  deleteLiveSession,
  fetchCalculators,
  fetchCaseDetail,
  fetchHealth,
  fetchLiveStatus,
  fetchRunCases,
  fetchRuns,
  postResume,
} from "./api/client";
import { BrandLogo } from "./components/BrandLogo";
import {
  ChatBundleWorkspace,
  type WorkspaceExportContext,
} from "./components/ChatBundleWorkspace";
import { ClinicianModal } from "./components/ClinicianModal";
import { CommandPalette, formatRunShortLabel } from "./components/CommandPalette";
import { EvidenceNoteViewer } from "./components/EvidenceNoteViewer";
import { ExportSummaryModal } from "./components/ExportSummaryModal";
import {
  SettingsPopover,
  type EngineSettingsState,
} from "./components/SettingsPopover";
import { VerificationPanel } from "./components/VerificationPanel";
import { LOCALES, useI18n } from "./i18n";
import {
  loadPersistedSettings,
  loadPersistedWorkspace,
  savePersistedActiveTab,
  savePersistedSettings,
} from "./utils/storage";
import type {
  CalculatorInfo,
  CaseDetailResponse,
  CaseListItem,
  HealthResponse,
  LiveSamplePreset,
  LocalModelInfo,
  OutcomeType,
  RunSummary,
} from "./types/api";

export default function App() {
  const { locale, setLocale, t } = useI18n();
  const initialPersistedSettings = useMemo(() => loadPersistedSettings(), []);
  const initialPersistedWorkspace = useMemo(() => loadPersistedWorkspace(), []);
  const hasPersistedSettingsRef = useRef<boolean>(initialPersistedSettings !== null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [appMode, setAppMode] = useState<"workspace" | "audit">(
    initialPersistedWorkspace?.activeTab ?? "workspace"
  );
  const [exportOpen, setExportOpen] = useState(false);
  const [calculators, setCalculators] = useState<CalculatorInfo[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [activeRunId, setActiveRunId] = useState<string>("");

  // Shared Model/Engine Settings (top-bar popover, persisted to localStorage)
  const [engineSettings, setEngineSettings] = useState<EngineSettingsState>(() => ({
    backend: initialPersistedSettings?.backend ?? "openai_compat",
    endpointUrl: initialPersistedSettings?.endpointUrl ?? "http://127.0.0.1:8080",
    modelId: initialPersistedSettings?.modelId ?? "",
    backendProfile: initialPersistedSettings?.backendProfile ?? "auto",
    litertModelPath: initialPersistedSettings?.litertModelPath ?? "",
    litertDevice: initialPersistedSettings?.litertDevice ?? "cpu",
    litertMaxNumTokens: initialPersistedSettings?.litertMaxNumTokens ?? null,
    preset: initialPersistedSettings?.preset ?? "coverage",
    temporalMode: initialPersistedSettings?.temporalMode ?? "admission_baseline",
  }));
  const [deepThinkPref, setDeepThinkPref] = useState<boolean>(
    initialPersistedSettings?.deepThink ?? false
  );
  const [serverReachable, setServerReachable] = useState(false);
  const [serverStatusText, setServerStatusText] = useState("checking…");
  const [litertAvailable, setLitertAvailable] = useState(false);
  const [litertDefaultMaxNumTokens, setLitertDefaultMaxNumTokens] = useState(8192);
  const [localModels, setLocalModels] = useState<LocalModelInfo[]>([]);
  const [checkingStatus, setCheckingStatus] = useState(false);
  const [samplePresets, setSamplePresets] = useState<LiveSamplePreset[]>([]);

  const handleEngineSettingsChange = useCallback((next: EngineSettingsState) => {
    hasPersistedSettingsRef.current = true;
    setEngineSettings(next);
  }, []);

  const handleDeepThinkPrefChange = useCallback((next: boolean) => {
    hasPersistedSettingsRef.current = true;
    setDeepThinkPref(next);
  }, []);

  useEffect(() => {
    savePersistedSettings(engineSettings, {
      deepThink: deepThinkPref,
      language: locale,
    });
  }, [engineSettings, deepThinkPref, locale]);

  useEffect(() => {
    savePersistedActiveTab(appMode);
  }, [appMode]);

  // Workspace export context + Audit handoff
  const [wsExportCtx, setWsExportCtx] = useState<WorkspaceExportContext>({
    bundleRunId: null,
    cards: [],
    patientNote: "",
    unverifiedNotes: null,
  });
  const [workspaceInspectedCase, setWorkspaceInspectedCase] =
    useState<CaseDetailResponse | null>(null);

  // Audit / Replay filters & state
  const [outcomeFilter, setOutcomeFilter] = useState<OutcomeType | null>(null);
  const [calculatorFilter, setCalculatorFilter] = useState<string | null>(null);
  const [modeFilter, setModeFilter] = useState<string | null>(null);
  const [onlyErrors, setOnlyErrors] = useState(false);
  const [onlyRepaired, setOnlyRepaired] = useState(false);
  const [onlyWarnings, setOnlyWarnings] = useState(false);
  const [searchText, setSearchText] = useState("");

  const [cases, setCases] = useState<CaseListItem[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string>("");
  const [caseDetail, setCaseDetail] = useState<CaseDetailResponse | null>(null);
  const [originalDetail, setOriginalDetail] = useState<CaseDetailResponse | null>(null);
  const [isOverridden, setIsOverridden] = useState(false);

  const [loadingList, setLoadingList] = useState(false);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [submittingResume, setSubmittingResume] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);

  const [activeFields, setActiveFields] = useState<string[]>([]);
  const [lockedFields, setLockedFields] = useState<string[]>([]);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [railOpen, setRailOpen] = useState(true);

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

  const checkLiveEndpoint = useCallback(async (urlOverride?: string) => {
    setCheckingStatus(true);
    try {
      const st = await fetchLiveStatus(urlOverride);
      setServerReachable(st.llama_server_reachable);
      setServerStatusText(st.llama_server_status);
      setLitertAvailable(st.litert_lm_available);
      if (typeof st.litert_default_max_num_tokens === "number") {
        setLitertDefaultMaxNumTokens(st.litert_default_max_num_tokens);
      }
      setLocalModels(st.local_models);
      setSamplePresets(st.sample_presets);
      const firstLitert = st.local_models.find((m) => m.format === "litertlm");
      if (!urlOverride) {
        setEngineSettings((prev) => {
          // Priority: persisted user settings MUST NOT be overwritten by auto-detection.
          if (hasPersistedSettingsRef.current) {
            return {
              ...prev,
              endpointUrl: prev.endpointUrl || st.default_endpoint_url,
              litertModelPath: prev.litertModelPath || firstLitert?.path || "",
            };
          }
          return {
            ...prev,
            endpointUrl: st.default_endpoint_url || prev.endpointUrl,
            litertModelPath: prev.litertModelPath || firstLitert?.path || "",
            // Auto-select local LiteRT-LM only on fresh first load when llama-server is offline
            backend:
              !st.llama_server_reachable && st.litert_lm_available && firstLitert
                ? "litert"
                : prev.backend,
          };
        });
      }
    } catch {
      setServerReachable(false);
      setServerStatusText("unreachable");
    } finally {
      setCheckingStatus(false);
    }
  }, []);

  // Initial bootstrap
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const [h, calcs, runResp] = await Promise.all([
          fetchHealth(),
          fetchCalculators(),
          fetchRuns(),
        ]);
        if (cancelled) return;
        setHealth(h);
        if (typeof h.litert_default_max_num_tokens === "number") {
          setLitertDefaultMaxNumTokens(h.litert_default_max_num_tokens);
        }
        setCalculators(calcs.calculators);
        setRuns(runResp.runs);
        if (runResp.runs.length > 0) {
          setActiveRunId(runResp.runs[0].run_id);
        }
      } catch (err) {
        if (!cancelled) {
          setBootError(err instanceof Error ? err.message : "Failed to connect to API");
        }
      }
    }
    void boot();
    void checkLiveEndpoint();
    return () => {
      cancelled = true;
    };
  }, [checkLiveEndpoint]);

  // Load filtered case list whenever run or filters change
  useEffect(() => {
    if (!activeRunId) return;
    let cancelled = false;
    setLoadingList(true);
    fetchRunCases(activeRunId, {
      outcome: outcomeFilter,
      calculator_id: calculatorFilter,
      mode: modeFilter,
      only_errors: onlyErrors,
      only_repaired: onlyRepaired,
      only_warnings: onlyWarnings,
      search: searchText,
    })
      .then((resp) => {
        if (cancelled) return;
        setCases(resp.items);
        setActiveCaseId((prev) => {
          if (resp.items.some((c) => c.case_id === prev)) return prev;
          return resp.items[0]?.case_id ?? "";
        });
      })
      .catch(() => {
        if (!cancelled) setCases([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingList(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    activeRunId,
    outcomeFilter,
    calculatorFilter,
    modeFilter,
    onlyErrors,
    onlyRepaired,
    onlyWarnings,
    searchText,
  ]);

  // Load active replay case detail
  useEffect(() => {
    if (!activeRunId || !activeCaseId) {
      setCaseDetail(null);
      setOriginalDetail(null);
      setIsOverridden(false);
      return;
    }
    let cancelled = false;
    setLoadingDetail(true);
    setResumeError(null);
    setActiveFields([]);
    setLockedFields([]);
    fetchCaseDetail(activeRunId, activeCaseId)
      .then((detail) => {
        if (cancelled) return;
        setCaseDetail(detail);
        setOriginalDetail(detail);
        setIsOverridden(false);
      })
      .catch(() => {
        if (!cancelled) setCaseDetail(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeRunId, activeCaseId]);

  const activeAuditDetail = workspaceInspectedCase ?? caseDetail;

  const activeCaseIndex = useMemo(
    () => cases.findIndex((c) => c.case_id === activeCaseId),
    [cases, activeCaseId]
  );

  const stepCase = useCallback(
    (delta: number) => {
      if (cases.length === 0) return;
      setWorkspaceInspectedCase(null);
      const nextIdx = Math.max(0, Math.min(cases.length - 1, activeCaseIndex + delta));
      if (cases[nextIdx]) {
        setActiveCaseId(cases[nextIdx].case_id);
      }
    },
    [cases, activeCaseIndex]
  );

  // Global keyboard shortcuts: Cmd/Ctrl+K for Command Palette, j/k in Audit mode
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setAppMode("audit");
        setPaletteOpen((prev) => !prev);
        return;
      }
      if (paletteOpen || appMode !== "audit") return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName ?? "";
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        target?.isContentEditable
      ) {
        return;
      }
      if (e.key === "j" || e.key === "ArrowDown") {
        e.preventDefault();
        stepCase(1);
      } else if (e.key === "k" || e.key === "ArrowUp") {
        e.preventDefault();
        stepCase(-1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [paletteOpen, appMode, stepCase]);

  const handleResume = useCallback(
    async (
      operatorInputs: Record<string, unknown>,
      allowOverwriteGrounded: boolean
    ): Promise<boolean> => {
      if (!activeAuditDetail) return false;
      setSubmittingResume(true);
      setResumeError(null);
      try {
        const res = await postResume({
          run_id: activeAuditDetail.run_id,
          case_id: activeAuditDetail.case_id,
          previous_output: activeAuditDetail.output,
          operator_inputs: operatorInputs,
          allow_overwrite_grounded: allowOverwriteGrounded,
          assume_canonical_units: false,
        });
        const applyPatch = (prev: CaseDetailResponse | null): CaseDetailResponse | null =>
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
            : null;
        if (workspaceInspectedCase) {
          setWorkspaceInspectedCase(applyPatch);
        } else {
          setCaseDetail(applyPatch);
        }
        setIsOverridden(true);
        return true;
      } catch (err) {
        setResumeError(err instanceof Error ? err.message : "Resume failed");
        return false;
      } finally {
        setSubmittingResume(false);
      }
    },
    [activeAuditDetail, workspaceInspectedCase]
  );

  const handleResetReplay = () => {
    if (workspaceInspectedCase) return;
    if (originalDetail) {
      setCaseDetail(originalDetail);
      setIsOverridden(false);
      setResumeError(null);
    }
  };

  const refreshRuns = useCallback(async () => {
    try {
      const runResp = await fetchRuns();
      setRuns(runResp.runs);
      setActiveRunId((prev) => {
        if (runResp.runs.some((r) => r.run_id === prev)) return prev;
        return runResp.runs[0]?.run_id ?? "";
      });
    } catch {
      // ignore transient error
    }
  }, []);

  const handleDeleteLiveCase = useCallback(
    async (caseIdToDelete: string) => {
      try {
        await deleteLiveSession(caseIdToDelete);
        setCases((prev) => prev.filter((c) => c.case_id !== caseIdToDelete));
        if (activeCaseId === caseIdToDelete) {
          setActiveCaseId("");
        }
        await refreshRuns();
      } catch {
        // ignore
      }
    },
    [activeCaseId, refreshRuns]
  );

  const handleInspectWorkspaceCardInAudit = useCallback((card: CaseDetailResponse) => {
    setWorkspaceInspectedCase(card);
    setActiveFields([]);
    setLockedFields([]);
    setResumeError(null);
    setIsOverridden(false);
    setAppMode("audit");
  }, []);

  const cycleLocale = () => {
    const idx = LOCALES.findIndex((l) => l.code === locale);
    const next = LOCALES[(idx + 1) % LOCALES.length];
    setLocale(next.code);
  };

  const activeRun = runs.find((r) => r.run_id === activeRunId);

  const exportCards =
    appMode === "workspace"
      ? wsExportCtx.cards
      : activeAuditDetail
        ? [activeAuditDetail]
        : [];
  const canExport = exportCards.length > 0;

  return (
    <div className="workbench-shell">
      <ClinicianModal
        disclaimer={health?.regulatory_disclaimer ?? t("modalDisclaimerFallback")}
      />

      {canExport && (
        <ExportSummaryModal
          open={exportOpen}
          onClose={() => setExportOpen(false)}
          bundleRunId={appMode === "workspace" ? wsExportCtx.bundleRunId : null}
          cards={exportCards}
          patientNote={
            appMode === "workspace"
              ? wsExportCtx.patientNote
              : activeAuditDetail?.patient_note ?? null
          }
          unverifiedNotes={appMode === "workspace" ? wsExportCtx.unverifiedNotes : null}
        />
      )}

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        runs={runs}
        activeRunId={activeRunId}
        calculators={calculators}
        cases={cases}
        onSelectRun={(id) => {
          setWorkspaceInspectedCase(null);
          setActiveRunId(id);
          setActiveCaseId("");
          setCalculatorFilter(null);
        }}
        onSelectCalculator={(slug) => {
          setWorkspaceInspectedCase(null);
          setCalculatorFilter(slug);
        }}
        onSelectCase={(cid) => {
          setWorkspaceInspectedCase(null);
          setActiveCaseId(cid);
        }}
      />

      {/* Compact 1-Row 44px Unified Topbar (Icon-Only Brand Mark + 2 Tabs + Utilities) */}
      <header className="topbar topbar-v051">
        <div className="topbar-left-v051">
          <BrandLogo size={24} />
          <span className="brand-badge desktop-only-pill mono">
            v{health?.paracelsus_version ?? __PARACELSUS_UI_VERSION__} · G
            {health?.guard_version ?? __PARACELSUS_GUARD_VERSION__}
          </span>
        </div>

        <nav className="topbar-center-v051" aria-label="Primary sections">
          <div className="mode-toggle topbar-tabs-2" role="group" aria-label="Workbench mode">
            <button
              type="button"
              data-testid="tab-workspace"
              aria-pressed={appMode === "workspace"}
              className={`mode-btn${appMode === "workspace" ? " is-active" : ""}`}
              onClick={() => setAppMode("workspace")}
            >
              {t("modeWorkspace")}
            </button>
            <button
              type="button"
              data-testid="tab-audit"
              aria-pressed={appMode === "audit"}
              className={`mode-btn${appMode === "audit" ? " is-active" : ""}`}
              onClick={() => setAppMode("audit")}
            >
              {t("modeAudit")}
            </button>
          </div>
        </nav>

        <div className="topbar-right-v051">
          <span className="research-badge desktop-only-pill mono">
            {t("researchShortBadge")}
          </span>

          <SettingsPopover
            settings={engineSettings}
            onChange={handleEngineSettingsChange}
            serverReachable={serverReachable}
            serverStatusText={serverStatusText}
            litertAvailable={litertAvailable}
            litertDefaultMaxNumTokens={litertDefaultMaxNumTokens}
            localModels={localModels}
            checkingStatus={checkingStatus}
            onRecheckStatus={() => void checkLiveEndpoint(engineSettings.endpointUrl)}
          />

          <button
            type="button"
            className="topbar-icon-trigger"
            data-testid="topbar-export-btn"
            disabled={!canExport}
            title={t("cbExportBtn")}
            aria-label={t("cbExportBtn")}
            onClick={() => setExportOpen(true)}
          >
            <FileText size={14} aria-hidden="true" />
          </button>

          {/* Desktop 3-button toggle */}
          <div className="lang-toggle lang-toggle-desktop" role="group" aria-label="Language">
            {LOCALES.map((loc) => (
              <button
                key={loc.code}
                type="button"
                className={`lang-btn mono${locale === loc.code ? " is-active" : ""}`}
                onClick={() => setLocale(loc.code)}
              >
                {loc.label}
              </button>
            ))}
          </div>

          {/* Mobile single compact cycle button (< 640px) */}
          <button
            type="button"
            className="lang-cycle-btn mono"
            data-testid="mobile-lang-cycle"
            aria-label={`Language: ${locale.toUpperCase()}`}
            onClick={cycleLocale}
          >
            {locale.toUpperCase()}
          </button>
        </div>
      </header>

      {/* Tab 1: Unified Workspace (kept mounted across tab switches) */}
      <div
        className="mode-pane-host"
        hidden={appMode !== "workspace"}
        style={{ display: appMode === "workspace" ? "flex" : "none" }}
      >
        <ChatBundleWorkspace
          calculators={calculators}
          settings={engineSettings}
          deepThink={deepThinkPref}
          onChangeDeepThink={handleDeepThinkPrefChange}
          samplePresets={samplePresets}
          onExportContextChange={setWsExportCtx}
          onInspectInAudit={handleInspectWorkspaceCardInAudit}
        />
      </div>

      {/* Tab 2: High-Density Audit / Replay (Desktop Split + Mobile Dropdown & Card Stack) */}
      <div
        className="mode-pane-host"
        hidden={appMode !== "audit"}
        style={{ display: appMode === "audit" ? "flex" : "none" }}
      >
        {workspaceInspectedCase && (
          <div className="audit-workspace-banner">
            <span className="pill pill-indigo mono">
              {t("auditFromWorkspace")} · {workspaceInspectedCase.calculator_id}
            </span>
            <button
              type="button"
              className="btn-inline-edit"
              onClick={() => {
                setWorkspaceInspectedCase(null);
                setAppMode("workspace");
              }}
            >
              {t("auditBackWorkspace")}
            </button>
          </div>
        )}

        {/* Mobile Case Selector Dropdown + Stepper (< 900px) */}
        <div className="audit-mobile-bar" data-testid="audit-mobile-bar">
          <div className="audit-mobile-row">
            <button
              type="button"
              className="run-trigger-btn audit-mobile-run-btn"
              onClick={() => setPaletteOpen(true)}
            >
              <span className="run-trigger-label">
                {activeRun ? formatRunShortLabel(activeRun) : t("selectRunPlaceholder")}
              </span>
              <span className="kbd-pill mono">
                <Command size={10} aria-hidden="true" />K
              </span>
            </button>

            <div className="case-stepper">
              <button
                type="button"
                className="icon-btn"
                onClick={() => stepCase(-1)}
                disabled={activeCaseIndex <= 0}
                title={t("prevCase")}
                aria-label={t("prevCase")}
              >
                <ChevronLeft size={15} />
              </button>
              <span className="mono stepper-count">
                {cases.length > 0 ? `${activeCaseIndex + 1}/${cases.length}` : "0/0"}
              </span>
              <button
                type="button"
                className="icon-btn"
                onClick={() => stepCase(1)}
                disabled={activeCaseIndex < 0 || activeCaseIndex >= cases.length - 1}
                title={t("nextCase")}
                aria-label={t("nextCase")}
              >
                <ChevronRight size={15} />
              </button>
            </div>
          </div>

          <label className="audit-mobile-case-wrap">
            <span className="mono audit-mobile-case-label">{t("auditCaseSelectLabel")}:</span>
            <select
              className="cb-inline-select mono audit-mobile-case-select"
              data-testid="audit-mobile-case-select"
              value={workspaceInspectedCase ? "" : activeCaseId}
              disabled={loadingList || cases.length === 0}
              onChange={(e) => {
                setWorkspaceInspectedCase(null);
                setActiveCaseId(e.target.value);
              }}
            >
              {cases.length === 0 ? (
                <option value="">{loadingList ? t("railLoading") : t("railEmpty")}</option>
              ) : (
                cases.map((c) => (
                  <option key={c.case_id} value={c.case_id}>
                    {c.case_id} · {c.calculator_id} [{c.outcome}]
                  </option>
                ))
              )}
            </select>
          </label>
        </div>

        {/* Filter & Navigation Ribbon */}
        <div className="filter-bar" role="toolbar" aria-label="Case filters">
          <button
            type="button"
            className="icon-btn desktop-only-btn"
            onClick={() => setRailOpen((prev) => !prev)}
            title={railOpen ? "Hide case list" : "Show case list"}
            aria-label={railOpen ? "Hide case list" : "Show case list"}
          >
            {railOpen ? <PanelLeftClose size={15} /> : <PanelLeftOpen size={15} />}
          </button>

          <button
            type="button"
            className="run-trigger-btn desktop-only-btn"
            onClick={() => setPaletteOpen(true)}
            title="Cmd+K / Ctrl+K"
          >
            <span className="run-trigger-label">
              {activeRun ? formatRunShortLabel(activeRun) : t("selectRunPlaceholder")}
            </span>
            <span className="kbd-pill mono">
              <Command size={11} aria-hidden="true" />K
            </span>
          </button>

          {calculatorFilter && (
            <button
              type="button"
              className="active-filter-pill mono"
              onClick={() => setCalculatorFilter(null)}
            >
              calc: {calculatorFilter} ×
            </button>
          )}

          <div className="chip-group">
            <button
              type="button"
              className={`filter-chip${outcomeFilter === null && !onlyErrors && !onlyRepaired && !onlyWarnings ? " is-active" : ""}`}
              onClick={() => {
                setOutcomeFilter(null);
                setOnlyErrors(false);
                setOnlyRepaired(false);
                setOnlyWarnings(false);
              }}
            >
              {t("filterAll")} ({activeRun?.n_cases ?? 0})
            </button>
            <button
              type="button"
              className={`filter-chip chip-answered${outcomeFilter === "ANSWERED" ? " is-active" : ""}`}
              onClick={() =>
                setOutcomeFilter((prev) => (prev === "ANSWERED" ? null : "ANSWERED"))
              }
            >
              {t("outcomeAnswered")} ({activeRun?.n_answered ?? 0})
            </button>
            <button
              type="button"
              className={`filter-chip chip-partial${outcomeFilter === "PARTIAL" ? " is-active" : ""}`}
              onClick={() =>
                setOutcomeFilter((prev) => (prev === "PARTIAL" ? null : "PARTIAL"))
              }
            >
              {t("outcomePartial")} ({activeRun?.n_partial ?? 0})
            </button>
            <button
              type="button"
              className={`filter-chip chip-abstain${outcomeFilter === "ABSTAIN" ? " is-active" : ""}`}
              onClick={() =>
                setOutcomeFilter((prev) => (prev === "ABSTAIN" ? null : "ABSTAIN"))
              }
            >
              {t("outcomeAbstain")} ({activeRun?.n_abstain ?? 0})
            </button>
          </div>

          <span className="ribbon-sep" aria-hidden="true" />

          <div className="chip-group">
            <button
              type="button"
              className={`filter-chip${onlyErrors ? " is-active" : ""}`}
              onClick={() => setOnlyErrors((prev) => !prev)}
            >
              {t("filterErrors")} ({activeRun?.n_errors ?? 0})
            </button>
            <button
              type="button"
              className={`filter-chip${onlyRepaired ? " is-active" : ""}`}
              onClick={() => setOnlyRepaired((prev) => !prev)}
            >
              {t("filterRepaired")} ({activeRun?.n_repaired ?? 0})
            </button>
            <button
              type="button"
              className={`filter-chip${onlyWarnings ? " is-active" : ""}`}
              onClick={() => setOnlyWarnings((prev) => !prev)}
            >
              {t("filterWarnings")} ({activeRun?.n_warnings ?? 0})
            </button>
          </div>

          <div className="filter-bar-right">
            <div className="mode-toggle" role="group" aria-label="Ablation mode filter">
              {(["ALL", "M2", "M3"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`mode-btn mono${(m === "ALL" ? modeFilter === null : modeFilter === m) ? " is-active" : ""}`}
                  onClick={() => setModeFilter(m === "ALL" ? null : m)}
                >
                  {m}
                </button>
              ))}
            </div>

            <div className="search-input-wrap">
              <Search size={13} aria-hidden="true" />
              <input
                id="case-filter-search"
                name="case_search"
                type="search"
                className="search-input"
                placeholder={t("filterSearchPlaceholder")}
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                aria-label={t("filterSearchPlaceholder")}
              />
            </div>

            <div className="case-stepper desktop-only-btn">
              <button
                type="button"
                className="icon-btn"
                onClick={() => stepCase(-1)}
                disabled={activeCaseIndex <= 0}
                title={t("prevCase")}
                aria-label={t("prevCase")}
              >
                <ChevronLeft size={15} />
              </button>
              <span className="mono stepper-count">
                {cases.length > 0 ? `${activeCaseIndex + 1} / ${cases.length}` : "0 / 0"}
              </span>
              <button
                type="button"
                className="icon-btn"
                onClick={() => stepCase(1)}
                disabled={activeCaseIndex < 0 || activeCaseIndex >= cases.length - 1}
                title={t("nextCase")}
                aria-label={t("nextCase")}
              >
                <ChevronRight size={15} />
              </button>
            </div>
          </div>
        </div>

        {/* Main Audit Workspace */}
        {bootError ? (
          <main className="empty-state">
            <p className="empty-title">{t("apiErrorTitle")}</p>
            <p className="mono muted">{bootError}</p>
          </main>
        ) : (
          <main className={`workspace-grid${railOpen ? " has-rail" : ""}`}>
            {railOpen && (
              <aside className="case-rail desktop-case-rail" aria-label={t("casesBtn")}>
                <div className="case-rail-header">
                  <span className="mono">
                    <Filter size={11} aria-hidden="true" /> {cases.length}
                  </span>
                  <span className="mono muted">j / k</span>
                </div>
                <div className="case-rail-list">
                  {loadingList ? (
                    <div className="rail-empty">{t("railLoading")}</div>
                  ) : cases.length === 0 ? (
                    <div className="rail-empty">{t("railEmpty")}</div>
                  ) : (
                    cases.map((c) => {
                      const isSelected = !workspaceInspectedCase && c.case_id === activeCaseId;
                      return (
                        <div key={c.case_id} className="case-rail-row">
                          <button
                            type="button"
                            className={`case-rail-item${isSelected ? " is-selected" : ""}`}
                            onClick={() => {
                              setWorkspaceInspectedCase(null);
                              setActiveCaseId(c.case_id);
                            }}
                          >
                            <div className="rail-item-top">
                              <span className={`outcome-dot dot-${c.outcome.toLowerCase()}`} />
                              <span className="mono rail-case-id">{c.case_id}</span>
                              {c.is_correct !== null && (
                                <span
                                  className={`rail-grade mono ${c.is_correct ? "grade-ok" : "grade-err"}`}
                                >
                                  {c.is_correct ? "✓" : "✗"}
                                </span>
                              )}
                            </div>
                            <div className="rail-item-bottom">
                              <span className="mono rail-calc">{c.calculator_id}</span>
                              <span className="rail-pills">
                                {c.was_repaired && <span className="mini-tag">R</span>}
                                {c.has_warnings && <span className="mini-tag mini-warn">W</span>}
                                {c.unmentioned_count > 0 && (
                                  <span className="mini-tag mini-amber">
                                    +{c.unmentioned_count}
                                  </span>
                                )}
                              </span>
                            </div>
                          </button>
                          {Boolean(activeRun?.deletable) && (
                            <button
                              type="button"
                              className="rail-delete-btn"
                              title={t("deleteCaseBtn")}
                              aria-label={`${t("deleteCaseBtn")} ${c.case_id}`}
                              onClick={() => void handleDeleteLiveCase(c.case_id)}
                            >
                              <Trash2 size={12} />
                            </button>
                          )}
                        </div>
                      );
                    })
                  )}
                </div>
              </aside>
            )}

            {/* 44% / 56% Desktop Split -> Vertical Stack on Mobile (< 900px) */}
            <div className="split-workbench">
              {loadingDetail || !activeAuditDetail ? (
                <div className="empty-state">
                  <p className="muted">
                    {loadingDetail ? t("loadingTrace") : t("selectCasePrompt")}
                  </p>
                </div>
              ) : (
                <>
                  <div id="pane-source-note" className="note-anchor-wrap">
                    <EvidenceNoteViewer
                      detail={activeAuditDetail}
                      calculator={calculatorBySlug.get(activeAuditDetail.calculator_id)}
                      activeFields={activeFields}
                      lockedFields={lockedFields}
                      onHoverFields={setActiveFields}
                      onSelectFields={toggleLockedFields}
                    />
                  </div>
                  <VerificationPanel
                    detail={activeAuditDetail}
                    calculator={calculatorBySlug.get(activeAuditDetail.calculator_id)}
                    activeFields={activeFields}
                    lockedFields={lockedFields}
                    isOverridden={isOverridden}
                    submittingResume={submittingResume}
                    resumeError={resumeError}
                    onHoverFields={setActiveFields}
                    onSelectFields={toggleLockedFields}
                    onResume={handleResume}
                    onResetReplay={handleResetReplay}
                  />
                </>
              )}
            </div>
          </main>
        )}
      </div>
    </div>
  );
}
