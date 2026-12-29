import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Command,
  FileText,
  Filter,
  List,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Trash2,
  X,
} from "lucide-react";
import {
  deleteLiveSession,
  fetchCalculators,
  fetchCaseDetail,
  fetchHealth,
  fetchRunCases,
  fetchRuns,
  postResume,
} from "./api/client";
import { BrandLogo } from "./components/BrandLogo";
import { ChatBundleWorkspace } from "./components/ChatBundleWorkspace";
import { ClinicianModal } from "./components/ClinicianModal";
import { CommandPalette, formatRunShortLabel } from "./components/CommandPalette";
import { EvidenceNoteViewer } from "./components/EvidenceNoteViewer";
import { ExportSummaryModal } from "./components/ExportSummaryModal";
import { LiveModeWorkspace } from "./components/LiveModeWorkspace";
import { VerificationPanel } from "./components/VerificationPanel";
import { LOCALES, useI18n } from "./i18n";
import type {
  CalculatorInfo,
  CaseDetailResponse,
  CaseListItem,
  HealthResponse,
  OutcomeType,
  RunSummary,
} from "./types/api";

export default function App() {
  const { locale, setLocale, t } = useI18n();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [appMode, setAppMode] = useState<"replay" | "live" | "chat">("replay");
  const [replayExportOpen, setReplayExportOpen] = useState(false);
  const [calculators, setCalculators] = useState<CalculatorInfo[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [activeRunId, setActiveRunId] = useState<string>("");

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

  const toggleLockedFields = useCallback((fields: string[]) => {
    setLockedFields((prev) =>
      prev.length === fields.length && prev.every((f, idx) => f === fields[idx]) ? [] : fields
    );
  }, []);
  const [railOpen, setRailOpen] = useState(true);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const mobileDrawerRef = useRef<HTMLDialogElement | null>(null);

  const calculatorBySlug = useMemo(() => {
    const map = new Map<string, CalculatorInfo>();
    for (const c of calculators) map.set(c.slug, c);
    return map;
  }, [calculators]);

  // Sync native <dialog> mobile slide-over drawer
  useEffect(() => {
    const dialog = mobileDrawerRef.current;
    if (!dialog) return;
    if (mobileDrawerOpen && !dialog.open) {
      dialog.showModal();
    } else if (!mobileDrawerOpen && dialog.open) {
      dialog.close();
    }
  }, [mobileDrawerOpen]);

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
    return () => {
      cancelled = true;
    };
  }, []);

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

  // Load active case detail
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

  const activeCaseIndex = useMemo(
    () => cases.findIndex((c) => c.case_id === activeCaseId),
    [cases, activeCaseId]
  );

  const stepCase = useCallback(
    (delta: number) => {
      if (cases.length === 0) return;
      const nextIdx = Math.max(0, Math.min(cases.length - 1, activeCaseIndex + delta));
      if (cases[nextIdx]) {
        setActiveCaseId(cases[nextIdx].case_id);
      }
    },
    [cases, activeCaseIndex]
  );

  // Global keyboard shortcuts: Cmd/Ctrl+K for Command Palette, j/k or Up/Down for case stepping
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
        return;
      }
      if (paletteOpen || mobileDrawerOpen) return;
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
  }, [paletteOpen, mobileDrawerOpen, stepCase]);

  const handleResume = useCallback(
    async (
      operatorInputs: Record<string, unknown>,
      allowOverwriteGrounded: boolean
    ): Promise<boolean> => {
      if (!caseDetail) return false;
      setSubmittingResume(true);
      setResumeError(null);
      try {
        const res = await postResume({
          run_id: caseDetail.run_id,
          case_id: caseDetail.case_id,
          previous_output: caseDetail.output,
          operator_inputs: operatorInputs,
          allow_overwrite_grounded: allowOverwriteGrounded,
          assume_canonical_units: false,
        });
        setCaseDetail((prev) =>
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
    [caseDetail]
  );

  const handleResetReplay = () => {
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

  const activeRun = runs.find((r) => r.run_id === activeRunId);

  const renderCaseListItems = (closeMobileAfterSelect: boolean) => {
    if (loadingList) {
      return <div className="rail-empty">{t("railLoading")}</div>;
    }
    if (cases.length === 0) {
      return <div className="rail-empty">{t("railEmpty")}</div>;
    }
    const isDeletableRun = Boolean(activeRun?.deletable);
    return cases.map((c) => {
      const isSelected = c.case_id === activeCaseId;
      return (
        <div key={c.case_id} className="case-rail-row">
          <button
            type="button"
            className={`case-rail-item${isSelected ? " is-selected" : ""}`}
            onClick={() => {
              setActiveCaseId(c.case_id);
              if (closeMobileAfterSelect) {
                setMobileDrawerOpen(false);
              }
            }}
          >
            <div className="rail-item-top">
              <span className={`outcome-dot dot-${c.outcome.toLowerCase()}`} />
              <span className="mono rail-case-id">{c.case_id}</span>
              {c.is_correct !== null && (
                <span className={`rail-grade mono ${c.is_correct ? "grade-ok" : "grade-err"}`}>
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
                  <span className="mini-tag mini-amber">+{c.unmentioned_count}</span>
                )}
              </span>
            </div>
          </button>
          {isDeletableRun && (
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
    });
  };

  const handleMobileDrawerClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dialog = mobileDrawerRef.current;
    if (!dialog) return;
    const sheet = dialog.querySelector(".mobile-drawer-sheet");
    if (sheet && !sheet.contains(e.target as Node)) {
      setMobileDrawerOpen(false);
    }
  };

  return (
    <div className="workbench-shell">
      <ClinicianModal
        disclaimer={health?.regulatory_disclaimer ?? t("modalDisclaimerFallback")}
      />

      {appMode === "replay" && caseDetail && (
        <ExportSummaryModal
          open={replayExportOpen}
          onClose={() => setReplayExportOpen(false)}
          cards={[caseDetail]}
          patientNote={caseDetail.patient_note}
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
          setActiveRunId(id);
          setActiveCaseId("");
          setCalculatorFilter(null);
        }}
        onSelectCalculator={setCalculatorFilter}
        onSelectCase={setActiveCaseId}
      />

      {/* Native <dialog> Slide-Over Case Drawer for Mobile (< 900px) */}
      <dialog
        ref={mobileDrawerRef}
        className="mobile-drawer"
        aria-label={t("casesBtn")}
        onClose={() => setMobileDrawerOpen(false)}
        onClick={handleMobileDrawerClick}
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="mobile-drawer-sheet">
          <header className="mobile-drawer-header">
            <span className="mono">
              <Filter size={12} aria-hidden="true" /> {t("casesBtn")} ({cases.length})
            </span>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setMobileDrawerOpen(false)}
              aria-label={t("closeCases")}
              autoFocus
            >
              <X size={15} />
            </button>
          </header>
          <div className="case-rail-list">{renderCaseListItems(true)}</div>
        </div>
      </dialog>

      {/* Compact Linear-style Responsive Top Bar */}
      <header className="topbar">
        <div className="topbar-row-primary">
          <div className="brand-cluster">
            <BrandLogo size={26} />
            <span className="brand-name">paracelsus</span>
            <span className="brand-badge mono">
              v{health?.paracelsus_version ?? "0.3.3"} · G{health?.guard_version ?? "0.3.1"}
            </span>
          </div>

          <div className="topbar-controls-inline">
            <div className="mode-toggle" role="group" aria-label="Workbench mode">
              <button
                type="button"
                className={`mode-btn${appMode === "replay" ? " is-active" : ""}`}
                onClick={() => setAppMode("replay")}
              >
                {t("modeReplay")}
              </button>
              <button
                type="button"
                className={`mode-btn${appMode === "live" ? " is-active" : ""}`}
                onClick={() => setAppMode("live")}
              >
                {t("modeLive")}
              </button>
              <button
                type="button"
                className={`mode-btn${appMode === "chat" ? " is-active" : ""}`}
                onClick={() => setAppMode("chat")}
              >
                {t("modeChatBundles")}
              </button>
            </div>

            <div className="lang-toggle" role="group" aria-label="Language">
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
          </div>
        </div>

        <div className="topbar-row-secondary">
          {appMode === "replay" && (
            <>
              <button
                type="button"
                className="mobile-cases-btn"
                aria-expanded={mobileDrawerOpen}
                onClick={() => setMobileDrawerOpen(true)}
              >
                <List size={14} aria-hidden="true" />
                <span>
                  {t("casesBtn")} ({cases.length})
                </span>
              </button>

              <button
                type="button"
                className="run-trigger-btn"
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
            </>
          )}

          <div className="topbar-right">
            <span className="research-badge research-badge-full mono">
              {appMode === "replay" ? t("researchReplayBadge") : t("researchLiveBadge")}
            </span>
            <span className="research-badge research-badge-short mono">
              {t("researchShortBadge")}
            </span>
            {appMode === "replay" && (
              <div className="case-stepper">
                {caseDetail && (
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => setReplayExportOpen(true)}
                    title={t("cbExportBtn")}
                    aria-label={t("cbExportBtn")}
                  >
                    <FileText size={14} />
                  </button>
                )}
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
            )}
          </div>
        </div>
      </header>

      {/* Keep LiveModeWorkspace & ChatBundleWorkspace mounted when switching modes */}
      <div
        className="mode-pane-host"
        hidden={appMode !== "chat"}
        style={{ display: appMode === "chat" ? "flex" : "none" }}
      >
        <ChatBundleWorkspace calculators={calculators} />
      </div>

      <div
        className="mode-pane-host"
        hidden={appMode !== "live"}
        style={{ display: appMode === "live" ? "flex" : "none" }}
      >
        <LiveModeWorkspace
          calculators={calculators}
          onSwitchToReplay={() => setAppMode("replay")}
          onLiveSessionSaved={() => void refreshRuns()}
        />
      </div>

      <div
        className="mode-pane-host"
        hidden={appMode !== "replay"}
        style={{ display: appMode === "replay" ? "flex" : "none" }}
      >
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
            </div>
          </div>

          {/* Mobile Quick Anchor Bar (< 900px) */}
          {caseDetail && (
            <nav className="mobile-jump-bar" aria-label="Section navigation">
              <a href="#pane-source-note" className="mobile-jump-link">
                {t("mobileTabNote")}
              </a>
              <a href="#pane-verification" className="mobile-jump-link">
                {t("mobileTabResult")}
              </a>
            </nav>
          )}

          {/* Main Workspace */}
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
                  <div className="case-rail-list">{renderCaseListItems(false)}</div>
                </aside>
              )}

              {/* 45% / 55% Desktop Split -> 100% Vertical Stack on Mobile (< 900px) */}
              <div className="split-workbench">
                {loadingDetail || !caseDetail ? (
                  <div className="empty-state">
                    <p className="muted">
                      {loadingDetail ? t("loadingTrace") : t("selectCasePrompt")}
                    </p>
                  </div>
                ) : (
                  <>
                    <div id="pane-source-note" className="note-anchor-wrap">
                      <EvidenceNoteViewer
                        detail={caseDetail}
                        calculator={calculatorBySlug.get(caseDetail.calculator_id)}
                        activeFields={activeFields}
                        lockedFields={lockedFields}
                        onHoverFields={setActiveFields}
                        onSelectFields={toggleLockedFields}
                      />
                    </div>
                    <VerificationPanel
                      detail={caseDetail}
                      calculator={calculatorBySlug.get(caseDetail.calculator_id)}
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
