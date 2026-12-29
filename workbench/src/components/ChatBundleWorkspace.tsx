import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileText,
  Layers,
  MessageSquare,
  Play,
  Send,
  ShieldCheck,
  ShieldOff,
  Sparkles,
  Square,
  Wand2,
} from "lucide-react";
import {
  fetchBundlesCatalog,
  fetchLiveStatus,
  postBundleResume,
  postLiveSuggest,
  streamLiveBundle,
  streamLiveCommentary,
} from "../api/client";
import { useI18n } from "../i18n";
import type {
  BundlesCatalogResponse,
  CalculatorInfo,
  CaseDetailResponse,
  ChatHistoryTurn,
  ClinicalBundlePreset,
  CrossCardScalarConflict,
  FollowUpChecklistItem,
  LivePresetName,
  LiveStatusResponse,
  SharedMissingScalarItem,
} from "../types/api";
import { EvidenceNoteViewer } from "./EvidenceNoteViewer";
import { ExportSummaryModal } from "./ExportSummaryModal";
import { VerificationPanel } from "./VerificationPanel";

interface ChatBundleWorkspaceProps {
  calculators: CalculatorInfo[];
}

interface Plane2Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
}

function formatNum(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  if (Number.isInteger(val)) return String(val);
  return Number(val.toFixed(2)).toString();
}

export function ChatBundleWorkspace({ calculators }: ChatBundleWorkspaceProps) {
  const { locale, t, calcName } = useI18n();
  const [catalog, setCatalog] = useState<BundlesCatalogResponse | null>(null);
  const [liveStatus, setLiveStatus] = useState<LiveStatusResponse | null>(null);
  const [selectedBundleId, setSelectedBundleId] = useState<string>("afib_anticoag");
  const [selectedCalcs, setSelectedCalcs] = useState<string[]>([
    "cha2ds2_vasc",
    "has_bled",
    "cockcroft_gault_crcl",
  ]);
  const [patientNote, setPatientNote] = useState<string>("");
  const [endpointUrl, setEndpointUrl] = useState<string>("");
  const [modelId, setModelId] = useState<string>("");
  const [preset, setPreset] = useState<LivePresetName>("coverage");
  const [suggestLoading, setSuggestLoading] = useState(false);

  // Plane 1 bundle execution state
  const [bundleRunId, setBundleRunId] = useState<string | null>(null);
  const [runningBundle, setRunningBundle] = useState(false);
  const [runningCalcId, setRunningCalcId] = useState<string | null>(null);
  const [bundleError, setBundleError] = useState<string | null>(null);
  const [cards, setCards] = useState<CaseDetailResponse[]>([]);
  const [conflicts, setConflicts] = useState<CrossCardScalarConflict[]>([]);
  const [sharedMissing, setSharedMissing] = useState<SharedMissingScalarItem[]>([]);
  const [followUp, setFollowUp] = useState<FollowUpChecklistItem[]>([]);
  const [expandedCardId, setExpandedCardId] = useState<string | null>(null);
  const [activeFields, setActiveFields] = useState<string[]>([]);
  const [lockedFields, setLockedFields] = useState<string[]>([]);

  // BundleResumeDrawer drafts
  const [sharedDrafts, setSharedDrafts] = useState<
    Record<string, { value: string; unit: string }>
  >({});
  const [perCalcBoolDrafts, setPerCalcBoolDrafts] = useState<
    Record<string, Record<string, boolean>>
  >({});
  const [resumingBundle, setResumingBundle] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);

  // Export modal state
  const [exportOpen, setExportOpen] = useState(false);

  // Plane 2 opt-in commentary state (strictly isolated from Plane 1)
  const [commentaryOpen, setCommentaryOpen] = useState(false);
  const [deepThink, setDeepThink] = useState(false);
  const [commentaryMessages, setCommentaryMessages] = useState<Plane2Message[]>([]);
  const [commentaryInput, setCommentaryInput] = useState("");
  const [streamingCommentary, setStreamingCommentary] = useState(false);
  const [streamingMsgId, setStreamingMsgId] = useState<string | null>(null);
  const [commentaryError, setCommentaryError] = useState<string | null>(null);

  const bundleAbortRef = useRef<AbortController | null>(null);
  const commentaryAbortRef = useRef<AbortController | null>(null);

  const calculatorBySlug = useMemo(() => {
    const m = new Map<string, CalculatorInfo>();
    for (const c of calculators) m.set(c.slug, c);
    return m;
  }, [calculators]);

  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const [cat, st] = await Promise.all([fetchBundlesCatalog(), fetchLiveStatus()]);
        if (cancelled) return;
        setCatalog(cat);
        setLiveStatus(st);
        setEndpointUrl(st.default_endpoint_url);
        if (cat.bundles.length > 0) {
          setSelectedBundleId(cat.bundles[0].bundle_id);
          setSelectedCalcs([...cat.bundles[0].calculator_ids]);
        }
        if (st.sample_presets.length > 0) {
          setPatientNote((prev) => prev || st.sample_presets[0].patient_note);
        }
      } catch (err) {
        if (!cancelled) {
          setBundleError(err instanceof Error ? err.message : "Failed to load bundles catalog");
        }
      }
    }
    void boot();
    return () => {
      cancelled = true;
      bundleAbortRef.current?.abort();
      commentaryAbortRef.current?.abort();
    };
  }, []);

  const bundleTitle = (b: ClinicalBundlePreset): string => {
    if (locale === "uk") return b.title_uk;
    if (locale === "ru") return b.title_ru;
    return b.title_en;
  };

  const bundleNote = (b: ClinicalBundlePreset): string | null => {
    if (locale === "uk") return b.clinical_note_uk;
    if (locale === "ru") return b.clinical_note_ru;
    return b.clinical_note_en;
  };

  const activePreset = useMemo(
    () => catalog?.bundles.find((b) => b.bundle_id === selectedBundleId) ?? null,
    [catalog, selectedBundleId]
  );

  const handleSelectPreset = (b: ClinicalBundlePreset) => {
    setSelectedBundleId(b.bundle_id);
    setSelectedCalcs([...b.calculator_ids]);
  };

  const handleToggleCalc = (slug: string) => {
    const maxCalcs = catalog?.max_calculators ?? 6;
    setSelectedBundleId("custom");
    setSelectedCalcs((prev) => {
      if (prev.includes(slug)) {
        return prev.length > 1 ? prev.filter((c) => c !== slug) : prev;
      }
      if (prev.length >= maxCalcs) return prev;
      return [...prev, slug];
    });
  };

  const handleAutoSuggest = async () => {
    if (!patientNote.trim()) return;
    setSuggestLoading(true);
    try {
      const res = await postLiveSuggest(patientNote);
      const maxCalcs = catalog?.max_calculators ?? 6;
      const picked = res.suggestions
        .filter((s) => s.matched_count > 0)
        .slice(0, Math.min(4, maxCalcs))
        .map((s) => s.calculator_id);
      if (picked.length > 0) {
        setSelectedBundleId("custom");
        setSelectedCalcs(picked);
      }
    } catch {
      // ignore transient suggest errors
    } finally {
      setSuggestLoading(false);
    }
  };

  const handleStopBundle = () => {
    bundleAbortRef.current?.abort();
    bundleAbortRef.current = null;
    setRunningBundle(false);
    setRunningCalcId(null);
  };

  const handleRunBundle = useCallback(async () => {
    if (!patientNote.trim() || selectedCalcs.length === 0 || runningBundle) return;
    bundleAbortRef.current?.abort();
    commentaryAbortRef.current?.abort();

    const controller = new AbortController();
    bundleAbortRef.current = controller;

    setRunningBundle(true);
    setRunningCalcId(null);
    setBundleError(null);
    setResumeError(null);
    setCards([]);
    setConflicts([]);
    setSharedMissing([]);
    setFollowUp([]);
    setExpandedCardId(null);
    setSharedDrafts({});
    setPerCalcBoolDrafts({});
    setCommentaryOpen(false);
    setCommentaryMessages([]);
    setCommentaryError(null);

    try {
      await streamLiveBundle(
        {
          patient_note: patientNote,
          bundle_id: selectedBundleId === "custom" ? null : selectedBundleId,
          calculator_ids: selectedBundleId === "custom" ? selectedCalcs : null,
          backend: "openai_compat",
          preset,
          endpoint_url: endpointUrl || undefined,
          model_id: modelId || undefined,
        },
        (ev) => {
          if (ev.event === "bundle_started") {
            setBundleRunId(String(ev.data.bundle_run_id ?? ""));
          } else if (ev.event === "card_started") {
            setRunningCalcId(String(ev.data.calculator_id ?? ""));
          } else if (ev.event === "card_completed") {
            const detail = ev.data.detail as CaseDetailResponse | undefined;
            if (detail) {
              setCards((prev) => [
                ...prev.filter((c) => c.calculator_id !== detail.calculator_id),
                detail,
              ]);
            }
          } else if (ev.event === "bundle_completed") {
            setRunningCalcId(null);
            setConflicts((ev.data.conflicts as CrossCardScalarConflict[]) ?? []);
            const nextShared = (ev.data.shared_missing_scalars as SharedMissingScalarItem[]) ?? [];
            setSharedMissing(nextShared);
            setFollowUp((ev.data.follow_up_checklist as FollowUpChecklistItem[]) ?? []);
            setSharedDrafts((prev) => {
              const init: Record<string, { value: string; unit: string }> = { ...prev };
              for (const item of nextShared) {
                if (!init[item.concept_id]) {
                  init[item.concept_id] = {
                    value: "",
                    unit: item.canonical_unit ?? item.accepted_units[0] ?? "",
                  };
                }
              }
              return init;
            });
          } else if (ev.event === "bundle_error") {
            setBundleError(String(ev.data.message ?? "Bundle execution failed."));
          }
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setBundleError(err instanceof Error ? err.message : "Bundle stream failed.");
      }
    } finally {
      setRunningBundle(false);
      setRunningCalcId(null);
    }
  }, [patientNote, selectedCalcs, runningBundle, selectedBundleId, preset, endpointUrl, modelId]);

  const handleBundleResume = async () => {
    if (!bundleRunId) return;
    setResumingBundle(true);
    setResumeError(null);
    try {
      const sharedPayload: Record<string, unknown> = {};
      for (const item of sharedMissing) {
        const draft = sharedDrafts[item.concept_id];
        if (!draft || !draft.value.trim()) continue;
        if (item.value_type === "enum") {
          sharedPayload[item.concept_id] = draft.value;
        } else {
          const parsed = Number(draft.value);
          if (!Number.isFinite(parsed)) {
            setResumeError(`Invalid number for ${item.concept_id}`);
            setResumingBundle(false);
            return;
          }
          sharedPayload[item.concept_id] = {
            value: parsed,
            unit: draft.unit || item.canonical_unit || "dimensionless",
          };
        }
      }

      const perCalcPayload: Record<string, Record<string, unknown>> = {};
      for (const [calcId, fields] of Object.entries(perCalcBoolDrafts)) {
        if (Object.keys(fields).length > 0) {
          perCalcPayload[calcId] = { ...fields };
        }
      }

      if (
        Object.keys(sharedPayload).length === 0 &&
        Object.keys(perCalcPayload).length === 0
      ) {
        setResumingBundle(false);
        return;
      }

      const res = await postBundleResume({
        bundle_run_id: bundleRunId,
        shared_scalar_inputs: sharedPayload,
        per_calc_inputs: perCalcPayload,
        allow_overwrite_grounded: false,
      });
      setCards(res.cards);
      setConflicts(res.conflicts);
      setSharedMissing(res.shared_missing_scalars);
      setFollowUp(res.follow_up_checklist);
      setPerCalcBoolDrafts({});
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Bundle resume failed.";
      if (msg.toLowerCase().includes("not found") || msg.toLowerCase().includes("expired")) {
        setResumeError(t("cbResumeExpiredHint"));
      } else {
        setResumeError(msg);
      }
    } finally {
      setResumingBundle(false);
    }
  };

  const handleCardResume = async (
    calculatorId: string,
    operatorInputs: Record<string, unknown>,
    allowOverwriteGrounded: boolean
  ): Promise<boolean> => {
    if (!bundleRunId) return false;
    setResumingBundle(true);
    setResumeError(null);
    try {
      const res = await postBundleResume({
        bundle_run_id: bundleRunId,
        per_calc_inputs: { [calculatorId]: operatorInputs },
        allow_overwrite_grounded: allowOverwriteGrounded,
      });
      setCards(res.cards);
      setConflicts(res.conflicts);
      setSharedMissing(res.shared_missing_scalars);
      setFollowUp(res.follow_up_checklist);
      return true;
    } catch (err) {
      setResumeError(err instanceof Error ? err.message : "Card resume failed.");
      return false;
    } finally {
      setResumingBundle(false);
    }
  };

  const handleStopCommentary = () => {
    commentaryAbortRef.current?.abort();
    commentaryAbortRef.current = null;
    setStreamingCommentary(false);
    setStreamingMsgId(null);
  };

  const handleSendCommentary = async (customQuestion?: string) => {
    if (!bundleRunId || streamingCommentary) return;
    commentaryAbortRef.current?.abort();
    const controller = new AbortController();
    commentaryAbortRef.current = controller;

    const questionText = (customQuestion ?? commentaryInput).trim();
    const historyPayload: ChatHistoryTurn[] = commentaryMessages
      .filter((m) => m.content.trim().length > 0)
      .slice(-8)
      .map((m) => ({ role: m.role, content: m.content }));

    const nextMessages: Plane2Message[] = [...commentaryMessages];
    if (questionText) {
      nextMessages.push({
        id: `u_${Date.now()}`,
        role: "user",
        content: questionText,
      });
    }
    const assistantId = `a_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    nextMessages.push({
      id: assistantId,
      role: "assistant",
      content: "",
      reasoning: "",
    });

    setCommentaryOpen(true);
    setCommentaryMessages(nextMessages);
    if (!customQuestion) setCommentaryInput("");
    setCommentaryError(null);
    setStreamingCommentary(true);
    setStreamingMsgId(assistantId);

    try {
      await streamLiveCommentary(
        {
          bundle_run_id: bundleRunId,
          user_question: questionText || null,
          history: historyPayload,
          language: locale,
          deep_think: deepThink,
          reasoning_budget_tokens: deepThink ? 256 : 0,
          endpoint_url: endpointUrl || undefined,
          model_id: modelId || undefined,
        },
        (ev) => {
          if (ev.event === "reasoning_delta") {
            const delta = String(ev.data.delta ?? "");
            setCommentaryMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, reasoning: (m.reasoning ?? "") + delta } : m
              )
            );
          } else if (ev.event === "content_delta") {
            const delta = String(ev.data.delta ?? "");
            setCommentaryMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + delta } : m
              )
            );
          } else if (ev.event === "commentary_error") {
            setCommentaryError(String(ev.data.message ?? "Commentary stream failed."));
          }
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const msg = err instanceof Error ? err.message : "Commentary failed.";
        setCommentaryError(
          msg.toLowerCase().includes("not found") || msg.toLowerCase().includes("expired")
            ? t("cbResumeExpiredHint")
            : msg
        );
      }
    } finally {
      setStreamingCommentary(false);
      setStreamingMsgId(null);
    }
  };

  const unverifiedNotesText = useMemo(() => {
    const assistantParts = commentaryMessages
      .filter((m) => m.role === "assistant" && m.content.trim())
      .map((m) => m.content.trim());
    return assistantParts.join("\n\n");
  }, [commentaryMessages]);

  const missingBoolItems = useMemo(
    () => followUp.filter((item) => item.value_type === "bool" && item.concept_id === null),
    [followUp]
  );

  const expandedCard = useMemo(
    () => cards.find((c) => c.calculator_id === expandedCardId) ?? null,
    [cards, expandedCardId]
  );

  return (
    <div className="cb-workspace">
      <ExportSummaryModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        bundleRunId={bundleRunId}
        cards={cards}
        patientNote={patientNote}
        unverifiedNotes={unverifiedNotesText || null}
      />

      {/* Composer & Bundle Picker */}
      <section className="cb-composer" aria-label={t("modeChatBundles")}>
        <div className="cb-presets-row">
          <span className="cb-section-label mono">
            <Layers size={13} aria-hidden="true" /> {t("cbPresetsLabel")}
          </span>
          <div className="cb-chip-list">
            {(catalog?.bundles ?? []).map((b) => (
              <button
                key={b.bundle_id}
                type="button"
                className={`filter-chip${selectedBundleId === b.bundle_id ? " is-active" : ""}`}
                onClick={() => handleSelectPreset(b)}
              >
                {bundleTitle(b)}
              </button>
            ))}
            <button
              type="button"
              className="filter-chip cb-suggest-btn"
              disabled={suggestLoading || !patientNote.trim()}
              onClick={() => void handleAutoSuggest()}
            >
              <Wand2 size={12} aria-hidden="true" />
              <span>{t("cbAutoSuggestBtn")}</span>
            </button>
          </div>
        </div>

        {activePreset && bundleNote(activePreset) && (
          <div className="cb-clinical-note" role="note">
            <AlertTriangle size={13} aria-hidden="true" />
            <span>{bundleNote(activePreset)}</span>
          </div>
        )}

        <div className="cb-selected-row">
          <span className="cb-section-label mono">
            {t("cbSelectedCalcsLabel")} ({selectedCalcs.length}/{catalog?.max_calculators ?? 6} ·{" "}
            {t("cbMaxCalcsHint")}):
          </span>
          <div className="cb-selected-chips">
            {selectedCalcs.map((slug) => (
              <button
                key={slug}
                type="button"
                className="cb-calc-pill mono"
                onClick={() => handleToggleCalc(slug)}
                title="Click to remove"
              >
                {calcName(slug, slug)} ×
              </button>
            ))}
          </div>
        </div>

        <div className="cb-note-box">
          <textarea
            className="cb-note-textarea"
            rows={4}
            value={patientNote}
            placeholder={t("cbNotePlaceholder")}
            onChange={(e) => setPatientNote(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                void handleRunBundle();
              }
            }}
          />
          <div className="cb-composer-footer">
            <div className="cb-endpoint-meta mono">
              <span
                className={`cb-status-dot${liveStatus?.llama_server_reachable ? " is-ok" : ""}`}
                aria-hidden="true"
              />
              <input
                type="text"
                className="cb-inline-input mono"
                value={endpointUrl}
                onChange={(e) => setEndpointUrl(e.target.value)}
                aria-label="Endpoint URL"
                placeholder="http://127.0.0.1:8080"
              />
              <input
                type="text"
                className="cb-inline-input mono"
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                aria-label="Model ID"
                placeholder="model (optional)"
              />
              <select
                className="cb-inline-select mono"
                value={preset}
                onChange={(e) => setPreset(e.target.value as LivePresetName)}
                aria-label="Verification preset"
              >
                <option value="coverage">M3 (repair)</option>
                <option value="safety">M2 (0 repair)</option>
              </select>
            </div>

            <div className="cb-composer-actions">
              {runningBundle ? (
                <button type="button" className="btn-danger" onClick={handleStopBundle}>
                  <Square size={13} aria-hidden="true" />
                  <span>{t("cbStopBtn")}</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-primary"
                  disabled={!patientNote.trim() || selectedCalcs.length === 0}
                  onClick={() => void handleRunBundle()}
                >
                  <Play size={13} aria-hidden="true" />
                  <span>{t("cbRunBundleBtn")}</span>
                </button>
              )}
            </div>
          </div>
        </div>

        {bundleError && (
          <div className="export-error" role="alert">
            {bundleError}
          </div>
        )}
      </section>

      {/* Plane 1: Verified Gate 1-3 Cards & Deterministic Tools */}
      {(cards.length > 0 || runningBundle) && (
        <section className="cb-plane1-section" aria-label={t("cbVerifiedPlaneBadge")}>
          <header className="cb-plane-header">
            <span className="cb-plane-badge cb-plane-verified mono">
              <ShieldCheck size={14} aria-hidden="true" />
              {t("cbVerifiedPlaneBadge")}
            </span>
            <div className="cb-plane-actions">
              <button
                type="button"
                className="btn-secondary"
                disabled={cards.length === 0 || runningBundle}
                onClick={() => setExportOpen(true)}
              >
                <FileText size={14} aria-hidden="true" />
                <span>{t("cbExportBtn")}</span>
              </button>
              {!commentaryOpen && (
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={cards.length === 0 || runningBundle || !bundleRunId}
                  onClick={() => void handleSendCommentary()}
                >
                  <MessageSquare size={14} aria-hidden="true" />
                  <span>{t("cbDiscussStartBtn")}</span>
                </button>
              )}
            </div>
          </header>

          {conflicts.length > 0 && (
            <div className="cb-conflict-banner" role="alert">
              <AlertTriangle size={15} aria-hidden="true" />
              <div>
                <strong>{t("cbConflictTitle")}</strong>
                <ul>
                  {conflicts.map((c) => (
                    <li key={c.concept_id} className="mono">
                      {c.message}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          {/* Streaming Plane 1 Cards Grid */}
          <div className="cb-cards-grid">
            {cards.map((card) => {
              const isExpanded = expandedCardId === card.calculator_id;
              return (
                <article
                  key={card.calculator_id}
                  className={`cb-card cb-card-${card.outcome.toLowerCase()}${isExpanded ? " is-selected" : ""}`}
                >
                  <div className="cb-card-top">
                    <span className={`status-badge status-${card.outcome.toLowerCase()}`}>
                      {card.outcome === "ANSWERED" && <CheckCircle2 size={12} aria-hidden="true" />}
                      {card.outcome === "PARTIAL" && <AlertTriangle size={12} aria-hidden="true" />}
                      {card.outcome === "ABSTAIN" && <ShieldOff size={12} aria-hidden="true" />}
                      {card.outcome}
                    </span>
                    <span className="mono muted">{card.calculator_id}</span>
                  </div>
                  <h3 className="cb-card-title">
                    {calcName(card.calculator_id, card.calculator_id)}
                  </h3>
                  <div className="cb-card-score mono">
                    {card.calculated_answer !== null ? (
                      <strong>{formatNum(card.calculated_answer)}</strong>
                    ) : card.answer_bounds ? (
                      <span>
                        {formatNum(card.provisional_answer)}{" "}
                        <small className="muted">
                          [{formatNum(card.answer_bounds.min)} .. {formatNum(card.answer_bounds.max)}]
                        </small>
                      </span>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </div>
                  <div className="cb-card-meta mono muted">
                    <span>
                      {card.verified_spans.length} spans · {card.unmentioned_fields.length} missing
                    </span>
                  </div>
                  <button
                    type="button"
                    className="cb-card-inspect-btn"
                    onClick={() =>
                      setExpandedCardId((prev) =>
                        prev === card.calculator_id ? null : card.calculator_id
                      )
                    }
                  >
                    {isExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                    <span>{isExpanded ? t("cbHideCardBtn") : t("cbInspectCardBtn")}</span>
                  </button>
                </article>
              );
            })}

            {runningBundle && runningCalcId && (
              <article className="cb-card cb-card-loading" aria-live="polite">
                <div className="cb-card-top">
                  <span className="pill pill-muted mono">{runningCalcId}</span>
                </div>
                <p className="muted mono">{t("cbRunningCard")}</p>
              </article>
            )}
          </div>

          {/* Expanded Full EvidenceNoteViewer + VerificationPanel for selected card */}
          {expandedCard && (
            <div className="cb-expanded-detail">
              <EvidenceNoteViewer
                detail={expandedCard}
                calculator={calculatorBySlug.get(expandedCard.calculator_id)}
                activeFields={activeFields}
                lockedFields={lockedFields}
                onHoverFields={setActiveFields}
                onSelectFields={setLockedFields}
              />
              <VerificationPanel
                detail={expandedCard}
                calculator={calculatorBySlug.get(expandedCard.calculator_id)}
                activeFields={activeFields}
                lockedFields={lockedFields}
                isOverridden={false}
                submittingResume={resumingBundle}
                resumeError={resumeError}
                onHoverFields={setActiveFields}
                onSelectFields={setLockedFields}
                onResume={(inputs, allowOverwrite) =>
                  handleCardResume(expandedCard.calculator_id, inputs, allowOverwrite)
                }
                onResetReplay={() => {}}
              />
            </div>
          )}

          {/* Shared Scalar & Missing Criteria BundleResumeDrawer (0 ms · 0 LLM) */}
          {(sharedMissing.length > 0 || missingBoolItems.length > 0) && (
            <div className="cb-resume-drawer">
              <header className="cb-drawer-header">
                <span className="mono">
                  <Sparkles size={13} aria-hidden="true" /> {t("cbResumeDrawerTitle")}
                </span>
              </header>

              {resumeError && (
                <div className="export-error" role="alert">
                  {resumeError}
                </div>
              )}

              <div className="cb-resume-grid">
                {sharedMissing.map((item) => {
                  const draft = sharedDrafts[item.concept_id] ?? {
                    value: "",
                    unit: item.canonical_unit ?? item.accepted_units[0] ?? "",
                  };
                  return (
                    <div key={item.concept_id} className="cb-resume-field">
                      <label className="mono">
                        <strong>{item.concept_id}</strong>{" "}
                        <span className="muted">[{item.calculator_ids.join(", ")}]</span>
                      </label>
                      {item.qualifier_en && (
                        <small className="muted">{item.qualifier_en}</small>
                      )}
                      {item.value_type === "enum" ? (
                        <select
                          className="cb-inline-select"
                          value={draft.value}
                          onChange={(e) =>
                            setSharedDrafts((prev) => ({
                              ...prev,
                              [item.concept_id]: { value: e.target.value, unit: "" },
                            }))
                          }
                        >
                          <option value="">—</option>
                          {item.enum_values.map((v) => (
                            <option key={v} value={v}>
                              {v}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <div className="cb-scalar-inputs">
                          <input
                            type="number"
                            step="any"
                            className="cb-inline-input mono"
                            placeholder="value"
                            value={draft.value}
                            onChange={(e) =>
                              setSharedDrafts((prev) => ({
                                ...prev,
                                [item.concept_id]: { ...draft, value: e.target.value },
                              }))
                            }
                          />
                          <select
                            className="cb-inline-select mono"
                            value={draft.unit}
                            onChange={(e) =>
                              setSharedDrafts((prev) => ({
                                ...prev,
                                [item.concept_id]: { ...draft, unit: e.target.value },
                              }))
                            }
                          >
                            {(item.accepted_units.length > 0
                              ? item.accepted_units
                              : [item.canonical_unit ?? "dimensionless"]
                            ).map((u) => (
                              <option key={u} value={u}>
                                {u}
                              </option>
                            ))}
                          </select>
                        </div>
                      )}
                    </div>
                  );
                })}

                {missingBoolItems.map((item) => {
                  const calcId = item.calculator_ids[0];
                  const val = perCalcBoolDrafts[calcId]?.[item.field_name];
                  return (
                    <div key={`${calcId}:${item.field_name}`} className="cb-resume-field">
                      <span className="mono">
                        <strong>{item.field_name}</strong>{" "}
                        <span className="muted">[{calcId}]</span>
                      </span>
                      <div className="cb-bool-toggle-row">
                        <button
                          type="button"
                          className={`filter-chip${val === false ? " is-active" : ""}`}
                          onClick={() =>
                            setPerCalcBoolDrafts((prev) => ({
                              ...prev,
                              [calcId]: { ...(prev[calcId] ?? {}), [item.field_name]: false },
                            }))
                          }
                        >
                          {t("boolFalse")}
                        </button>
                        <button
                          type="button"
                          className={`filter-chip${val === true ? " is-active" : ""}`}
                          onClick={() =>
                            setPerCalcBoolDrafts((prev) => ({
                              ...prev,
                              [calcId]: { ...(prev[calcId] ?? {}), [item.field_name]: true },
                            }))
                          }
                        >
                          {t("boolTrue")}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="cb-drawer-footer">
                <button
                  type="button"
                  className="btn-primary"
                  disabled={resumingBundle}
                  onClick={() => void handleBundleResume()}
                >
                  <CheckCircle2 size={14} aria-hidden="true" />
                  <span>{t("cbResumeApplyBtn")}</span>
                </button>
              </div>
            </div>
          )}

          {/* Deterministic 0ms Follow-Up Checklist */}
          <div className="cb-followup-box">
            <h3 className="cb-followup-title mono">{t("cbFollowUpTitle")}</h3>
            {followUp.length === 0 ? (
              <p className="muted">{t("cbFollowUpEmpty")}</p>
            ) : (
              <ul className="cb-followup-list">
                {followUp.map((item) => (
                  <li key={`${item.concept_id ?? item.calculator_ids.join(",")}:${item.field_name}`}>
                    <span className="mono">
                      <strong>{item.field_name}</strong>
                      {item.canonical_unit ? ` (${item.canonical_unit})` : ""} [
                      {item.calculator_ids.join(", ")}]
                    </span>
                    <span className="muted"> — {item.description}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>
      )}

      {/* Plane 2: Opt-In Unverified AI Commentary (Visually & Architecturally Isolated) */}
      {commentaryOpen && (
        <section className="cb-plane2-section" aria-label={t("cbDiscussTitle")}>
          <header className="cb-plane-header">
            <span className="cb-plane-badge cb-plane-unverified mono">
              <AlertTriangle size={14} aria-hidden="true" />
              {t("cbUnverifiedPlaneBadge")}
            </span>
            <label className="cb-deep-think-toggle mono">
              <input
                type="checkbox"
                checked={deepThink}
                onChange={(e) => setDeepThink(e.target.checked)}
              />
              <Brain size={13} aria-hidden="true" />
              <span>{t("cbDeepThinkLabel")}</span>
            </label>
          </header>

          <p className="cb-plane2-notice muted">{t("cbPlane2Notice")}</p>

          {commentaryError && (
            <div className="export-error" role="alert">
              {commentaryError}
            </div>
          )}

          <div className="cb-chat-thread">
            {commentaryMessages.map((msg) => (
              <div key={msg.id} className={`cb-chat-msg cb-chat-${msg.role}`}>
                {msg.role === "assistant" && msg.reasoning && msg.reasoning.trim() && (
                  <details className="cb-thought-details">
                    <summary className="cb-thought-summary mono">
                      {t("cbThoughtAccordion")}
                    </summary>
                    <pre className="cb-thought-pre mono">{msg.reasoning}</pre>
                  </details>
                )}
                <div className="cb-chat-content">
                  {msg.content || (streamingCommentary && streamingMsgId === msg.id ? "…" : "")}
                </div>
              </div>
            ))}
          </div>

          <div className="cb-chat-composer">
            <input
              type="text"
              className="cb-chat-input"
              value={commentaryInput}
              placeholder={t("cbDiscussPlaceholder")}
              onChange={(e) => setCommentaryInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSendCommentary();
                }
              }}
            />
            {streamingCommentary ? (
              <button type="button" className="btn-danger" onClick={handleStopCommentary}>
                <Square size={13} aria-hidden="true" />
                <span>{t("cbStopBtn")}</span>
              </button>
            ) : (
              <button
                type="button"
                className="btn-secondary"
                disabled={!commentaryInput.trim()}
                onClick={() => void handleSendCommentary()}
              >
                <Send size={13} aria-hidden="true" />
                <span>{t("cbDiscussSendBtn")}</span>
              </button>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
