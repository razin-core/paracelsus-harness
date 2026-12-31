import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  Layers,
  MessageSquare,
  Play,
  RotateCcw,
  ShieldCheck,
  Square,
  Wand2,
} from "lucide-react";
import {
  fetchBundlesCatalog,
  postBundleResume,
  postExportSummary,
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
  LiveSamplePreset,
  SharedMissingScalarItem,
  TurnProgressEvent,
} from "../types/api";
import { CalculatorPicker } from "./CalculatorPicker";
import { EvidenceNoteViewer } from "./EvidenceNoteViewer";
import type { EngineSettingsState } from "./SettingsPopover";
import { VerificationPanel } from "./VerificationPanel";
import { WorkspacePlane1Cards } from "./WorkspacePlane1Cards";
import { WorkspacePlane2Chat, type Plane2Message } from "./WorkspacePlane2Chat";
import { WorkspaceResumeDrawer } from "./WorkspaceResumeDrawer";
import {
  clearPersistedWorkspace,
  loadPersistedWorkspace,
  savePersistedWorkspace,
} from "../utils/storage";

export interface WorkspaceExportContext {
  bundleRunId: string | null;
  cards: CaseDetailResponse[];
  patientNote: string;
  unverifiedNotes: string | null;
}

interface ChatBundleWorkspaceProps {
  calculators: CalculatorInfo[];
  settings: EngineSettingsState;
  deepThink: boolean;
  onChangeDeepThink: (next: boolean) => void;
  samplePresets: LiveSamplePreset[];
  onExportContextChange: (ctx: WorkspaceExportContext) => void;
  onInspectInAudit: (card: CaseDetailResponse) => void;
}

export function ChatBundleWorkspace({
  calculators,
  settings,
  deepThink,
  onChangeDeepThink,
  samplePresets,
  onExportContextChange,
  onInspectInAudit,
}: ChatBundleWorkspaceProps) {
  const { locale, t, calcName } = useI18n();
  const initialWs = useMemo(() => loadPersistedWorkspace(), []);
  const hadPersistedWorkspaceRef = useRef<boolean>(initialWs !== null);

  const [catalog, setCatalog] = useState<BundlesCatalogResponse | null>(null);
  const [selectedBundleId, setSelectedBundleId] = useState<string>(
    initialWs?.selectedBundleId ?? "afib_anticoag"
  );
  const [selectedCalcs, setSelectedCalcs] = useState<string[]>(
    initialWs && initialWs.selectedCalcs.length > 0
      ? initialWs.selectedCalcs
      : ["cha2ds2_vasc", "has_bled", "cockcroft_gault_crcl"]
  );
  const [patientNote, setPatientNote] = useState<string>(initialWs?.patientNote ?? "");
  const [noteViewMode, setNoteViewMode] = useState<"edit" | "spans">(
    initialWs?.noteViewMode ?? "edit"
  );
  const [suggestLoading, setSuggestLoading] = useState(false);

  // Plane 1 bundle execution state (ephemeral flags ALWAYS reset to false on reload)
  const [bundleRunId, setBundleRunId] = useState<string | null>(
    initialWs?.bundleRunId ?? null
  );
  const [runningBundle, setRunningBundle] = useState(false);
  const [runningCalcId, setRunningCalcId] = useState<string | null>(null);
  const [turnProgress, setTurnProgress] = useState<TurnProgressEvent | null>(null);
  const [bundleError, setBundleError] = useState<string | null>(null);
  const [cards, setCards] = useState<CaseDetailResponse[]>(initialWs?.cards ?? []);
  const [conflicts, setConflicts] = useState<CrossCardScalarConflict[]>(
    initialWs?.conflicts ?? []
  );
  const [sharedMissing, setSharedMissing] = useState<SharedMissingScalarItem[]>(
    initialWs?.sharedMissing ?? []
  );
  const [followUp, setFollowUp] = useState<FollowUpChecklistItem[]>(
    initialWs?.followUp ?? []
  );
  const [selectedCardId, setSelectedCardId] = useState<string | null>(
    initialWs?.selectedCardId ?? null
  );
  const [expandedCardId, setExpandedCardId] = useState<string | null>(
    initialWs?.expandedCardId ?? null
  );
  const [activeFields, setActiveFields] = useState<string[]>([]);
  const [lockedFields, setLockedFields] = useState<string[]>([]);
  const [copiedMd, setCopiedMd] = useState(false);

  // Resume drawer drafts (strictly empty by default -> 3-state '— | No | Yes', zero fail-open)
  const [sharedDrafts, setSharedDrafts] = useState<
    Record<string, { value: string; unit: string }>
  >(initialWs?.sharedDrafts ?? {});
  const [perCalcBoolDrafts, setPerCalcBoolDrafts] = useState<
    Record<string, Record<string, boolean>>
  >(initialWs?.perCalcBoolDrafts ?? {});
  const [resumingBundle, setResumingBundle] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);

  // Plane 2 opt-in commentary state (strictly isolated from Plane 1)
  const [commentaryOpen, setCommentaryOpen] = useState(initialWs?.commentaryOpen ?? false);
  const [commentaryMessages, setCommentaryMessages] = useState<Plane2Message[]>(
    initialWs?.commentaryMessages ?? []
  );
  const [commentaryInput, setCommentaryInput] = useState("");
  const [streamingCommentary, setStreamingCommentary] = useState(false);
  const [streamingMsgId, setStreamingMsgId] = useState<string | null>(null);
  const [commentaryError, setCommentaryError] = useState<string | null>(null);

  const bundleAbortRef = useRef<AbortController | null>(null);
  const commentaryAbortRef = useRef<AbortController | null>(null);
  const notePersistTimerRef = useRef<number | null>(null);

  const calculatorBySlug = useMemo(() => {
    const m = new Map<string, CalculatorInfo>();
    for (const c of calculators) m.set(c.slug, c);
    return m;
  }, [calculators]);

  useEffect(() => {
    let cancelled = false;
    fetchBundlesCatalog()
      .then((cat) => {
        if (cancelled) return;
        setCatalog(cat);
        if (cat.bundles.length > 0 && !hadPersistedWorkspaceRef.current) {
          setSelectedBundleId(cat.bundles[0].bundle_id);
          setSelectedCalcs([...cat.bundles[0].calculator_ids]);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setBundleError(err instanceof Error ? err.message : "Failed to load bundles catalog");
        }
      });
    return () => {
      cancelled = true;
      bundleAbortRef.current?.abort();
      commentaryAbortRef.current?.abort();
      if (notePersistTimerRef.current !== null) {
        window.clearTimeout(notePersistTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (samplePresets.length > 0 && !hadPersistedWorkspaceRef.current) {
      setPatientNote((prev) => prev || samplePresets[0].patient_note);
    }
  }, [samplePresets]);

  // Immediate sessionStorage persistence for structural state (cards, chat, drafts, bundleRunId)
  const latestNoteRef = useRef(patientNote);
  latestNoteRef.current = patientNote;
  const latestSharedDraftsRef = useRef(sharedDrafts);
  latestSharedDraftsRef.current = sharedDrafts;

  const persistWorkspaceNow = useCallback(
    (noteOverride?: string, sharedDraftsOverride?: Record<string, { value: string; unit: string }>) => {
      savePersistedWorkspace({
        selectedBundleId,
        selectedCalcs,
        patientNote: noteOverride ?? latestNoteRef.current,
        noteViewMode,
        bundleRunId,
        cards,
        conflicts,
        sharedMissing,
        followUp,
        selectedCardId,
        expandedCardId,
        sharedDrafts: sharedDraftsOverride ?? latestSharedDraftsRef.current,
        perCalcBoolDrafts,
        commentaryOpen,
        commentaryMessages,
      });
    },
    [
      selectedBundleId,
      selectedCalcs,
      noteViewMode,
      bundleRunId,
      cards,
      conflicts,
      sharedMissing,
      followUp,
      selectedCardId,
      expandedCardId,
      perCalcBoolDrafts,
      commentaryOpen,
      commentaryMessages,
    ]
  );

  useEffect(() => {
    persistWorkspaceNow();
  }, [persistWorkspaceNow]);

  // Debounced (~250ms) sessionStorage persistence for typing in note / scalar drafts
  useEffect(() => {
    if (notePersistTimerRef.current !== null) {
      window.clearTimeout(notePersistTimerRef.current);
    }
    notePersistTimerRef.current = window.setTimeout(() => {
      notePersistTimerRef.current = null;
      persistWorkspaceNow(patientNote, sharedDrafts);
    }, 250);
    return () => {
      if (notePersistTimerRef.current !== null) {
        window.clearTimeout(notePersistTimerRef.current);
        notePersistTimerRef.current = null;
      }
    };
  }, [patientNote, sharedDrafts, persistWorkspaceNow]);

  // Guard accidental reload / tab close STRICTLY while an SSE stream is active
  useEffect(() => {
    if (!runningBundle && !streamingCommentary) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => {
      window.removeEventListener("beforeunload", onBeforeUnload);
    };
  }, [runningBundle, streamingCommentary]);

  const handleClearSession = () => {
    bundleAbortRef.current?.abort();
    commentaryAbortRef.current?.abort();
    bundleAbortRef.current = null;
    commentaryAbortRef.current = null;
    if (notePersistTimerRef.current !== null) {
      window.clearTimeout(notePersistTimerRef.current);
      notePersistTimerRef.current = null;
    }
    clearPersistedWorkspace();
    hadPersistedWorkspaceRef.current = true;
    setRunningBundle(false);
    setRunningCalcId(null);
    setTurnProgress(null);
    setStreamingCommentary(false);
    setStreamingMsgId(null);
    setResumingBundle(false);
    setPatientNote("");
    setNoteViewMode("edit");
    setBundleRunId(null);
    setBundleError(null);
    setResumeError(null);
    setCommentaryError(null);
    setCards([]);
    setConflicts([]);
    setSharedMissing([]);
    setFollowUp([]);
    setSelectedCardId(null);
    setExpandedCardId(null);
    setActiveFields([]);
    setLockedFields([]);
    setSharedDrafts({});
    setPerCalcBoolDrafts({});
    setCommentaryOpen(false);
    setCommentaryMessages([]);
    setCommentaryInput("");
  };

  const unverifiedNotesText = useMemo(() => {
    const parts = commentaryMessages
      .filter((m) => m.role === "assistant" && m.content.trim())
      .map((m) => m.content.trim());
    return parts.join("\n\n");
  }, [commentaryMessages]);

  useEffect(() => {
    onExportContextChange({
      bundleRunId,
      cards,
      patientNote,
      unverifiedNotes: unverifiedNotesText || null,
    });
  }, [bundleRunId, cards, patientNote, unverifiedNotesText, onExportContextChange]);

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
    setTurnProgress(null);
  };

  const handleRunBundle = useCallback(async () => {
    if (!patientNote.trim() || selectedCalcs.length === 0 || runningBundle) return;
    bundleAbortRef.current?.abort();
    commentaryAbortRef.current?.abort();

    const controller = new AbortController();
    bundleAbortRef.current = controller;

    setRunningBundle(true);
    setRunningCalcId(null);
    setTurnProgress(null);
    setBundleError(null);
    setResumeError(null);
    setCards([]);
    setConflicts([]);
    setSharedMissing([]);
    setFollowUp([]);
    setSelectedCardId(null);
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
          backend: settings.backend,
          preset: settings.preset,
          temporal_mode: settings.temporalMode,
          endpoint_url:
            settings.backend === "openai_compat" ? settings.endpointUrl || undefined : undefined,
          model_id:
            settings.backend === "openai_compat" ? settings.modelId || undefined : undefined,
          litert_model_path:
            settings.backend === "litert" ? settings.litertModelPath || undefined : undefined,
          litert_device: settings.backend === "litert" ? settings.litertDevice : undefined,
          litert_max_num_tokens:
            settings.backend === "litert" && settings.litertMaxNumTokens !== null
              ? settings.litertMaxNumTokens
              : undefined,
        },
        (ev) => {
          if (ev.event === "bundle_started") {
            setBundleRunId(String(ev.data.bundle_run_id ?? ""));
          } else if (ev.event === "card_started") {
            setRunningCalcId(String(ev.data.calculator_id ?? ""));
            setTurnProgress(null);
          } else if (ev.event === "card_completed") {
            setTurnProgress(null);
            const detail = ev.data.detail as CaseDetailResponse | undefined;
            if (detail) {
              setCards((prev) => [
                ...prev.filter((c) => c.calculator_id !== detail.calculator_id),
                detail,
              ]);
              setSelectedCardId((prev) => prev ?? detail.calculator_id);
            }
          } else if (ev.event === "bundle_completed") {
            setRunningCalcId(null);
            setTurnProgress(null);
            setNoteViewMode("spans");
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
            if (ev.data.code === "engine_busy") {
              setBundleError(t("cbPlane2EngineBusy"));
            } else {
              setBundleError(String(ev.data.message ?? "Bundle execution failed."));
            }
          }
        },
        controller.signal,
        {
          onTurnProgress: (tp) => {
            setTurnProgress(tp);
          },
        }
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setBundleError(err instanceof Error ? err.message : "Bundle stream failed.");
      }
    } finally {
      setRunningBundle(false);
      setRunningCalcId(null);
      setTurnProgress(null);
    }
  }, [patientNote, selectedCalcs, runningBundle, selectedBundleId, settings]);

  const handleChangeBoolDraft = (calcId: string, fieldName: string, next: boolean | undefined) => {
    setPerCalcBoolDrafts((prev) => {
      const calcMap = { ...(prev[calcId] ?? {}) };
      if (next === undefined) {
        delete calcMap[fieldName];
      } else {
        calcMap[fieldName] = next;
      }
      const nextAll = { ...prev };
      if (Object.keys(calcMap).length === 0) {
        delete nextAll[calcId];
      } else {
        nextAll[calcId] = calcMap;
      }
      return nextAll;
    });
  };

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
        setResumeError(t("resumeNeedOneError"));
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
      const msg = err instanceof Error ? err.message : "Card resume failed.";
      if (
        msg.toLowerCase().includes("not found") ||
        msg.toLowerCase().includes("expired") ||
        msg.includes("404")
      ) {
        setResumeError(t("cbResumeExpiredHint"));
      } else {
        setResumeError(msg);
      }
      return false;
    } finally {
      setResumingBundle(false);
    }
  };

  const handleQuickCopyMd = async () => {
    if (cards.length === 0) return;
    const fallbackPayload = {
      case_outputs: cards.map((c) => c.output),
      patient_note: patientNote,
      format: "markdown" as const,
      language: locale,
      redact: true,
      include_unverified_notes: false,
    };
    try {
      let resp;
      if (bundleRunId) {
        try {
          resp = await postExportSummary({
            bundle_run_id: bundleRunId,
            format: "markdown",
            language: locale,
            redact: true,
            include_unverified_notes: false,
          });
        } catch {
          resp = await postExportSummary(fallbackPayload);
        }
      } else {
        resp = await postExportSummary(fallbackPayload);
      }
      await navigator.clipboard.writeText(resp.content);
      setCopiedMd(true);
      window.setTimeout(() => setCopiedMd(false), 1800);
    } catch {
      // ignore clipboard errors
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

    const isLitert = settings.backend === "litert";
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
          deep_think: isLitert ? false : deepThink,
          reasoning_budget_tokens: isLitert ? 0 : deepThink ? 256 : 0,
          backend: settings.backend,
          endpoint_url: isLitert ? undefined : settings.endpointUrl || undefined,
          model_id: isLitert ? undefined : settings.modelId || undefined,
          backend_profile:
            isLitert || settings.backendProfile === "auto"
              ? undefined
              : settings.backendProfile,
          litert_model_path: isLitert ? settings.litertModelPath || undefined : undefined,
          litert_device: isLitert ? settings.litertDevice : undefined,
          litert_max_num_tokens:
            isLitert && settings.litertMaxNumTokens !== null
              ? settings.litertMaxNumTokens
              : undefined,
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
        const typedErr = err as Error & { status?: number; code?: string };
        const msg = typedErr instanceof Error ? typedErr.message : "Commentary failed.";
        if (typedErr.status === 409 || typedErr.code === "engine_busy") {
          setCommentaryMessages((prev) => prev.filter((m) => m.id !== assistantId));
          setCommentaryError(t("cbPlane2EngineBusy"));
        } else if (
          typedErr.status === 404 ||
          msg.toLowerCase().includes("not found") ||
          msg.toLowerCase().includes("expired")
        ) {
          // Preserve all previously restored cards & chat messages on server restart (404)
          setCommentaryMessages((prev) => prev.filter((m) => m.id !== assistantId));
          setCommentaryError(t("cbResumeExpiredHint"));
        } else {
          setCommentaryMessages((prev) => prev.filter((m) => m.id !== assistantId));
          setCommentaryError(msg);
        }
      }
    } finally {
      setStreamingCommentary(false);
      setStreamingMsgId(null);
    }
  };

  const missingBoolItems = useMemo(
    () => followUp.filter((item) => item.value_type === "bool" && item.concept_id === null),
    [followUp]
  );

  const selectedCard = useMemo(
    () => cards.find((c) => c.calculator_id === selectedCardId) ?? cards[0] ?? null,
    [cards, selectedCardId]
  );

  const expandedCard = useMemo(
    () => cards.find((c) => c.calculator_id === expandedCardId) ?? null,
    [cards, expandedCardId]
  );

  const addCalcLabel = t("cbAddCalcBtn").replace("{count}", String(calculators.length || 39));

  return (
    <div className="ws-layout">
      {/* Left Sticky Column (40% Desktop / Full-width top on Mobile) */}
      <section className="ws-left-col" aria-label={t("modeWorkspace")}>
        <div className="cb-composer">
          <div className="ws-note-header">
            <div className="mode-toggle" role="group" aria-label="Note view mode">
              <button
                type="button"
                data-testid="note-tab-edit"
                className={`mode-btn${noteViewMode === "edit" ? " is-active" : ""}`}
                onClick={() => setNoteViewMode("edit")}
              >
                {t("noteTabEdit")}
              </button>
              <button
                type="button"
                data-testid="note-tab-spans"
                disabled={!selectedCard}
                className={`mode-btn${noteViewMode === "spans" && selectedCard ? " is-active" : ""}`}
                onClick={() => setNoteViewMode("spans")}
              >
                {t("noteTabSpans")}
              </button>
            </div>

            {samplePresets.length > 0 && noteViewMode === "edit" && (
              <select
                className="cb-inline-select ws-sample-select"
                value=""
                aria-label={t("cbSamplePlaceholder")}
                onChange={(e) => {
                  const found = samplePresets.find((p) => p.case_id === e.target.value);
                  if (found) {
                    setPatientNote(found.patient_note);
                  }
                }}
              >
                <option value="">{t("cbSamplePlaceholder")}</option>
                {samplePresets.map((p) => (
                  <option key={p.case_id} value={p.case_id}>
                    {p.label}
                  </option>
                ))}
              </select>
            )}
          </div>

          {noteViewMode === "spans" && selectedCard ? (
            <div className="ws-spans-embed">
              <EvidenceNoteViewer
                detail={selectedCard}
                calculator={calculatorBySlug.get(selectedCard.calculator_id)}
                activeFields={activeFields}
                lockedFields={lockedFields}
                onHoverFields={setActiveFields}
                onSelectFields={setLockedFields}
              />
            </div>
          ) : (
            <textarea
              className="cb-note-textarea"
              rows={6}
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
          )}

          <div className="cb-presets-row">
            <span className="cb-section-label mono">
              <Layers size={12} aria-hidden="true" /> {t("cbPresetsLabel")}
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
              <CalculatorPicker
                calculators={calculators}
                selectedSlugs={selectedCalcs}
                maxSelected={catalog?.max_calculators ?? 6}
                onToggleSlug={handleToggleCalc}
                triggerLabel={addCalcLabel}
              />
            </div>
          </div>

          <div className="cb-composer-footer">
            <span className="mono muted ws-calcs-count">
              {selectedCalcs.length}/{catalog?.max_calculators ?? 6} · {t("cbMaxCalcsHint")}
            </span>
            <div className="cb-composer-actions">
              {(patientNote.trim() || cards.length > 0 || commentaryMessages.length > 0) && (
                <button
                  type="button"
                  className="btn-secondary btn-compact"
                  data-testid="workspace-clear-btn"
                  title={t("wsClearSessionTitle")}
                  onClick={handleClearSession}
                >
                  <RotateCcw size={12} aria-hidden="true" />
                  <span>{t("wsClearSessionBtn")}</span>
                </button>
              )}
              {runningBundle ? (
                <button
                  type="button"
                  className="btn-danger"
                  data-testid="plane1-stop-btn"
                  onClick={handleStopBundle}
                >
                  <Square size={13} aria-hidden="true" />
                  <span>{t("cbStopBtn")}</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-primary"
                  data-testid="plane1-run-btn"
                  disabled={!patientNote.trim() || selectedCalcs.length === 0}
                  onClick={() => void handleRunBundle()}
                >
                  <Play size={13} aria-hidden="true" />
                  <span>{t("cbRunBundleBtn")}</span>
                </button>
              )}
            </div>
          </div>

          {bundleError && (
            <div className="export-error" role="alert">
              {bundleError}
            </div>
          )}
        </div>
      </section>

      {/* Right Column (60% Desktop / Stacked below on Mobile): Plane 1 + Plane 2 */}
      <section className="ws-right-col">
        {cards.length === 0 && !runningBundle ? (
          <div className="ws-empty-card">
            <ShieldCheck size={20} className="ws-empty-icon" aria-hidden="true" />
            <h2 className="ws-empty-title">{t("liveEmptyTitle")}</h2>
            <p className="muted ws-empty-body">{t("liveEmptyBody")}</p>
          </div>
        ) : (
          <section
            className="cb-plane1-section"
            aria-label={t("cbVerifiedPlaneBadge")}
            data-testid="plane1-container"
          >
            <header className="cb-plane-header">
              <span className="cb-plane-badge cb-plane-verified mono">
                <ShieldCheck size={14} aria-hidden="true" />
                {t("cbVerifiedPlaneBadge")}
              </span>
              <div className="cb-plane-actions">
                <button
                  type="button"
                  className="btn-secondary btn-compact"
                  disabled={cards.length === 0 || runningBundle}
                  onClick={() => void handleQuickCopyMd()}
                >
                  {copiedMd ? <Check size={13} /> : <Copy size={13} />}
                  <span>{copiedMd ? t("expCopiedBtn") : t("cbCopyMdBtn")}</span>
                </button>
                {!commentaryOpen && (
                  <button
                    type="button"
                    className="btn-secondary btn-compact"
                    data-testid="plane2-start-btn"
                    disabled={cards.length === 0 || runningBundle || !bundleRunId}
                    onClick={() => setCommentaryOpen(true)}
                  >
                    <MessageSquare size={13} aria-hidden="true" />
                    <span>{t("cbDiscussStartBtn")}</span>
                  </button>
                )}
              </div>
            </header>

            {conflicts.length > 0 && (
              <div
                className="cb-conflict-banner"
                role="alert"
                data-testid="cross-card-conflict-banner"
              >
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

            <WorkspacePlane1Cards
              cards={cards}
              selectedCardId={selectedCard?.calculator_id ?? null}
              expandedCardId={expandedCardId}
              runningBundle={runningBundle}
              runningCalcId={runningCalcId}
              turnProgress={turnProgress}
              onSelectCard={(calcId) => {
                setSelectedCardId(calcId);
                setActiveFields([]);
                setLockedFields([]);
              }}
              onToggleExpandCard={(calcId) =>
                setExpandedCardId((prev) => (prev === calcId ? null : calcId))
              }
              onInspectInAudit={onInspectInAudit}
            />

            {expandedCard && (
              <div className="cb-expanded-detail-single">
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

            <WorkspaceResumeDrawer
              sharedMissing={sharedMissing}
              missingBoolItems={missingBoolItems}
              sharedDrafts={sharedDrafts}
              perCalcBoolDrafts={perCalcBoolDrafts}
              resumingBundle={resumingBundle}
              resumeError={resumeError}
              onChangeSharedDraft={(cid, next) =>
                setSharedDrafts((prev) => ({ ...prev, [cid]: next }))
              }
              onChangeBoolDraft={handleChangeBoolDraft}
              onApply={() => void handleBundleResume()}
            />

            <div className="cb-followup-box">
              <h3 className="cb-followup-title mono">{t("cbFollowUpTitle")}</h3>
              {followUp.length === 0 ? (
                <p className="muted">{t("cbFollowUpEmpty")}</p>
              ) : (
                <ul className="cb-followup-list">
                  {followUp.map((item) => (
                    <li
                      key={`${item.concept_id ?? item.calculator_ids.join(",")}:${item.field_name}`}
                    >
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

        {commentaryOpen && (
          <WorkspacePlane2Chat
            messages={commentaryMessages}
            input={commentaryInput}
            deepThink={deepThink}
            streaming={streamingCommentary}
            streamingMsgId={streamingMsgId}
            error={commentaryError}
            deepThinkDisabledReason={
              settings.backend === "litert" ? t("cbDeepThinkLitertHint") : null
            }
            onChangeInput={setCommentaryInput}
            onToggleDeepThink={onChangeDeepThink}
            onSend={() => void handleSendCommentary()}
            onStop={handleStopCommentary}
          />
        )}
      </section>
    </div>
  );
}
