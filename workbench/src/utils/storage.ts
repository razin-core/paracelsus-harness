import type { Locale } from "../i18n";
import type {
  CaseDetailResponse,
  CrossCardScalarConflict,
  FollowUpChecklistItem,
  LiveBackendName,
  LivePresetName,
  SharedMissingScalarItem,
} from "../types/api";
import type {
  BackendProfileChoice,
  EngineSettingsState,
  LitertDeviceChoice,
  LitertKvPreset,
  TemporalModeChoice,
} from "../components/SettingsPopover";
import type { Plane2Message } from "../components/WorkspacePlane2Chat";

export const SETTINGS_STORAGE_KEY = "paracelsus.settings.v1";
export const WORKSPACE_STORAGE_KEY = "paracelsus.workspace.v1";
const SCHEMA_VERSION = 1;

export type AppModeTab = "workspace" | "audit";

export interface PersistedSettingsPayload {
  v: 1;
  backend: LiveBackendName;
  endpointUrl: string;
  modelId: string;
  backendProfile: BackendProfileChoice;
  litertModelPath: string;
  litertDevice: LitertDeviceChoice;
  litertMaxNumTokens: LitertKvPreset;
  preset: LivePresetName;
  temporalMode: TemporalModeChoice;
  deepThink: boolean;
  language: Locale;
}

export interface PersistedWorkspacePayload {
  v: 1;
  activeTab: AppModeTab;
  selectedBundleId: string;
  selectedCalcs: string[];
  patientNote: string;
  noteViewMode: "edit" | "spans";
  bundleRunId: string | null;
  cards: CaseDetailResponse[];
  conflicts: CrossCardScalarConflict[];
  sharedMissing: SharedMissingScalarItem[];
  followUp: FollowUpChecklistItem[];
  selectedCardId: string | null;
  expandedCardId: string | null;
  sharedDrafts: Record<string, { value: string; unit: string }>;
  perCalcBoolDrafts: Record<string, Record<string, boolean>>;
  commentaryOpen: boolean;
  commentaryMessages: Plane2Message[];
}

function safeGetItem(storage: Storage | null | undefined, key: string): string | null {
  if (!storage) return null;
  try {
    return storage.getItem(key);
  } catch {
    return null;
  }
}

function safeSetItem(storage: Storage | null | undefined, key: string, value: string): void {
  if (!storage) return;
  try {
    storage.setItem(key, value);
  } catch {
    // Ignore QuotaExceededError / SecurityError in private mode
  }
}

function safeRemoveItem(storage: Storage | null | undefined, key: string): void {
  if (!storage) return;
  try {
    storage.removeItem(key);
  } catch {
    // Ignore storage access errors
  }
}

function getLocalStorage(): Storage | null {
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null;
  }
}

function getSessionStorage(): Storage | null {
  try {
    return typeof window !== "undefined" ? window.sessionStorage : null;
  } catch {
    return null;
  }
}

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function parseKvPreset(raw: unknown): LitertKvPreset {
  if (raw === 2048 || raw === 4096 || raw === 8192) return raw;
  return null;
}

export function sanitizePerCalcBoolDrafts(
  raw: unknown
): Record<string, Record<string, boolean>> {
  if (!isPlainRecord(raw)) return {};
  const cleaned: Record<string, Record<string, boolean>> = {};
  for (const [calcId, fields] of Object.entries(raw)) {
    if (!isPlainRecord(fields)) continue;
    const calcClean: Record<string, boolean> = {};
    for (const [fname, fval] of Object.entries(fields)) {
      // Strict fail-closed: only explicit boolean values survive restoration.
      if (typeof fval === "boolean") {
        calcClean[fname] = fval;
      }
    }
    if (Object.keys(calcClean).length > 0) {
      cleaned[calcId] = calcClean;
    }
  }
  return cleaned;
}

function sanitizeSharedDrafts(
  raw: unknown
): Record<string, { value: string; unit: string }> {
  if (!isPlainRecord(raw)) return {};
  const cleaned: Record<string, { value: string; unit: string }> = {};
  for (const [cid, item] of Object.entries(raw)) {
    if (!isPlainRecord(item)) continue;
    if (typeof item.value === "string" && typeof item.unit === "string") {
      cleaned[cid] = { value: item.value, unit: item.unit };
    }
  }
  return cleaned;
}

function sanitizeMessages(raw: unknown): Plane2Message[] {
  if (!Array.isArray(raw)) return [];
  const out: Plane2Message[] = [];
  for (const item of raw) {
    if (!isPlainRecord(item)) continue;
    if (
      typeof item.id === "string" &&
      (item.role === "user" || item.role === "assistant") &&
      typeof item.content === "string"
    ) {
      out.push({
        id: item.id,
        role: item.role,
        content: item.content,
        reasoning: typeof item.reasoning === "string" ? item.reasoning : undefined,
      });
    }
  }
  return out;
}

export function loadPersistedSettings(): PersistedSettingsPayload | null {
  const raw = safeGetItem(getLocalStorage(), SETTINGS_STORAGE_KEY);
  if (!raw) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!isPlainRecord(parsed) || parsed.v !== SCHEMA_VERSION) return null;
    const backend: LiveBackendName =
      parsed.backend === "litert" ? "litert" : "openai_compat";
    const backendProfile: BackendProfileChoice =
      parsed.backendProfile === "llama_server" || parsed.backendProfile === "openai_strict"
        ? parsed.backendProfile
        : "auto";
    const litertDevice: LitertDeviceChoice =
      parsed.litertDevice === "gpu" || parsed.litertDevice === "npu"
        ? parsed.litertDevice
        : "cpu";
    const preset: LivePresetName = parsed.preset === "safety" ? "safety" : "coverage";
    const temporalMode: TemporalModeChoice =
      parsed.temporalMode === "latest_current" ? "latest_current" : "admission_baseline";
    const language: Locale =
      parsed.language === "uk" || parsed.language === "ru" ? parsed.language : "en";

    return {
      v: SCHEMA_VERSION,
      backend,
      endpointUrl:
        typeof parsed.endpointUrl === "string" && parsed.endpointUrl.trim()
          ? parsed.endpointUrl
          : "http://127.0.0.1:8080",
      modelId: typeof parsed.modelId === "string" ? parsed.modelId : "",
      backendProfile,
      litertModelPath:
        typeof parsed.litertModelPath === "string" ? parsed.litertModelPath : "",
      litertDevice,
      litertMaxNumTokens: parseKvPreset(parsed.litertMaxNumTokens),
      preset,
      temporalMode,
      deepThink: parsed.deepThink === true,
      language,
    };
  } catch {
    return null;
  }
}

export function savePersistedSettings(
  settings: EngineSettingsState,
  extras: { deepThink?: boolean; language: Locale }
): void {
  // Explicit allowlist: never serialize API keys, tokens, or secrets.
  const payload: PersistedSettingsPayload = {
    v: SCHEMA_VERSION,
    backend: settings.backend,
    endpointUrl: settings.endpointUrl,
    modelId: settings.modelId,
    backendProfile: settings.backendProfile,
    litertModelPath: settings.litertModelPath,
    litertDevice: settings.litertDevice,
    litertMaxNumTokens: parseKvPreset(settings.litertMaxNumTokens),
    preset: settings.preset,
    temporalMode: settings.temporalMode,
    deepThink: Boolean(extras.deepThink),
    language: extras.language,
  };
  try {
    safeSetItem(getLocalStorage(), SETTINGS_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // ignore serialization failures
  }
}

export function loadPersistedWorkspace(): PersistedWorkspacePayload | null {
  const raw = safeGetItem(getSessionStorage(), WORKSPACE_STORAGE_KEY);
  if (!raw) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!isPlainRecord(parsed) || parsed.v !== SCHEMA_VERSION) return null;
    const activeTab: AppModeTab = parsed.activeTab === "audit" ? "audit" : "workspace";
    const selectedCalcs = Array.isArray(parsed.selectedCalcs)
      ? parsed.selectedCalcs.filter((x): x is string => typeof x === "string" && x.length > 0)
      : [];
    const cards = Array.isArray(parsed.cards)
      ? (parsed.cards.filter(
          (c) => isPlainRecord(c) && typeof c.calculator_id === "string"
        ) as unknown as CaseDetailResponse[])
      : [];
    const noteViewMode: "edit" | "spans" =
      parsed.noteViewMode === "spans" && cards.length > 0 ? "spans" : "edit";

    return {
      v: SCHEMA_VERSION,
      activeTab,
      selectedBundleId:
        typeof parsed.selectedBundleId === "string" && parsed.selectedBundleId
          ? parsed.selectedBundleId
          : "afib_anticoag",
      selectedCalcs,
      patientNote: typeof parsed.patientNote === "string" ? parsed.patientNote : "",
      noteViewMode,
      bundleRunId: typeof parsed.bundleRunId === "string" ? parsed.bundleRunId : null,
      cards,
      conflicts: Array.isArray(parsed.conflicts)
        ? (parsed.conflicts as CrossCardScalarConflict[])
        : [],
      sharedMissing: Array.isArray(parsed.sharedMissing)
        ? (parsed.sharedMissing as SharedMissingScalarItem[])
        : [],
      followUp: Array.isArray(parsed.followUp)
        ? (parsed.followUp as FollowUpChecklistItem[])
        : [],
      selectedCardId:
        typeof parsed.selectedCardId === "string" ? parsed.selectedCardId : null,
      expandedCardId:
        typeof parsed.expandedCardId === "string" ? parsed.expandedCardId : null,
      sharedDrafts: sanitizeSharedDrafts(parsed.sharedDrafts),
      perCalcBoolDrafts: sanitizePerCalcBoolDrafts(parsed.perCalcBoolDrafts),
      commentaryOpen: parsed.commentaryOpen === true && cards.length > 0,
      commentaryMessages: sanitizeMessages(parsed.commentaryMessages),
    };
  } catch {
    return null;
  }
}

export function savePersistedWorkspace(
  partial: Omit<PersistedWorkspacePayload, "v" | "activeTab"> & { activeTab?: AppModeTab }
): void {
  const existing = loadPersistedWorkspace();
  const payload: PersistedWorkspacePayload = {
    v: SCHEMA_VERSION,
    activeTab: partial.activeTab ?? existing?.activeTab ?? "workspace",
    selectedBundleId: partial.selectedBundleId,
    selectedCalcs: partial.selectedCalcs,
    patientNote: partial.patientNote,
    noteViewMode: partial.noteViewMode,
    bundleRunId: partial.bundleRunId,
    cards: partial.cards,
    conflicts: partial.conflicts,
    sharedMissing: partial.sharedMissing,
    followUp: partial.followUp,
    selectedCardId: partial.selectedCardId,
    expandedCardId: partial.expandedCardId,
    sharedDrafts: sanitizeSharedDrafts(partial.sharedDrafts),
    perCalcBoolDrafts: sanitizePerCalcBoolDrafts(partial.perCalcBoolDrafts),
    commentaryOpen: partial.commentaryOpen,
    commentaryMessages: sanitizeMessages(partial.commentaryMessages),
  };
  try {
    safeSetItem(getSessionStorage(), WORKSPACE_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // ignore serialization / quota failures
  }
}

export function savePersistedActiveTab(activeTab: AppModeTab): void {
  const existing = loadPersistedWorkspace();
  const payload: PersistedWorkspacePayload = existing
    ? { ...existing, activeTab }
    : {
        v: SCHEMA_VERSION,
        activeTab,
        selectedBundleId: "afib_anticoag",
        selectedCalcs: ["cha2ds2_vasc", "has_bled", "cockcroft_gault_crcl"],
        patientNote: "",
        noteViewMode: "edit",
        bundleRunId: null,
        cards: [],
        conflicts: [],
        sharedMissing: [],
        followUp: [],
        selectedCardId: null,
        expandedCardId: null,
        sharedDrafts: {},
        perCalcBoolDrafts: {},
        commentaryOpen: false,
        commentaryMessages: [],
      };
  try {
    safeSetItem(getSessionStorage(), WORKSPACE_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // ignore
  }
}

export function clearPersistedWorkspace(): void {
  safeRemoveItem(getSessionStorage(), WORKSPACE_STORAGE_KEY);
}
