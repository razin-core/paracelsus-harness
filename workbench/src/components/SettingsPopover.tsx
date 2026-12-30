import { useId, useMemo } from "react";
import { RefreshCw, Settings, X } from "lucide-react";
import { useI18n } from "../i18n";
import type { LiveBackendName, LivePresetName, LocalModelInfo } from "../types/api";

export type BackendProfileChoice = "auto" | "llama_server" | "openai_strict";
export type TemporalModeChoice = "admission_baseline" | "latest_current";
export type LitertDeviceChoice = "cpu" | "gpu" | "npu";
export type LitertKvPreset = null | 2048 | 4096 | 8192;

export interface EngineSettingsState {
  backend: LiveBackendName;
  endpointUrl: string;
  modelId: string;
  backendProfile: BackendProfileChoice;
  litertModelPath: string;
  litertDevice: LitertDeviceChoice;
  litertMaxNumTokens: LitertKvPreset;
  preset: LivePresetName;
  temporalMode: TemporalModeChoice;
}

interface SettingsPopoverProps {
  settings: EngineSettingsState;
  onChange: (next: EngineSettingsState) => void;
  serverReachable: boolean;
  serverStatusText: string;
  litertAvailable: boolean;
  litertDefaultMaxNumTokens: number;
  localModels: LocalModelInfo[];
  checkingStatus: boolean;
  onRecheckStatus: () => void;
}

export function SettingsPopover({
  settings,
  onChange,
  serverReachable,
  serverStatusText,
  litertAvailable,
  litertDefaultMaxNumTokens,
  localModels,
  checkingStatus,
  onRecheckStatus,
}: SettingsPopoverProps) {
  const { t } = useI18n();
  const popoverId = useId();

  const litertModels = useMemo(
    () => localModels.filter((m) => m.format === "litertlm"),
    [localModels]
  );

  const isActiveBackendReady =
    settings.backend === "litert"
      ? litertAvailable && Boolean(settings.litertModelPath.trim())
      : serverReachable;

  const activeStatusLabel =
    settings.backend === "litert"
      ? litertAvailable
        ? t("liveLitertReady")
        : t("liveLitertMissing")
      : serverReachable
        ? t("liveServerReady")
        : serverStatusText;

  const update = <K extends keyof EngineSettingsState>(
    key: K,
    val: EngineSettingsState[K]
  ) => {
    onChange({ ...settings, [key]: val });
  };

  return (
    <>
      <button
        type="button"
        className="topbar-icon-trigger"
        title={t("settingsTitle")}
        aria-label={t("settingsBtn")}
        {...({ popovertarget: popoverId } as Record<string, string>)}
      >
        <span
          className={`topbar-status-dot${isActiveBackendReady ? " is-ok" : ""}`}
          aria-hidden="true"
        />
        <Settings size={14} aria-hidden="true" />
      </button>

      <div
        id={popoverId}
        className="settings-popover"
        aria-label={t("settingsTitle")}
        {...({ popover: "auto" } as Record<string, string>)}
      >
        <header className="settings-popover-header">
          <span className="settings-popover-title">{t("settingsTitle")}</span>
          <button
            type="button"
            className="icon-btn"
            aria-label={t("expCloseBtn")}
            {...({
              popovertarget: popoverId,
              popovertargetaction: "hide",
            } as Record<string, string>)}
          >
            <X size={14} />
          </button>
        </header>

        <div className="settings-popover-body">
          <div className="settings-status-row mono">
            <span className="settings-status-left">
              <span
                className={`cb-status-dot${isActiveBackendReady ? " is-ok" : ""}`}
                aria-hidden="true"
              />
              <span>{activeStatusLabel}</span>
            </span>
            <button
              type="button"
              className="btn-inline-edit"
              disabled={checkingStatus}
              onClick={onRecheckStatus}
            >
              <RefreshCw size={11} className={checkingStatus ? "spin" : ""} aria-hidden="true" />
              <span>{t("settingsRecheck")}</span>
            </button>
          </div>

          {/* Local Backend Switcher: llama-server vs LiteRT-LM */}
          <div className="settings-field">
            <span className="settings-label mono">{t("liveBackendLabel")}</span>
            <div className="segmented-toggle" role="group" aria-label={t("liveBackendLabel")}>
              <button
                type="button"
                aria-pressed={settings.backend === "openai_compat"}
                className={`seg-btn mono${settings.backend === "openai_compat" ? " is-active" : ""}`}
                onClick={() => update("backend", "openai_compat")}
              >
                llama-server
              </button>
              <button
                type="button"
                aria-pressed={settings.backend === "litert"}
                className={`seg-btn mono${settings.backend === "litert" ? " is-active" : ""}`}
                onClick={() => {
                  const firstPath =
                    settings.litertModelPath || litertModels[0]?.path || "";
                  onChange({
                    ...settings,
                    backend: "litert",
                    litertModelPath: firstPath,
                  });
                }}
              >
                LiteRT-LM
              </button>
            </div>
          </div>

          {settings.backend === "litert" ? (
            <>
              <div className="settings-field">
                <span className="settings-label mono">{t("liveDeviceLabel")}</span>
                <div
                  className="segmented-toggle segmented-toggle-3"
                  role="group"
                  aria-label={t("liveDeviceLabel")}
                >
                  {(["cpu", "gpu", "npu"] as const).map((dev) => (
                    <button
                      key={dev}
                      type="button"
                      aria-pressed={settings.litertDevice === dev}
                      className={`seg-btn mono${settings.litertDevice === dev ? " is-active" : ""}`}
                      onClick={() => update("litertDevice", dev)}
                    >
                      {dev.toUpperCase()}
                    </button>
                  ))}
                </div>
                <small className="settings-hint muted">{t("liveDeviceHint")}</small>
              </div>

              <div className="settings-field" data-testid="litert-kv-selector">
                <span className="settings-label mono">{t("settingsLitertKvLabel")}</span>
                <div
                  className="segmented-toggle segmented-toggle-4"
                  role="group"
                  aria-label={t("settingsLitertKvLabel")}
                >
                  {(
                    [
                      {
                        val: null as LitertKvPreset,
                        label: `${t("settingsLitertKvAuto")} (${litertDefaultMaxNumTokens})`,
                        sub: null,
                      },
                      {
                        val: 2048 as LitertKvPreset,
                        label: "2048",
                        sub: t("settingsLitertKvLowRam"),
                      },
                      { val: 4096 as LitertKvPreset, label: "4096", sub: null },
                      { val: 8192 as LitertKvPreset, label: "8192", sub: null },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={String(opt.val)}
                      type="button"
                      data-testid={`litert-kv-${opt.val === null ? "auto" : opt.val}`}
                      aria-pressed={settings.litertMaxNumTokens === opt.val}
                      className={`seg-btn seg-btn-kv mono${settings.litertMaxNumTokens === opt.val ? " is-active" : ""}`}
                      onClick={() => update("litertMaxNumTokens", opt.val)}
                    >
                      <span>{opt.label}</span>
                      {opt.sub && <span className="seg-btn-sub">{opt.sub}</span>}
                    </button>
                  ))}
                </div>
                <small className="settings-hint muted">{t("settingsLitertKvHint")}</small>
              </div>

              <label className="settings-field">
                <span className="settings-label mono">{t("liveLitertPathLabel")}</span>
                {litertModels.length > 0 && (
                  <select
                    className="cb-inline-select mono"
                    value={
                      litertModels.some((m) => m.path === settings.litertModelPath)
                        ? settings.litertModelPath
                        : ""
                    }
                    onChange={(e) => {
                      if (e.target.value) update("litertModelPath", e.target.value);
                    }}
                  >
                    {litertModels.map((m) => (
                      <option key={m.path} value={m.path}>
                        {m.filename} ({Math.round(m.size_mb)} MB)
                      </option>
                    ))}
                  </select>
                )}
                <input
                  type="text"
                  className="cb-inline-input mono"
                  value={settings.litertModelPath}
                  onChange={(e) => update("litertModelPath", e.target.value)}
                  placeholder="~/.cache/paracelsus/models/medgemma-2-e4b-it.litertlm"
                />
              </label>
            </>
          ) : (
            <>
              <label className="settings-field">
                <span className="settings-label mono">{t("settingsEndpoint")}</span>
                <input
                  type="text"
                  className="cb-inline-input mono"
                  value={settings.endpointUrl}
                  onChange={(e) => update("endpointUrl", e.target.value)}
                  placeholder="http://127.0.0.1:8080"
                />
              </label>

              <div className="settings-field">
                <span className="settings-label mono">{t("settingsProfile")}</span>
                <div
                  className="segmented-toggle segmented-toggle-3"
                  role="group"
                  aria-label={t("settingsProfile")}
                >
                  {(
                    [
                      { id: "auto", label: t("settingsProfileAuto") },
                      { id: "llama_server", label: "llama_server" },
                      { id: "openai_strict", label: "openai_strict" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={settings.backendProfile === opt.id}
                      className={`seg-btn mono${settings.backendProfile === opt.id ? " is-active" : ""}`}
                      onClick={() => update("backendProfile", opt.id)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <small className="settings-hint muted">{t("settingsProfileHint")}</small>
              </div>

              <label className="settings-field">
                <span className="settings-label mono">{t("settingsModel")}</span>
                <input
                  type="text"
                  className="cb-inline-input mono"
                  value={settings.modelId}
                  onChange={(e) => update("modelId", e.target.value)}
                  placeholder="medgemma-2-e4b (auto)"
                />
              </label>
            </>
          )}

          <div className="settings-row-2col">
            <label className="settings-field">
              <span className="settings-label mono">{t("settingsPreset")}</span>
              <select
                className="cb-inline-select mono"
                value={settings.preset}
                onChange={(e) => update("preset", e.target.value as LivePresetName)}
              >
                <option value="coverage">M3 (repair)</option>
                <option value="safety">M2 (0 repair)</option>
              </select>
            </label>

            <label className="settings-field">
              <span className="settings-label mono">{t("settingsTemporal")}</span>
              <select
                className="cb-inline-select mono"
                value={settings.temporalMode}
                onChange={(e) => update("temporalMode", e.target.value as TemporalModeChoice)}
              >
                <option value="admission_baseline">admission_baseline</option>
                <option value="latest_current">latest_current</option>
              </select>
            </label>
          </div>
        </div>
      </div>
    </>
  );
}
