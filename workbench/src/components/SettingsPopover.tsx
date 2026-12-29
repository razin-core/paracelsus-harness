import { useId } from "react";
import { RefreshCw, Settings, X } from "lucide-react";
import { useI18n } from "../i18n";
import type { LivePresetName } from "../types/api";

export type BackendProfileChoice = "auto" | "llama_server" | "openai_strict";
export type TemporalModeChoice = "admission_baseline" | "latest_current";

export interface EngineSettingsState {
  endpointUrl: string;
  modelId: string;
  backendProfile: BackendProfileChoice;
  preset: LivePresetName;
  temporalMode: TemporalModeChoice;
}

interface SettingsPopoverProps {
  settings: EngineSettingsState;
  onChange: (next: EngineSettingsState) => void;
  serverReachable: boolean;
  serverStatusText: string;
  checkingStatus: boolean;
  onRecheckStatus: () => void;
}

export function SettingsPopover({
  settings,
  onChange,
  serverReachable,
  serverStatusText,
  checkingStatus,
  onRecheckStatus,
}: SettingsPopoverProps) {
  const { t } = useI18n();
  const popoverId = useId();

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
          className={`topbar-status-dot${serverReachable ? " is-ok" : ""}`}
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
                className={`cb-status-dot${serverReachable ? " is-ok" : ""}`}
                aria-hidden="true"
              />
              <span>{serverStatusText}</span>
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
            <div className="segmented-toggle" role="group" aria-label={t("settingsProfile")}>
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
