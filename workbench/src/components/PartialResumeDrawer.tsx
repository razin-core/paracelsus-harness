import { useEffect, useState } from "react";
import { CheckCircle2, Sparkles } from "lucide-react";
import { useI18n } from "../i18n";
import type { CalculatorFieldInfo, CalculatorInfo } from "../types/api";

interface PartialResumeDrawerProps {
  unmentionedFields: string[];
  decisionSensitiveFields?: string[];
  calculator: CalculatorInfo | undefined;
  submitting: boolean;
  error: string | null;
  onSubmit: (operatorInputs: Record<string, unknown>) => Promise<void>;
}

type DraftValue =
  | { kind: "bool"; value: boolean | null }
  | { kind: "enum"; value: string }
  | { kind: "numeric"; value: string; unit: string };

function buildInitialDraft(
  unmentionedFields: string[],
  fieldMap: Map<string, CalculatorFieldInfo>
): Record<string, DraftValue> {
  const draft: Record<string, DraftValue> = {};
  for (const name of unmentionedFields) {
    const info = fieldMap.get(name);
    if (!info || info.value_type === "bool") {
      draft[name] = { kind: "bool", value: null };
    } else if (info.value_type === "enum") {
      draft[name] = { kind: "enum", value: info.enum_values?.[0] ?? "" };
    } else {
      draft[name] = {
        kind: "numeric",
        value: "",
        unit: info.canonical_unit ?? info.accepted_units[0] ?? "",
      };
    }
  }
  return draft;
}

export function PartialResumeDrawer({
  unmentionedFields,
  decisionSensitiveFields = [],
  calculator,
  submitting,
  error,
  onSubmit,
}: PartialResumeDrawerProps) {
  const { t } = useI18n();
  const sensitiveSet = new Set(decisionSensitiveFields);
  const orderedFields = [
    ...unmentionedFields.filter((f) => sensitiveSet.has(f)),
    ...unmentionedFields.filter((f) => !sensitiveSet.has(f)),
  ];
  const fieldMap = new Map<string, CalculatorFieldInfo>(
    (calculator?.fields ?? []).map((f) => [f.name, f])
  );
  const [draft, setDraft] = useState<Record<string, DraftValue>>(() =>
    buildInitialDraft(unmentionedFields, fieldMap)
  );
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    const map = new Map<string, CalculatorFieldInfo>(
      (calculator?.fields ?? []).map((f) => [f.name, f])
    );
    setDraft(buildInitialDraft(unmentionedFields, map));
    setLocalError(null);
  }, [unmentionedFields.join(","), calculator?.slug]);

  if (unmentionedFields.length === 0) {
    return null;
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLocalError(null);
    const payload: Record<string, unknown> = {};
    for (const name of unmentionedFields) {
      const entry = draft[name];
      if (!entry) continue;
      if (entry.kind === "bool") {
        if (entry.value !== null) {
          payload[name] = entry.value;
        }
      } else if (entry.kind === "enum") {
        if (entry.value) {
          payload[name] = entry.value;
        }
      } else if (entry.kind === "numeric") {
        if (entry.value.trim() === "") continue;
        const num = Number(entry.value);
        if (!Number.isFinite(num)) {
          setLocalError(`${t("resumeInvalidNum")} ${name}`);
          return;
        }
        payload[name] = { value: num, unit: entry.unit };
      }
    }

    if (Object.keys(payload).length === 0) {
      setLocalError(t("resumeNeedOneError"));
      return;
    }

    await onSubmit(payload);
  };

  return (
    <section className="resume-drawer" aria-label={t("resumeTitle")}>
      <header className="resume-drawer-header">
        <div className="resume-drawer-title">
          <Sparkles size={14} aria-hidden="true" />
          <h3>
            {t("resumeTitle")} ({unmentionedFields.length})
          </h3>
        </div>
        <span className="pill pill-indigo mono">{t("resumeBadge")}</span>
      </header>

      <form onSubmit={handleSubmit} className="resume-drawer-form">
        <div className="resume-fields-grid">
          {orderedFields.map((name) => {
            const info = fieldMap.get(name);
            const entry = draft[name];
            if (!entry) return null;
            const isCritical = sensitiveSet.has(name);

            return (
              <div
                key={name}
                className={`resume-field-card${isCritical ? " is-threshold-critical" : ""}`}
                data-resume-field={name}
              >
                <div className="resume-field-meta">
                  <div className="resume-field-header-row">
                    <span className="mono resume-field-name">{name}</span>
                    {isCritical && (
                      <span
                        className="threshold-critical-badge"
                        data-testid="threshold-critical-badge"
                        title={t("thresholdCriticalHint")}
                      >
                        {t("thresholdCriticalBadge")}
                      </span>
                    )}
                  </div>
                  {info?.description && (
                    <span className="resume-field-desc">{info.description}</span>
                  )}
                </div>

                {entry.kind === "bool" && (
                  <div
                    className="segmented-toggle tri-bool-toggle"
                    role="group"
                    aria-label={name}
                    data-tri-field={name}
                    data-tri-state={
                      entry.value === null ? "unset" : entry.value ? "true" : "false"
                    }
                  >
                    <button
                      type="button"
                      aria-pressed={entry.value === null}
                      className={`seg-btn mono${entry.value === null ? " is-active is-unset" : ""}`}
                      onClick={() =>
                        setDraft((prev) => ({
                          ...prev,
                          [name]: { kind: "bool", value: null },
                        }))
                      }
                    >
                      {t("triUnset")}
                    </button>
                    <button
                      type="button"
                      aria-pressed={entry.value === false}
                      className={`seg-btn${entry.value === false ? " is-active" : ""}`}
                      onClick={() =>
                        setDraft((prev) => ({
                          ...prev,
                          [name]: { kind: "bool", value: false },
                        }))
                      }
                    >
                      {t("triNo")}
                    </button>
                    <button
                      type="button"
                      aria-pressed={entry.value === true}
                      className={`seg-btn${entry.value === true ? " is-active" : ""}`}
                      onClick={() =>
                        setDraft((prev) => ({
                          ...prev,
                          [name]: { kind: "bool", value: true },
                        }))
                      }
                    >
                      {t("triYes")}
                    </button>
                  </div>
                )}

                {entry.kind === "enum" && (
                  <select
                    className="resume-select"
                    value={entry.value}
                    onChange={(e) =>
                      setDraft((prev) => ({
                        ...prev,
                        [name]: { kind: "enum", value: e.target.value },
                      }))
                    }
                  >
                    {(info?.enum_values ?? []).map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                )}

                {entry.kind === "numeric" && (
                  <div className="resume-numeric-row">
                    <input
                      type="number"
                      step="any"
                      className="resume-input mono"
                      placeholder={t("valuePlaceholder")}
                      value={entry.value}
                      onChange={(e) =>
                        setDraft((prev) => ({
                          ...prev,
                          [name]: {
                            kind: "numeric",
                            value: e.target.value,
                            unit: entry.unit,
                          },
                        }))
                      }
                    />
                    <select
                      className="resume-unit-select mono"
                      value={entry.unit}
                      aria-label={`${name} unit`}
                      onChange={(e) =>
                        setDraft((prev) => ({
                          ...prev,
                          [name]: {
                            kind: "numeric",
                            value: entry.value,
                            unit: e.target.value,
                          },
                        }))
                      }
                    >
                      {(info?.accepted_units.length
                        ? info.accepted_units
                        : [info?.canonical_unit ?? "dimensionless"]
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
        </div>

        {(localError || error) && (
          <div className="inline-error" role="alert">
            {localError ?? error}
          </div>
        )}

        <div className="resume-drawer-actions">
          <button type="submit" className="btn btn-primary" disabled={submitting}>
            <CheckCircle2 size={14} aria-hidden="true" />
            <span>{submitting ? t("resumeBtnBusy") : t("resumeBtnIdle")}</span>
          </button>
        </div>
      </form>
    </section>
  );
}
