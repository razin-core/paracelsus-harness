import { CheckCircle2, Sparkles } from "lucide-react";
import { useI18n } from "../i18n";
import type { FollowUpChecklistItem, SharedMissingScalarItem } from "../types/api";

interface WorkspaceResumeDrawerProps {
  sharedMissing: SharedMissingScalarItem[];
  missingBoolItems: FollowUpChecklistItem[];
  sharedDrafts: Record<string, { value: string; unit: string }>;
  perCalcBoolDrafts: Record<string, Record<string, boolean>>;
  resumingBundle: boolean;
  resumeError: string | null;
  onChangeSharedDraft: (conceptId: string, next: { value: string; unit: string }) => void;
  onChangeBoolDraft: (calcId: string, fieldName: string, next: boolean | undefined) => void;
  onApply: () => void;
}

export function WorkspaceResumeDrawer({
  sharedMissing,
  missingBoolItems,
  sharedDrafts,
  perCalcBoolDrafts,
  resumingBundle,
  resumeError,
  onChangeSharedDraft,
  onChangeBoolDraft,
  onApply,
}: WorkspaceResumeDrawerProps) {
  const { t } = useI18n();

  if (sharedMissing.length === 0 && missingBoolItems.length === 0) {
    return null;
  }

  const orderedBoolItems = [
    ...missingBoolItems.filter((item) => item.is_decision_sensitive === true),
    ...missingBoolItems.filter((item) => item.is_decision_sensitive !== true),
  ];

  return (
    <div className="cb-resume-drawer" data-testid="workspace-resume-drawer">
      <header className="cb-drawer-header">
        <span className="mono cb-drawer-title">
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
              <label className="mono cb-resume-field-label">
                <strong>{item.concept_id}</strong>{" "}
                <span className="muted">[{item.calculator_ids.join(", ")}]</span>
              </label>
              {item.qualifier_en && <small className="muted">{item.qualifier_en}</small>}
              {item.value_type === "enum" ? (
                <select
                  className="cb-inline-select"
                  value={draft.value}
                  aria-label={item.concept_id}
                  onChange={(e) =>
                    onChangeSharedDraft(item.concept_id, { value: e.target.value, unit: "" })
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
                    placeholder={t("valuePlaceholder")}
                    aria-label={`${item.concept_id} value`}
                    value={draft.value}
                    onChange={(e) =>
                      onChangeSharedDraft(item.concept_id, { ...draft, value: e.target.value })
                    }
                  />
                  <select
                    className="cb-inline-select mono"
                    value={draft.unit}
                    aria-label={`${item.concept_id} unit`}
                    onChange={(e) =>
                      onChangeSharedDraft(item.concept_id, { ...draft, unit: e.target.value })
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

        {orderedBoolItems.map((item) => {
          const calcId = item.calculator_ids[0];
          const val = perCalcBoolDrafts[calcId]?.[item.field_name];
          const triState = val === undefined ? "unset" : val ? "true" : "false";
          const isCritical = item.is_decision_sensitive === true;
          const crossingCalcs = item.threshold_crossing_calculators ?? [];
          const badgeTitle =
            crossingCalcs.length > 0
              ? `${t("thresholdCriticalHint")} (${crossingCalcs.join(", ")})`
              : t("thresholdCriticalHint");
          return (
            <div
              key={`${calcId}:${item.field_name}`}
              className={`cb-resume-field${isCritical ? " is-threshold-critical" : ""}`}
              data-workspace-resume-field={`${calcId}:${item.field_name}`}
            >
              <div className="resume-field-header-row">
                <span className="mono cb-resume-field-label">
                  <strong>{item.field_name}</strong> <span className="muted">[{calcId}]</span>
                </span>
                {isCritical && (
                  <span
                    className="threshold-critical-badge"
                    data-testid="threshold-critical-badge"
                    title={badgeTitle}
                  >
                    {t("thresholdCriticalBadge")}
                  </span>
                )}
              </div>
              <div
                className="segmented-toggle tri-bool-toggle"
                role="group"
                aria-label={`${item.field_name} (${calcId})`}
                data-tri-field={`${calcId}:${item.field_name}`}
                data-tri-state={triState}
              >
                <button
                  type="button"
                  aria-pressed={val === undefined}
                  className={`seg-btn mono${val === undefined ? " is-active is-unset" : ""}`}
                  onClick={() => onChangeBoolDraft(calcId, item.field_name, undefined)}
                >
                  {t("triUnset")}
                </button>
                <button
                  type="button"
                  aria-pressed={val === false}
                  className={`seg-btn${val === false ? " is-active" : ""}`}
                  onClick={() => onChangeBoolDraft(calcId, item.field_name, false)}
                >
                  {t("triNo")}
                </button>
                <button
                  type="button"
                  aria-pressed={val === true}
                  className={`seg-btn${val === true ? " is-active" : ""}`}
                  onClick={() => onChangeBoolDraft(calcId, item.field_name, true)}
                >
                  {t("triYes")}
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
          onClick={onApply}
        >
          <CheckCircle2 size={14} aria-hidden="true" />
          <span>{t("cbResumeApplyBtn")}</span>
        </button>
      </div>
    </div>
  );
}
