import { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  Play,
  ShieldAlert,
  ShieldOff,
  Wrench,
} from "lucide-react";
import { useI18n, type TranslationKey } from "../i18n";
import type {
  CalculatorFieldInfo,
  CalculatorInfo,
  CaseDetailResponse,
  GuardViolation,
} from "../types/api";
import { getTerminalErrorCode } from "../utils/fieldNumbers";

interface OutcomeBannersProps {
  detail: CaseDetailResponse;
  calculator: CalculatorInfo | undefined;
  submittingResume: boolean;
  resumeError: string | null;
  onResume: (
    operatorInputs: Record<string, unknown>,
    allowOverwriteGrounded: boolean
  ) => Promise<boolean>;
  onRerun?: () => void;
  onScrollToPartialDrawer: () => void;
  onScrollToParams: () => void;
}

function formatNum(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  if (Number.isInteger(val)) return String(val);
  return Number(val.toFixed(2)).toString();
}

function gateLabel(gate: string, t: (key: TranslationKey) => string): string {
  if (gate === "grounding_guard") return t("gate1Label");
  if (gate === "unit_guard") return t("gate2Label");
  if (gate === "physiology_guard") return t("gate3Label");
  return gate;
}

function violationReasonKey(code: string): TranslationKey | null {
  switch (code) {
    case "non_patient_target_value":
      return "violationNonPatientWeight";
    case "hard_impossible_bound":
      return "violationHardBound";
    case "quote_not_found":
      return "violationQuoteNotFound";
    case "value_not_in_quote":
      return "violationValueNotInQuote";
    case "unit_not_in_quote":
      return "violationUnitNotInQuote";
    case "analyte_anchor_mismatch":
      return "violationAnalyteMismatch";
    case "population_mismatch_strict":
      return "violationPopulationMismatch";
    case "invalid_json":
      return "violationInvalidJson";
    default:
      return null;
  }
}

export function OutcomeBanners({
  detail,
  calculator,
  submittingResume,
  resumeError,
  onResume,
  onRerun,
  onScrollToPartialDrawer,
  onScrollToParams,
}: OutcomeBannersProps) {
  const { t } = useI18n();
  const [missingVals, setMissingVals] = useState<Record<string, string | boolean | null>>({});
  const [missingUnits, setMissingUnits] = useState<Record<string, string>>({});
  const [localError, setLocalError] = useState<string | null>(null);

  const [showOverrideForm, setShowOverrideForm] = useState(false);
  const [selectedOverrideField, setSelectedOverrideField] = useState<string>("");
  const [overrideVal, setOverrideVal] = useState<string>("");
  const [overrideBool, setOverrideBool] = useState<boolean | null>(null);
  const [overrideUnit, setOverrideUnit] = useState<string>("");
  const [confirmOverwrite, setConfirmOverwrite] = useState(false);

  // Reset override form and confirmation checkbox whenever outcome changes
  useEffect(() => {
    setShowOverrideForm(false);
    setConfirmOverwrite(false);
    setLocalError(null);
  }, [detail.outcome]);

  const fieldMap = useMemo(() => {
    const map = new Map<string, CalculatorFieldInfo>();
    for (const f of calculator?.fields ?? []) map.set(f.name, f);
    return map;
  }, [calculator]);

  // 1. PRIORITY CHECK: Runtime fail-closed (NEVER map to Gate 1)
  const terminalCode = getTerminalErrorCode(detail);

  const missingViolations = useMemo(
    () =>
      detail.violations.filter(
        (v) =>
          (v.code === "missing_required" || v.code === "incomplete_criteria_strict") &&
          v.field_name !== "__root__"
      ),
    [detail.violations]
  );

  const uniqueMissingFields = useMemo(
    () => Array.from(new Set(missingViolations.map((v) => v.field_name))),
    [missingViolations]
  );

  const primaryViolation: GuardViolation | undefined = detail.violations[0];
  const secondaryViolations: GuardViolation[] = detail.violations.slice(1);
  const overridableFields = useMemo(
    () =>
      Array.from(
        new Set(
          detail.violations
            .map((v) => v.field_name)
            .filter((f) => f && f !== "__root__")
        )
      ),
    [detail.violations]
  );
  const activeOverrideField =
    selectedOverrideField && overridableFields.includes(selectedOverrideField)
      ? selectedOverrideField
      : (overridableFields[0] ?? "");

  // Direct unverified model output contrast block (strictly from real trace fields)
  const directAnswer =
    detail.direct_model_answer !== undefined
      ? detail.direct_model_answer
      : detail.z_model_calculated_answer;
  const divergesFromAnswered = (() => {
    if (directAnswer === null || directAnswer === undefined) return false;
    if (detail.outcome !== "ANSWERED" || detail.calculated_answer === null) return true;
    if (detail.lower_limit != null && detail.upper_limit != null) {
      return directAnswer < detail.lower_limit || directAnswer > detail.upper_limit;
    }
    const tol =
      calculator?.category === "score"
        ? 0.01
        : Math.max(0.05, 0.05 * Math.abs(detail.calculated_answer));
    return Math.abs(directAnswer - detail.calculated_answer) > tol;
  })();
  const showDirectContrast =
    directAnswer !== null && directAnswer !== undefined && divergesFromAnswered;

  const renderDirectContrast = () => {
    if (!showDirectContrast || directAnswer === null || directAnswer === undefined) return null;
    const harnessVerdict =
      detail.outcome === "ANSWERED"
        ? `ANSWERED ${formatNum(detail.calculated_answer)}`
        : detail.outcome === "PARTIAL" && detail.answer_bounds
          ? `PARTIAL [${formatNum(detail.answer_bounds.min)}..${formatNum(detail.answer_bounds.max)}]`
          : detail.outcome;
    return (
      <div className="direct-contrast-card" role="note">
        <div className="direct-contrast-side direct-contrast-unverified">
          <span className="direct-contrast-label">{t("directModelTitle")}</span>
          <s className="direct-contrast-strike mono">{formatNum(directAnswer)}</s>
          <span className="pill pill-muted mono">{t("directModelSublabel")}</span>
        </div>
        <div className="direct-contrast-side direct-contrast-verified">
          <span className="direct-contrast-label">{t("verifiedHarnessLabel")}</span>
          <span className="direct-contrast-verdict mono">{harnessVerdict}</span>
        </div>
      </div>
    );
  };

  const handleSubmitMissing = async (e: React.FormEvent) => {
    e.preventDefault();
    setLocalError(null);
    const inputs: Record<string, unknown> = {};
    for (const fname of uniqueMissingFields) {
      const info = fieldMap.get(fname);
      const raw = missingVals[fname];
      if (raw === undefined || raw === null || raw === "") continue;
      if (info?.value_type === "bool") {
        if (typeof raw === "boolean") inputs[fname] = raw;
      } else if (info?.value_type === "enum") {
        inputs[fname] = String(raw);
      } else {
        const parsed = Number(raw);
        if (!Number.isFinite(parsed)) {
          setLocalError(`${fname}: ${t("editInvalidNumber")}`);
          return;
        }
        const unit =
          missingUnits[fname] ||
          info?.canonical_unit ||
          info?.accepted_units[0] ||
          "dimensionless";
        inputs[fname] = { value: parsed, unit };
      }
    }
    if (Object.keys(inputs).length === 0) {
      setLocalError(t("editInvalidNumber"));
      return;
    }
    await onResume(inputs, false);
  };

  const handleSubmitOverride = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeOverrideField) return;
    setLocalError(null);
    const fname = activeOverrideField;
    const info = fieldMap.get(fname);
    let payloadVal: unknown;
    if (info?.value_type === "bool") {
      if (overrideBool === null) {
        setLocalError(t("editInvalidNumber"));
        return;
      }
      payloadVal = overrideBool;
    } else if (info?.value_type === "enum") {
      if (!overrideVal) {
        setLocalError(t("editInvalidNumber"));
        return;
      }
      payloadVal = overrideVal;
    } else {
      const parsed = Number(overrideVal);
      if (!Number.isFinite(parsed)) {
        setLocalError(t("editInvalidNumber"));
        return;
      }
      const unit =
        overrideUnit || info?.canonical_unit || info?.accepted_units[0] || "dimensionless";
      payloadVal = { value: parsed, unit };
    }
    const ok = await onResume({ [fname]: payloadVal }, confirmOverwrite);
    if (ok) {
      setShowOverrideForm(false);
      setConfirmOverwrite(false);
      setOverrideVal("");
      setOverrideBool(null);
    }
  };

  const activeError = localError || resumeError;

  // STATE 1: Runtime fail-closed (highest priority)
  if (terminalCode) {
    const reasonText =
      terminalCode === "RESOURCE_EXHAUSTED"
        ? t("runtimeErrResource")
        : terminalCode === "DEADLINE_EXCEEDED"
          ? t("runtimeErrDeadline")
          : terminalCode === "STATE_ENTRIES_EXHAUSTED"
            ? t("runtimeErrStateEntries")
            : t("runtimeErrGeneric");
    return (
      <div className="state-banners-stack">
        <div className="state-banner state-banner-runtime" role="status">
          <div className="state-banner-head">
            <ShieldAlert size={16} aria-hidden="true" />
            <strong className="mono">
              {t("runtimeFailClosedTitle")} — {terminalCode}
            </strong>
          </div>
          <p className="state-banner-body">{reasonText}</p>
          <div className="state-banner-actions">
            {onRerun && (
              <button type="button" className="btn btn-primary btn-xs" onClick={onRerun}>
                <Play size={12} aria-hidden="true" />
                <span>{t("rerunBtn")}</span>
              </button>
            )}
            <button
              type="button"
              className="btn btn-ghost btn-xs"
              onClick={onScrollToParams}
            >
              <Wrench size={12} aria-hidden="true" />
              <span>{t("openManualInputBtn")}</span>
            </button>
          </div>
          {activeError && (
            <div className="banner-alert" role="alert">
              {activeError}
            </div>
          )}
        </div>
        {renderDirectContrast()}
      </div>
    );
  }

  // STATE 2: PARTIAL
  if (detail.outcome === "PARTIAL") {
    return (
      <div className="state-banners-stack">
        <div className="state-banner state-banner-partial" role="status">
          <div className="state-banner-head">
            <AlertTriangle size={15} aria-hidden="true" />
            <strong>
              {t("partialBannerTitle")} ({detail.unmentioned_fields.length})
            </strong>
          </div>
          <p className="state-banner-body">
            {t("partialBannerBoundsHint")}
            {detail.answer_bounds && (
              <span className="mono">
                {" "}
                [{formatNum(detail.answer_bounds.min)} .. {formatNum(detail.answer_bounds.max)}]
              </span>
            )}
          </p>
          <div className="state-banner-actions">
            <button
              type="button"
              className="btn btn-primary btn-xs"
              onClick={onScrollToPartialDrawer}
            >
              {t("completeMissingBtn")}
            </button>
          </div>
          {activeError && (
            <div className="banner-alert" role="alert">
              {activeError}
            </div>
          )}
        </div>
        {renderDirectContrast()}
      </div>
    );
  }

  // STATE 3: ABSTAIN due to missing_required / incomplete_criteria_strict
  if (
    detail.outcome === "ABSTAIN" &&
    uniqueMissingFields.length > 0 &&
    missingViolations.length === detail.violations.length
  ) {
    return (
      <div className="state-banners-stack">
        <form
          className="state-banner state-banner-missing"
          onSubmit={(e) => void handleSubmitMissing(e)}
        >
          <div className="state-banner-head">
            <AlertCircle size={15} aria-hidden="true" />
            <strong>
              {uniqueMissingFields.length} {t("missingRequiredBannerTitle")}
            </strong>
          </div>
          <div className="inline-missing-grid">
            {uniqueMissingFields.map((fname) => {
              const info = fieldMap.get(fname);
              const val = missingVals[fname];
              const units = info?.accepted_units.length
                ? info.accepted_units
                : [info?.canonical_unit ?? "dimensionless"];
              const currentUnit = missingUnits[fname] ?? info?.canonical_unit ?? units[0];
              return (
                <div key={fname} className="inline-missing-row">
                  <label className="mono inline-missing-label" htmlFor={`miss-${fname}`}>
                    {fname}
                  </label>
                  {info?.value_type === "bool" ? (
                    <div className="segmented-toggle compact">
                      <button
                        type="button"
                        className={`seg-btn${val === false ? " is-active" : ""}`}
                        onClick={() =>
                          setMissingVals((prev) => ({
                            ...prev,
                            [fname]: prev[fname] === false ? null : false,
                          }))
                        }
                      >
                        {t("boolFalse")}
                      </button>
                      <button
                        type="button"
                        className={`seg-btn${val === true ? " is-active" : ""}`}
                        onClick={() =>
                          setMissingVals((prev) => ({
                            ...prev,
                            [fname]: prev[fname] === true ? null : true,
                          }))
                        }
                      >
                        {t("boolTrue")}
                      </button>
                    </div>
                  ) : info?.value_type === "enum" ? (
                    <select
                      id={`miss-${fname}`}
                      className="inline-select"
                      value={typeof val === "string" ? val : ""}
                      onChange={(e) =>
                        setMissingVals((prev) => ({ ...prev, [fname]: e.target.value }))
                      }
                    >
                      <option value="">—</option>
                      {(info.enum_values ?? []).map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <div className="inline-num-pair">
                      <input
                        id={`miss-${fname}`}
                        type="number"
                        step="any"
                        className="inline-input mono"
                        value={typeof val === "string" ? val : ""}
                        onChange={(e) =>
                          setMissingVals((prev) => ({ ...prev, [fname]: e.target.value }))
                        }
                      />
                      <select
                        className="inline-unit mono"
                        value={currentUnit}
                        onChange={(e) =>
                          setMissingUnits((prev) => ({ ...prev, [fname]: e.target.value }))
                        }
                        aria-label={`${fname} unit`}
                      >
                        {units.map((u) => (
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
          <div className="state-banner-actions">
            <button type="submit" className="btn btn-primary btn-xs" disabled={submittingResume}>
              {t("submitMissingBtn")}
            </button>
          </div>
          {activeError && (
            <div className="banner-alert" role="alert">
              {activeError}
            </div>
          )}
        </form>
        {renderDirectContrast()}
      </div>
    );
  }

  // STATE 4: ABSTAIN due to Gate 1-3 conflict/grounding/impossible bound or invalid_json
  if (detail.outcome === "ABSTAIN") {
    const isRootJson =
      primaryViolation?.field_name === "__root__" || primaryViolation?.code === "invalid_json";
    const reasonKey = primaryViolation ? violationReasonKey(primaryViolation.code) : null;
    const reasonText = reasonKey
      ? t(reasonKey)
      : (primaryViolation?.message ?? t("abstainFallbackMsg"));
    const targetInfo = activeOverrideField ? fieldMap.get(activeOverrideField) : undefined;
    const targetUnits = targetInfo?.accepted_units.length
      ? targetInfo.accepted_units
      : [targetInfo?.canonical_unit ?? "dimensionless"];

    return (
      <div className="state-banners-stack">
        <div className="state-banner state-banner-blocked" role="status">
          <div className="state-banner-head">
            <ShieldOff size={15} aria-hidden="true" />
            <strong>
              {t("gateBlockedBannerTitle")}{" "}
              {primaryViolation ? gateLabel(primaryViolation.gate, t) : "Harness"} —{" "}
              <span className="mono">{primaryViolation?.code ?? "abstained"}</span>
            </strong>
          </div>
          <p className="state-banner-body">{reasonText}</p>
          {primaryViolation?.message && reasonKey && (
            <p className="state-banner-detail mono">{primaryViolation.message}</p>
          )}
          {secondaryViolations.length > 0 && (
            <div className="secondary-violations-block">
              <div className="secondary-violations-heading">
                {t("additionalViolationsLabel")}
              </div>
              <ul className="secondary-violations-list mono">
                {secondaryViolations.map((sv, idx) => (
                  <li key={`${sv.field_name}-${sv.code}-${idx}`}>
                    {gateLabel(sv.gate, t)} · {sv.field_name} · {sv.code}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="state-banner-actions">
            {isRootJson ? (
              <>
                {onRerun && (
                  <button type="button" className="btn btn-primary btn-xs" onClick={onRerun}>
                    <Play size={12} aria-hidden="true" />
                    <span>{t("rerunBtn")}</span>
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  onClick={onScrollToParams}
                >
                  <Wrench size={12} aria-hidden="true" />
                  <span>{t("openManualInputBtn")}</span>
                </button>
              </>
            ) : (
              activeOverrideField && (
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  onClick={() => {
                    setShowOverrideForm((prev) => {
                      const next = !prev;
                      if (next) {
                        setOverrideVal("");
                        setOverrideBool(null);
                      }
                      return next;
                    });
                    setSelectedOverrideField(activeOverrideField);
                    setOverrideUnit(targetInfo?.canonical_unit ?? targetUnits[0]);
                    setConfirmOverwrite(false);
                    setLocalError(null);
                  }}
                >
                  <Wrench size={12} aria-hidden="true" />
                  <span>
                    {t("overrideValueBtn")}: {activeOverrideField}
                  </span>
                </button>
              )
            )}
          </div>

          {showOverrideForm && activeOverrideField && !isRootJson && (
            <form
              className="override-inline-form"
              onSubmit={(e) => void handleSubmitOverride(e)}
            >
              {overridableFields.length > 1 && (
                <div className="inline-missing-row">
                  <label className="mono inline-missing-label" htmlFor="override-field-select">
                    {t("targetFieldLabel")}
                  </label>
                  <select
                    id="override-field-select"
                    className="inline-select mono"
                    value={activeOverrideField}
                    onChange={(e) => {
                      const nextField = e.target.value;
                      const nextInfo = fieldMap.get(nextField);
                      const nextUnits = nextInfo?.accepted_units.length
                        ? nextInfo.accepted_units
                        : [nextInfo?.canonical_unit ?? "dimensionless"];
                      setSelectedOverrideField(nextField);
                      setOverrideUnit(nextInfo?.canonical_unit ?? nextUnits[0]);
                      setOverrideVal("");
                      setOverrideBool(null);
                    }}
                  >
                    {overridableFields.map((f) => (
                      <option key={f} value={f}>
                        {f}
                      </option>
                    ))}
                  </select>
                </div>
              )}
              {targetInfo?.value_type === "bool" ? (
                <div className="segmented-toggle compact">
                  <button
                    type="button"
                    className={`seg-btn${overrideBool === false ? " is-active" : ""}`}
                    onClick={() => setOverrideBool(false)}
                  >
                    {t("boolFalse")}
                  </button>
                  <button
                    type="button"
                    className={`seg-btn${overrideBool === true ? " is-active" : ""}`}
                    onClick={() => setOverrideBool(true)}
                  >
                    {t("boolTrue")}
                  </button>
                </div>
              ) : targetInfo?.value_type === "enum" ? (
                <select
                  className="inline-select"
                  value={overrideVal}
                  onChange={(e) => setOverrideVal(e.target.value)}
                >
                  <option value="">—</option>
                  {(targetInfo.enum_values ?? []).map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              ) : (
                <div className="inline-num-pair">
                  <input
                    type="number"
                    step="any"
                    className="inline-input mono"
                    value={overrideVal}
                    onChange={(e) => setOverrideVal(e.target.value)}
                    aria-label={`Override ${activeOverrideField}`}
                  />
                  <select
                    className="inline-unit mono"
                    value={overrideUnit || targetUnits[0]}
                    onChange={(e) => setOverrideUnit(e.target.value)}
                    aria-label={`${activeOverrideField} unit`}
                  >
                    {targetUnits.map((u) => (
                      <option key={u} value={u}>
                        {u}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <label className="confirm-overwrite-check">
                <input
                  type="checkbox"
                  checked={confirmOverwrite}
                  onChange={(e) => setConfirmOverwrite(e.target.checked)}
                />
                <span>{t("confirmOverwriteLabel")}</span>
              </label>

              <button
                type="submit"
                className="btn btn-primary btn-xs"
                disabled={submittingResume || !confirmOverwrite}
              >
                {t("submitMissingBtn")}
              </button>
            </form>
          )}

          {activeError && (
            <div className="banner-alert" role="alert">
              {activeError}
            </div>
          )}
        </div>
        {renderDirectContrast()}
      </div>
    );
  }

  // ANSWERED state: only render direct contrast block if it diverges
  return showDirectContrast ? <div className="state-banners-stack">{renderDirectContrast()}</div> : null;
}
