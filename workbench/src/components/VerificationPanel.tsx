import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Code2,
  Pencil,
  RotateCcw,
  ShieldOff,
  X,
} from "lucide-react";
import { useI18n } from "../i18n";
import type {
  CalculatorFieldInfo,
  CalculatorInfo,
  CaseDetailResponse,
  ParameterSource,
} from "../types/api";
import { buildFieldNumberMap, getTerminalErrorCode } from "../utils/fieldNumbers";
import {
  getDisplayCriterionStatus,
  resolveCriterionStatusByField,
} from "../utils/criterionStatus";
import { FormulaGatesModal } from "./FormulaGatesModal";
import { HarnessTraceAccordion } from "./HarnessTraceAccordion";
import { OutcomeBanners } from "./OutcomeBanners";
import { PartialResumeDrawer } from "./PartialResumeDrawer";

interface VerificationPanelProps {
  detail: CaseDetailResponse;
  calculator: CalculatorInfo | undefined;
  activeFields: string[];
  lockedFields: string[];
  isOverridden: boolean;
  submittingResume: boolean;
  resumeError: string | null;
  onHoverFields: (fields: string[]) => void;
  onSelectFields: (fields: string[]) => void;
  onResume: (
    operatorInputs: Record<string, unknown>,
    allowOverwriteGrounded: boolean
  ) => Promise<boolean>;
  onResetReplay: () => void;
  onRerun?: () => void;
}

const COMPACT_FLAG_LABELS: Record<string, string> = {
  incomplete_score_unmentioned_criteria: "incomplete_criteria",
  boolean_anchor_unverified: "anchor_unverified",
  normoglycemia_correction_minimal: "normoglycemia",
  pediatric_anthropometry_suspected: "pediatric_suspected",
};

function formatFlagCode(code: string): string {
  return COMPACT_FLAG_LABELS[code] ?? code;
}

function formatNum(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  if (Number.isInteger(val)) return String(val);
  return Number(val.toFixed(2)).toString();
}

function formatParamValue(
  val: number | boolean | string | undefined,
  unit: string | null | undefined
): string {
  if (val === undefined) return "—";
  if (typeof val === "boolean") return val ? "True" : "False";
  if (typeof val === "number") {
    const numStr = Number.isInteger(val) ? String(val) : Number(val.toFixed(3)).toString();
    return unit && unit !== "dimensionless" ? `${numStr} ${unit}` : numStr;
  }
  return String(val);
}

export function VerificationPanel({
  detail,
  calculator,
  activeFields,
  lockedFields,
  isOverridden,
  submittingResume,
  resumeError,
  onHoverFields,
  onSelectFields,
  onResume,
  onResetReplay,
  onRerun,
}: VerificationPanelProps) {
  const { t, calcName } = useI18n();
  const tableRef = useRef<HTMLDivElement | null>(null);
  const partialDrawerRef = useRef<HTMLDivElement | null>(null);
  const [formulaModalOpen, setFormulaModalOpen] = useState(false);
  const [editingField, setEditingField] = useState<string | null>(null);
  const [editBool, setEditBool] = useState<boolean>(false);
  const [editEnum, setEditEnum] = useState<string>("");
  const [editNum, setEditNum] = useState<string>("");
  const [editUnit, setEditUnit] = useState<string>("");
  const [editError, setEditError] = useState<string | null>(null);

  useEffect(() => {
    setEditingField(null);
    setEditError(null);
  }, [detail.case_id, detail.run_id]);

  useEffect(() => {
    const target = lockedFields[0];
    if (!target || !tableRef.current) return;
    const row = tableRef.current.querySelector<HTMLElement>(
      `tr[data-field="${CSS.escape(target)}"]`
    );
    if (row) {
      row.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [lockedFields]);

  const fieldMap = useMemo(() => {
    const map = new Map<string, CalculatorFieldInfo>();
    for (const f of calculator?.fields ?? []) {
      map.set(f.name, f);
    }
    return map;
  }, [calculator]);

  const orderedFieldNames = useMemo(() => {
    const ordered: string[] = [];
    const seen = new Set<string>();
    for (const f of calculator?.fields ?? []) {
      ordered.push(f.name);
      seen.add(f.name);
    }
    for (const k of Object.keys(detail.normalized_params)) {
      if (!seen.has(k)) {
        ordered.push(k);
        seen.add(k);
      }
    }
    for (const k of detail.unmentioned_fields) {
      if (!seen.has(k)) {
        ordered.push(k);
        seen.add(k);
      }
    }
    return ordered;
  }, [calculator, detail.normalized_params, detail.unmentioned_fields]);

  const spanByField = useMemo(() => {
    const map = new Map<string, string>();
    for (const s of detail.verified_spans) {
      if (!map.has(s.field_name)) {
        map.set(s.field_name, s.raw_quote);
      }
    }
    return map;
  }, [detail.verified_spans]);

  const criterionStatusByField = useMemo(
    () => resolveCriterionStatusByField(detail),
    [detail]
  );

  const startInlineEdit = (name: string) => {
    const info = fieldMap.get(name);
    const current = detail.normalized_params[name];
    setEditError(null);
    setEditingField(name);
    if (!info || info.value_type === "bool") {
      setEditBool(typeof current === "boolean" ? !current : true);
    } else if (info.value_type === "enum") {
      setEditEnum(typeof current === "string" ? current : (info.enum_values?.[0] ?? ""));
    } else {
      setEditNum(typeof current === "number" ? String(current) : "");
      setEditUnit(info.canonical_unit ?? info.accepted_units[0] ?? "dimensionless");
    }
  };

  const commitInlineEdit = async (name: string) => {
    const info = fieldMap.get(name);
    setEditError(null);
    let valuePayload: unknown;
    if (!info || info.value_type === "bool") {
      valuePayload = editBool;
    } else if (info.value_type === "enum") {
      valuePayload = editEnum;
    } else {
      const parsed = Number(editNum);
      if (!Number.isFinite(parsed)) {
        setEditError(t("editInvalidNumber"));
        return;
      }
      valuePayload = { value: parsed, unit: editUnit };
    }
    const ok = await onResume({ [name]: valuePayload }, true);
    if (ok) {
      setEditingField(null);
    }
  };

  const provLabel = (prov: ParameterSource | "missing"): string => {
    if (prov === "extracted") return t("prov_extracted");
    if (prov === "default_zero_fill") return t("prov_default_zero_fill");
    if (prov === "operator_supplied") return t("prov_operator_supplied");
    return t("prov_missing");
  };

  const fieldNumberMap = useMemo(
    () => buildFieldNumberMap(detail, calculator),
    [detail, calculator]
  );
  const terminalCode = getTerminalErrorCode(detail);

  const highlightedFields = activeFields.length > 0 ? activeFields : lockedFields;
  const bounds = detail.answer_bounds;
  const provisionalPct =
    bounds && detail.provisional_answer !== null && bounds.max > bounds.min
      ? Math.max(
          0,
          Math.min(
            100,
            ((detail.provisional_answer - bounds.min) / (bounds.max - bounds.min)) * 100
          )
        )
      : 0;

  return (
    <section
      id="pane-verification"
      className="pane pane-verify"
      aria-label={t("mobileTabResult")}
    >
      {/* Outcome Header */}
      <header className={`outcome-header outcome-${detail.outcome.toLowerCase()}`}>
        <div className="outcome-top-row">
          <div className="outcome-status-cluster">
            {detail.outcome === "ANSWERED" && (
              <span className="status-badge status-answered">
                <CheckCircle2 size={14} aria-hidden="true" />
                {t("outcomeAnswered")}
              </span>
            )}
            {detail.outcome === "PARTIAL" && (
              <span className="status-badge status-partial">
                <AlertTriangle size={14} aria-hidden="true" />
                {t("outcomePartial")} ({detail.unmentioned_fields.length} {t("unmentionedSuffix")})
              </span>
            )}
            {detail.outcome === "ABSTAIN" && (
              <span className="status-badge status-abstain">
                <ShieldOff size={14} aria-hidden="true" />
                {t("outcomeAbstain")}
              </span>
            )}
            <span className="calc-heading">
              {calcName(detail.calculator_id, calculator?.display_name)}
            </span>
            <span className="pill pill-muted mono">{detail.calculator_id}</span>
            {calculator?.superseded_by && (
              <span className="pill pill-warn mono">
                {t("supersededPrefix")} {calculator.superseded_by}
              </span>
            )}
          </div>

          <div className="outcome-actions">
            <button
              type="button"
              className="btn btn-ghost btn-xs"
              onClick={() => setFormulaModalOpen(true)}
            >
              <Code2 size={12} aria-hidden="true" />
              <span>{t("viewFormulaGatesBtn")}</span>
            </button>
            {isOverridden && (
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                onClick={onResetReplay}
                title={t("resetReplay")}
              >
                <RotateCcw size={12} aria-hidden="true" />
                <span>{t("resetReplay")}</span>
              </button>
            )}
          </div>
        </div>

        {/* Main Result Display */}
        <div className="outcome-value-row">
          {detail.outcome === "ANSWERED" && (
            <div className="result-readout">
              <span className="result-number mono">{formatNum(detail.calculated_answer)}</span>
              <span className="pill pill-muted mono">{detail.result_completeness}</span>
              {detail.ground_truth !== null && (
                <span
                  className={`pill mono ${detail.is_correct ? "pill-pass" : "pill-fail"}`}
                >
                  GT: {formatNum(detail.ground_truth)} {detail.is_correct ? "✓" : "✗"}
                </span>
              )}
            </div>
          )}

          {detail.outcome === "PARTIAL" && (
            <div className="partial-readout">
              <div className="result-readout">
                <span className="result-label">{t("provisionalLabel")}</span>
                <span className="result-number mono">
                  {formatNum(detail.provisional_answer)}
                </span>
                {bounds && (
                  <span className="pill pill-amber mono">
                    {t("boundsLabel")}: [{formatNum(bounds.min)} .. {formatNum(bounds.max)}]
                  </span>
                )}
              </div>
              {bounds && (
                <div
                  className="bounds-bar-wrap"
                  aria-label={`${t("boundsLabel")} ${bounds.min} .. ${bounds.max}`}
                >
                  <span className="mono bounds-edge">{formatNum(bounds.min)}</span>
                  <div className="bounds-track">
                    <div className="bounds-fill" />
                    <div
                      className="bounds-marker"
                      style={{ left: `${provisionalPct}%` }}
                      title={`${t("provisionalLabel")}: ${formatNum(detail.provisional_answer)}`}
                    />
                  </div>
                  <span className="mono bounds-edge">{formatNum(bounds.max)}</span>
                </div>
              )}
            </div>
          )}

          {detail.outcome === "ABSTAIN" && (
            <div className="abstain-readout-compact mono">
              {terminalCode
                ? `${t("runtimeFailClosedBadge")} · ${terminalCode}`
                : detail.violations[0]
                  ? `${detail.violations[0].gate} · ${detail.violations[0].field_name} · ${detail.violations[0].code}`
                  : "ABSTAIN"}
            </div>
          )}
        </div>

        {/* Clinical Flags / Warnings Strip */}
        {(detail.warnings.length > 0 || detail.temporal_resolution !== "resolved") && (
          <div className="flags-strip">
            {detail.temporal_resolution !== "resolved" && (
              <span className="flag-chip flag-warn mono">
                <AlertTriangle size={11} aria-hidden="true" />
                {detail.temporal_resolution}
              </span>
            )}
            {detail.warnings.map((w, idx) => (
              <span
                key={`${w.field_name}-${w.flag_code}-${idx}`}
                className={`flag-chip mono ${w.severity === "critical_clinical" ? "flag-critical" : "flag-warn"}`}
                title={w.message ? `${w.flag_code}: ${w.message}` : w.flag_code}
              >
                <AlertTriangle size={11} aria-hidden="true" />
                {w.field_name}: {formatFlagCode(w.flag_code)}
                {w.message ? ` (${w.message})` : ""}
              </span>
            ))}
          </div>
        )}
      </header>

      {/* 4-State Inline Banners & Direct Model Contrast */}
      <OutcomeBanners
        key={`${detail.run_id}:${detail.case_id}:${detail.calculator_id}`}
        detail={detail}
        calculator={calculator}
        submittingResume={submittingResume}
        resumeError={resumeError}
        onResume={onResume}
        onRerun={onRerun}
        onScrollToPartialDrawer={() =>
          partialDrawerRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" })
        }
        onScrollToParams={() =>
          tableRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" })
        }
      />

      {/* Interactive PARTIAL Resume Drawer */}
      {detail.outcome === "PARTIAL" && detail.unmentioned_fields.length > 0 && (
        <div ref={partialDrawerRef}>
          <PartialResumeDrawer
            unmentionedFields={detail.unmentioned_fields}
            decisionSensitiveFields={detail.decision_sensitive_fields ?? []}
            calculator={calculator}
            submitting={submittingResume}
            error={resumeError}
            onSubmit={async (inputs) => {
              await onResume(inputs, false);
            }}
          />
        </div>
      )}

      {/* Parameters & Provenance Table */}
      <div className="params-section">
        <div className="section-subhead">
          <h3 className="section-title">{t("paramsTitle")}</h3>
          <span className="section-hint">{t("paramsHint")}</span>
        </div>

        <div
          ref={tableRef}
          tabIndex={0}
          role="region"
          aria-labelledby="params-table-caption"
          className="table-wrapper"
        >
          <table className="params-table">
            <caption id="params-table-caption" className="sr-only">
              {t("paramsTitle")}
            </caption>
            <thead>
              <tr>
                <th scope="col">{t("colParameter")}</th>
                <th scope="col">{t("colProvenance")}</th>
                <th scope="col">{t("colRawQuote")}</th>
                <th scope="col">{t("colNormalized")}</th>
                <th scope="col">{t("colOverride")}</th>
              </tr>
            </thead>
            <tbody>
              {orderedFieldNames.map((name) => {
                const info = fieldMap.get(name);
                const val = detail.normalized_params[name];
                const isUnmentioned = detail.unmentioned_fields.includes(name);
                const isStrictUnmentioned =
                  isUnmentioned && detail.missing_criterion_policy !== "benchmark_zero_fill";
                const prov: ParameterSource | "missing" = isStrictUnmentioned
                  ? "missing"
                  : (detail.parameter_provenance[name] ??
                    (isUnmentioned
                      ? "default_zero_fill"
                      : val !== undefined
                        ? "extracted"
                        : "missing"));
                const rawQuote = spanByField.get(name);
                const critStatus = getDisplayCriterionStatus(
                  detail,
                  criterionStatusByField,
                  name
                );
                const rowViolations = detail.violations.filter((v) => v.field_name === name);
                const rowWarnings = detail.warnings.filter((w) => w.field_name === name);
                const isActive = highlightedFields.includes(name);
                const isEditing = editingField === name;

                return (
                  <tr
                    key={name}
                    data-field={name}
                    className={`param-row${isActive ? " is-active" : ""}${rowViolations.length ? " has-violation" : ""}`}
                    onMouseEnter={() => onHoverFields([name])}
                    onMouseLeave={() => onHoverFields([])}
                    onClick={() => onSelectFields([name])}
                  >
                    <th scope="row" className="param-name-cell">
                      <div className="param-name-stack">
                        <span className="param-name-with-num">
                          {fieldNumberMap.has(name) && (
                            <span className="param-index-badge mono">
                              [{fieldNumberMap.get(name)}]
                            </span>
                          )}
                          <span className="mono param-name">{name}</span>
                        </span>
                        <span className={`crit-pill crit-${critStatus} mono`}>
                          {critStatus === "unknown" ? "—" : critStatus}
                        </span>
                      </div>
                      {rowWarnings.length > 0 && (
                        <div className="row-flags">
                          {rowWarnings.map((w, i) => (
                            <span
                              key={i}
                              className="flag-mini mono"
                              title={w.message ? `${w.flag_code}: ${w.message}` : w.flag_code}
                              aria-label={w.flag_code}
                            >
                              {formatFlagCode(w.flag_code)}
                            </span>
                          ))}
                        </div>
                      )}
                      {rowViolations.length > 0 && (
                        <div className="row-flags">
                          {rowViolations.map((v, i) => (
                            <span
                              key={i}
                              className="flag-mini flag-mini-fail mono"
                              title={`${v.code}: ${v.message}`}
                              aria-label={v.code}
                            >
                              {v.code}
                            </span>
                          ))}
                        </div>
                      )}
                    </th>

                    <td className="param-prov-cell" data-label={t("colProvenance")}>
                      <span className={`prov-badge prov-${prov} mono`} title={prov}>
                        {provLabel(prov)}
                      </span>
                    </td>

                    <td className="param-quote-cell" data-label={t("colRawQuote")}>
                      {rawQuote ? (
                        <span className="raw-quote-text" title={rawQuote}>
                          “{rawQuote}”
                        </span>
                      ) : (
                        <span className="muted mono">—</span>
                      )}
                    </td>

                    <td className="param-val-cell mono" data-label={t("colNormalized")}>
                      {isEditing ? (
                        <div
                          className="inline-edit-box"
                          onClick={(e) => e.stopPropagation()}
                        >
                          {(!info || info.value_type === "bool") && (
                            <div className="segmented-toggle compact">
                              <button
                                type="button"
                                className={`seg-btn${!editBool ? " is-active" : ""}`}
                                onClick={() => setEditBool(false)}
                              >
                                False
                              </button>
                              <button
                                type="button"
                                className={`seg-btn${editBool ? " is-active" : ""}`}
                                onClick={() => setEditBool(true)}
                              >
                                True
                              </button>
                            </div>
                          )}
                          {info?.value_type === "enum" && (
                            <select
                              className="inline-select"
                              value={editEnum}
                              onChange={(e) => setEditEnum(e.target.value)}
                            >
                              {(info.enum_values ?? []).map((opt) => (
                                <option key={opt} value={opt}>
                                  {opt}
                                </option>
                              ))}
                            </select>
                          )}
                          {(info?.value_type === "float" || info?.value_type === "int") && (
                            <div className="inline-num-pair">
                              <input
                                type="number"
                                step={info.value_type === "int" ? "1" : "any"}
                                className="inline-input mono"
                                value={editNum}
                                onChange={(e) => setEditNum(e.target.value)}
                                aria-label={`Override ${name} value`}
                              />
                              <select
                                className="inline-unit mono"
                                value={editUnit}
                                onChange={(e) => setEditUnit(e.target.value)}
                                aria-label={`Override ${name} unit`}
                              >
                                {(info.accepted_units.length
                                  ? info.accepted_units
                                  : [info.canonical_unit ?? "dimensionless"]
                                ).map((u) => (
                                  <option key={u} value={u}>
                                    {u}
                                  </option>
                                ))}
                              </select>
                            </div>
                          )}
                          {editError && <div className="inline-error-mini">{editError}</div>}
                        </div>
                      ) : isStrictUnmentioned ? (
                        <span className="muted mono">—</span>
                      ) : (
                        formatParamValue(val, info?.canonical_unit)
                      )}
                    </td>

                    <td
                      className="param-action-cell"
                      data-label={t("colOverride")}
                      onClick={(e) => e.stopPropagation()}
                    >
                      {isEditing ? (
                        <div className="inline-edit-actions">
                          <button
                            type="button"
                            className="icon-btn icon-btn-ok"
                            title={t("btnSave")}
                            aria-label={t("btnSave")}
                            disabled={submittingResume}
                            onClick={() => void commitInlineEdit(name)}
                          >
                            <Check size={13} />
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            title={t("btnCancel")}
                            aria-label={t("btnCancel")}
                            onClick={() => setEditingField(null)}
                          >
                            <X size={13} />
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="btn-inline-edit"
                          title={`${t("btnEdit")} ${name}`}
                          onClick={() => startInlineEdit(name)}
                        >
                          <Pencil size={11} aria-hidden="true" />
                          <span>{t("btnEdit")}</span>
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Collapsed-by-default Harness Trace */}
      <HarnessTraceAccordion
        turns={detail.turns}
        inferredMode={detail.inferred_mode}
        terminalErrorCode={terminalCode}
      />

      {/* Auditability Modal: Formula & Gates */}
      <FormulaGatesModal
        open={formulaModalOpen}
        slug={detail.calculator_id}
        detail={detail}
        onClose={() => setFormulaModalOpen(false)}
      />
    </section>
  );
}
