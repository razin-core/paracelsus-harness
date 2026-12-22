import { useEffect, useRef, useState } from "react";
import { Check, Code2, Copy, ShieldAlert, ShieldCheck, X } from "lucide-react";
import { fetchCalculatorSource } from "../api/client";
import { useI18n } from "../i18n";
import type {
  CalculatorSourceField,
  CalculatorSourceResponse,
  CaseDetailResponse,
} from "../types/api";

interface FormulaGatesModalProps {
  open: boolean;
  slug: string;
  detail: CaseDetailResponse;
  onClose: () => void;
}

type CodeTab = "formula" | "dispatch" | "gates";

function formatBoundsSummary(field: CalculatorSourceField): string {
  const profiles = field.bounds?.profiles;
  if (!profiles) return "—";
  const unit = field.bounds?.unit ?? field.canonical_unit ?? "";
  const fmtProfile = (key: string, label: string): string | null => {
    const p = profiles[key];
    if (!p?.hard_impossible_bounds) return null;
    const [lo, hi] = p.hard_impossible_bounds;
    const critParts: string[] = [];
    if (p.critical_low) critParts.push(`<${p.critical_low.threshold}`);
    if (p.critical_high) critParts.push(`>${p.critical_high.threshold}`);
    const critStr = critParts.length ? ` (crit ${critParts.join(" / ")})` : "";
    return `${label}: [${lo}..${hi}] ${unit}${critStr}`.trim();
  };
  const lines: string[] = [];
  const adult = fmtProfile("adult", "adult");
  const allAges = fmtProfile("all_ages", "all_ages");
  const ped = fmtProfile("pediatric", "pediatric");
  if (adult) lines.push(adult);
  if (allAges) lines.push(allAges);
  else if (ped) lines.push(ped);
  return lines.length ? lines.join(" · ") : "—";
}

export function FormulaGatesModal({
  open,
  slug,
  detail,
  onClose,
}: FormulaGatesModalProps) {
  const { t, calcName } = useI18n();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sourceData, setSourceData] = useState<CalculatorSourceResponse | null>(null);
  const [tab, setTab] = useState<CodeTab>("formula");
  const [copiedCode, setCopiedCode] = useState(false);
  const [copiedSha, setCopiedSha] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setTab("formula");
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  useEffect(() => {
    if (!open || !slug) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchCalculatorSource(slug)
      .then((data) => {
        if (!cancelled) setSourceData(data);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load source.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, slug]);

  const handleBackdropClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const rect = dialog.getBoundingClientRect();
    const outside =
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom;
    if (outside) onClose();
  };

  const hasTerminalAdapterError =
    Boolean(detail.terminal_error_code) ||
    detail.violations.some((v) => v.code === "adapter_terminal_error");

  const activeCodeText = !sourceData
    ? ""
    : tab === "formula"
      ? sourceData.formula_source
      : tab === "dispatch"
        ? sourceData.dispatch_source
        : sourceData.gate_snippets
            .map((g) => `# === ${g.title} (${g.module_path}) ===\n${g.source}`)
            .join("\n\n");

  const activeModulePath = !sourceData
    ? ""
    : tab === "gates"
      ? "paracelsus_harness/guards/{grounding,units,physiology}.py"
      : sourceData.source_module;

  const handleCopyCode = async () => {
    if (!activeCodeText) return;
    try {
      await navigator.clipboard.writeText(activeCodeText);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleCopySha = async () => {
    if (!sourceData?.source_sha256) return;
    try {
      await navigator.clipboard.writeText(sourceData.source_sha256);
      setCopiedSha(true);
      setTimeout(() => setCopiedSha(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="formula-modal-dialog"
      aria-label={t("formulaModalTitle")}
      onClose={onClose}
      onClick={handleBackdropClick}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="formula-modal-shell">
        <header className="formula-modal-header">
          <div className="formula-modal-title-group">
            <Code2 size={16} aria-hidden="true" />
            <h2 className="formula-modal-title">
              {calcName(slug, sourceData?.display_name)}
            </h2>
            <span className="pill pill-muted mono">{slug}</span>
            {sourceData && (
              <>
                <span className="pill pill-muted mono">
                  CALC v{sourceData.calculator_version}
                </span>
                <span className="pill pill-pass mono">
                  GUARD v{sourceData.guard_version}
                </span>
              </>
            )}
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label={t("calcPickerClose")}
          >
            <X size={16} />
          </button>
        </header>

        <div className="formula-modal-body">
          {loading && <div className="formula-modal-state">{t("loadingText")}</div>}
          {error && (
            <div className="formula-modal-state formula-modal-error" role="alert">
              {error}
            </div>
          )}

          {!loading && !error && sourceData && (
            <div className="formula-modal-grid">
              {/* Left Column: Clinical rule & active gates */}
              <section className="formula-col-clinical">
                <div className="formula-subhead">
                  <h3>{t("formulaColClinical")}</h3>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs mono"
                    onClick={() => void handleCopySha()}
                    title={sourceData.source_sha256}
                  >
                    {copiedSha ? <Check size={11} /> : <Copy size={11} />}
                    <span>sha256:{sourceData.source_sha256.slice(0, 12)}</span>
                  </button>
                </div>

                {/* Active case gates */}
                <div className="formula-active-gates">
                  <div className="formula-section-label">{t("formulaActiveGates")}</div>
                  {hasTerminalAdapterError ? (
                    <div className="gate-status-chip gate-status-runtime mono">
                      <ShieldAlert size={13} aria-hidden="true" />
                      <span>
                        {t("runtimeFailClosedBadge")}:{" "}
                        {detail.terminal_error_code ?? "adapter_terminal_error"}
                      </span>
                    </div>
                  ) : detail.violations.length === 0 ? (
                    <div className="gate-status-chip gate-status-pass mono">
                      <ShieldCheck size={13} aria-hidden="true" />
                      <span>{t("formulaAllGatesPassed")}</span>
                    </div>
                  ) : (
                    <ul className="formula-violations-list">
                      {detail.violations.map((v, i) => (
                        <li key={`${v.field_name}-${v.code}-${i}`} className="gate-status-chip gate-status-fail mono">
                          <ShieldAlert size={13} aria-hidden="true" />
                          <span>
                            {v.gate} · {v.field_name} · {v.code}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {detail.warnings.length > 0 && (
                    <div className="formula-warnings-row">
                      {detail.warnings.map((w, i) => (
                        <span key={i} className="flag-chip flag-warn mono">
                          {w.field_name}: {w.flag_code}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                {/* Fields & physiological bounds table */}
                <div className="formula-fields-table-wrap">
                  <table className="formula-fields-table">
                    <thead>
                      <tr>
                        <th>{t("colParameter")}</th>
                        <th>{t("formulaColReq")}</th>
                        <th>{t("formulaColUnits")}</th>
                        <th>{t("formulaColBounds")}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {sourceData.fields.map((f) => (
                        <tr key={f.name}>
                          <td className="mono">{f.name}</td>
                          <td className="mono">
                            {f.allow_not_mentioned
                              ? t("formulaOpt")
                              : t("formulaReq")}
                          </td>
                          <td className="mono">
                            {f.canonical_unit
                              ? f.accepted_units.length > 1
                                ? `${f.canonical_unit} (${f.accepted_units.slice(0, 4).join(", ")})`
                                : f.canonical_unit
                              : f.enum_values
                                ? f.enum_values.join(" | ")
                                : f.value_type}
                          </td>
                          <td className="mono">{formatBoundsSummary(f)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Right Column: Verified Python source */}
              <section className="formula-col-code">
                <div className="formula-code-toolbar">
                  <div className="segmented-toggle compact" role="tablist">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === "formula"}
                      className={`seg-btn${tab === "formula" ? " is-active" : ""}`}
                      onClick={() => setTab("formula")}
                    >
                      {t("formulaTabFormula")}
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === "dispatch"}
                      className={`seg-btn${tab === "dispatch" ? " is-active" : ""}`}
                      onClick={() => setTab("dispatch")}
                    >
                      {t("formulaTabDispatch")}
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === "gates"}
                      className={`seg-btn${tab === "gates" ? " is-active" : ""}`}
                      onClick={() => setTab("gates")}
                    >
                      {t("formulaTabGates")}
                    </button>
                  </div>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    onClick={() => void handleCopyCode()}
                  >
                    {copiedCode ? <Check size={12} /> : <Copy size={12} />}
                    <span>{copiedCode ? t("copiedBtn") : t("copyCodeBtn")}</span>
                  </button>
                </div>

                <div className="formula-module-bar mono">
                  <span>{activeModulePath}</span>
                </div>

                <pre className="formula-code-pre">
                  <code>{activeCodeText}</code>
                </pre>
              </section>
            </div>
          )}
        </div>

        <footer className="formula-modal-footer">
          <span className="mono">{t("disclaimerBanner")}</span>
        </footer>
      </div>
    </dialog>
  );
}
