import { useEffect, useMemo, useRef } from "react";
import { AlertTriangle, FileText } from "lucide-react";
import { useI18n } from "../i18n";
import type {
  CalculatorInfo,
  CaseDetailResponse,
  SpanTone,
  VerifiedEvidenceSpan,
} from "../types/api";
import { buildFieldNumberMap } from "../utils/fieldNumbers";
import { buildAtomicSegments, type AnnotatedSpan } from "../utils/spanSegments";

interface EvidenceNoteViewerProps {
  detail: CaseDetailResponse;
  calculator?: CalculatorInfo;
  activeFields: string[];
  lockedFields: string[];
  onHoverFields: (fields: string[]) => void;
  onSelectFields: (fields: string[]) => void;
}

export function EvidenceNoteViewer({
  detail,
  calculator,
  activeFields,
  lockedFields,
  onHoverFields,
  onSelectFields,
}: EvidenceNoteViewerProps) {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const fieldNumberMap = useMemo(
    () => buildFieldNumberMap(detail, calculator),
    [detail, calculator]
  );

  const annotatedSpans = useMemo<AnnotatedSpan[]>(() => {
    const violationFields = new Set(detail.violations.map((v) => v.field_name));
    const warningFields = new Set(detail.warnings.map((w) => w.field_name));
    const lastTurn = detail.turns[detail.turns.length - 1];
    const parsedParams = (lastTurn?.parsed_payload?.parameters ?? {}) as Record<
      string,
      { status?: string } | undefined
    >;

    return detail.verified_spans.map((span: VerifiedEvidenceSpan) => {
      let tone: SpanTone = "extracted";
      if (violationFields.has(span.field_name)) {
        tone = "violation";
      } else if (warningFields.has(span.field_name)) {
        tone = "warning";
      } else if (parsedParams[span.field_name]?.status === "absent") {
        tone = "absent";
      }
      return { ...span, tone };
    });
  }, [detail]);

  const segments = useMemo(
    () => buildAtomicSegments(detail.patient_note, annotatedSpans),
    [detail.patient_note, annotatedSpans]
  );

  useEffect(() => {
    const targetField = activeFields[0] ?? lockedFields[0];
    if (!targetField || !containerRef.current) return;
    const el = containerRef.current.querySelector<HTMLElement>(
      `[data-fields~="${CSS.escape(targetField)}"]`
    );
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [activeFields, lockedFields]);

  const highlightedFields = activeFields.length > 0 ? activeFields : lockedFields;

  return (
    <section className="pane pane-note" aria-label={t("noteTitle")}>
      <header className="pane-header pane-header-wrap">
        <div className="pane-title-group">
          <FileText size={14} aria-hidden="true" />
          <h2 className="pane-title">{t("noteTitle")}</h2>
          <span className="pill pill-muted mono">{detail.case_id}</span>
        </div>
        <div className="span-legend" aria-label="Span status legend">
          <span className="legend-dot tone-extracted">{t("legendExtracted")}</span>
          <span className="legend-dot tone-absent">{t("legendAbsent")}</span>
          <span className="legend-dot tone-warning">{t("legendWarning")}</span>
          <span className="legend-dot tone-violation">{t("legendViolation")}</span>
        </div>
      </header>

      {detail.question && (
        <div className="note-question-bar">
          <span className="note-question-label">{t("notePromptLabel")}</span>
          <span>{detail.question}</span>
        </div>
      )}

      {!detail.note_available && (
        <div className="note-redacted-banner" role="status">
          <AlertTriangle size={14} aria-hidden="true" />
          <span>{t("noteRedactedBanner")}</span>
        </div>
      )}

      <div ref={containerRef} className="note-body">
        {detail.note_available ? (
          <p className="note-prose">
            {segments.map((seg) => {
              if (seg.spans.length === 0 || !seg.primaryTone) {
                return <span key={seg.key}>{seg.text}</span>;
              }
              const fieldNames = seg.spans.map((s) => s.field_name);
              const badgeNums = Array.from(
                new Set(
                  fieldNames
                    .map((f) => fieldNumberMap.get(f))
                    .filter((n): n is number => n !== undefined)
                )
              ).sort((a, b) => a - b);
              const isHighlighted = fieldNames.some((f) => highlightedFields.includes(f));
              const tooltipText = seg.spans
                .map((s) => {
                  const num = fieldNumberMap.get(s.field_name);
                  const val = detail.normalized_params[s.field_name];
                  const prov = detail.parameter_provenance[s.field_name] ?? "extracted";
                  const valStr = val !== undefined ? ` = ${String(val)}` : "";
                  return `${num ? `[${num}] ` : ""}${s.field_name}${valStr} [${prov} · ${s.start_offset}:${s.end_offset}]`;
                })
                .join(" | ");

              return (
                <button
                  key={seg.key}
                  type="button"
                  data-fields={fieldNames.join(" ")}
                  className={`evidence-span tone-${seg.primaryTone}${isHighlighted ? " is-active" : ""}`}
                  title={tooltipText}
                  onMouseEnter={() => onHoverFields(fieldNames)}
                  onMouseLeave={() => onHoverFields([])}
                  onFocus={() => onHoverFields(fieldNames)}
                  onBlur={() => onHoverFields([])}
                  onClick={() => onSelectFields(fieldNames)}
                >
                  {seg.text}
                  {badgeNums.length > 0 && (
                    <sup className="evidence-badge mono" aria-hidden="true">
                      {badgeNums.map((n) => `[${n}]`).join("")}
                    </sup>
                  )}
                </button>
              );
            })}
          </p>
        ) : (
          <div className="redacted-quotes-list">
            <p className="note-prose muted">{detail.patient_note}</p>
            {detail.verified_spans.length > 0 && (
              <ul className="quote-chips-list">
                {detail.verified_spans.map((s, idx) => (
                  <li key={`${s.field_name}-${idx}`}>
                    <button
                      type="button"
                      className={`quote-fallback-item${highlightedFields.includes(s.field_name) ? " is-active" : ""}`}
                      onMouseEnter={() => onHoverFields([s.field_name])}
                      onMouseLeave={() => onHoverFields([])}
                      onClick={() => onSelectFields([s.field_name])}
                    >
                      {fieldNumberMap.has(s.field_name) && (
                        <span className="evidence-badge-inline mono">
                          [{fieldNumberMap.get(s.field_name)}]
                        </span>
                      )}
                      <span className="mono">{s.field_name}</span>
                      <span>“{s.raw_quote}”</span>
                      <span className="mono muted">
                        [{s.start_offset}:{s.end_offset}]
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>

      <footer className="pane-footer mono">
        <span>
          {detail.verified_spans.length} {t("noteFooterSpans")}
        </span>
        <span>·</span>
        <span>
          {detail.patient_note.length} {t("noteFooterChars")}
        </span>
        <span>·</span>
        <span>
          {t("noteFooterTemporal")}: {detail.temporal_mode}
        </span>
      </footer>
    </section>
  );
}
