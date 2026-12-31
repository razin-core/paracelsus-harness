import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ShieldOff,
} from "lucide-react";
import { useI18n } from "../i18n";
import type { CaseDetailResponse, TurnProgressEvent } from "../types/api";

interface WorkspacePlane1CardsProps {
  cards: CaseDetailResponse[];
  selectedCardId: string | null;
  expandedCardId: string | null;
  runningBundle: boolean;
  runningCalcId: string | null;
  turnProgress?: TurnProgressEvent | null;
  onSelectCard: (calcId: string) => void;
  onToggleExpandCard: (calcId: string) => void;
  onInspectInAudit: (card: CaseDetailResponse) => void;
}

function formatNum(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  if (Number.isInteger(val)) return String(val);
  return Number(val.toFixed(2)).toString();
}

export function WorkspacePlane1Cards({
  cards,
  selectedCardId,
  expandedCardId,
  runningBundle,
  runningCalcId,
  turnProgress,
  onSelectCard,
  onToggleExpandCard,
  onInspectInAudit,
}: WorkspacePlane1CardsProps) {
  const { t, calcName } = useI18n();

  const formatTurnProgress = (tp: TurnProgressEvent): string => {
    if (tp.phase === "extracting" || (tp.phase === "repairing" && tp.turn_index === 0)) {
      return t("cbTurnExtracting").replace("{turn}", String(tp.turn_index));
    }
    const totalRepairs = Math.max(1, tp.max_turns - 1);
    const step =
      tp.phase === "repair_queued"
        ? Math.min(tp.turn_index + 1, totalRepairs)
        : Math.max(1, Math.min(tp.turn_index, totalRepairs));
    const count = Math.max(0, tp.violations_count);
    const mod100 = count % 100;
    const mod10 = count % 10;
    let template = t("cbTurnRepair");
    if (count === 1 || (mod10 === 1 && mod100 !== 11)) {
      template = t("cbTurnRepairOne");
    } else if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) {
      template = t("cbTurnRepairFew");
    }
    return template
      .replace("{step}", String(step))
      .replace("{total}", String(totalRepairs))
      .replace("{count}", String(count));
  };

  const activeProgress =
    turnProgress && runningCalcId && turnProgress.calculator_id === runningCalcId
      ? turnProgress
      : null;

  return (
    <div className="cb-cards-grid">
      {cards.map((card) => {
        const isSelected = selectedCardId === card.calculator_id;
        const isExpanded = expandedCardId === card.calculator_id;
        const bounds = card.answer_bounds;
        const provisionalPct =
          bounds && card.provisional_answer !== null && bounds.max > bounds.min
            ? Math.max(
                0,
                Math.min(
                  100,
                  ((card.provisional_answer - bounds.min) / (bounds.max - bounds.min)) * 100
                )
              )
            : 0;

        return (
          <article
            key={card.calculator_id}
            data-testid={`plane1-card-${card.calculator_id}`}
            data-selected={isSelected ? "true" : "false"}
            className={`cb-card cb-card-${card.outcome.toLowerCase()}${isSelected ? " is-selected" : ""}`}
            onClick={() => onSelectCard(card.calculator_id)}
          >
            <div className="cb-card-top">
              <span className={`status-badge status-${card.outcome.toLowerCase()}`}>
                {card.outcome === "ANSWERED" && <CheckCircle2 size={12} aria-hidden="true" />}
                {card.outcome === "PARTIAL" && <AlertTriangle size={12} aria-hidden="true" />}
                {card.outcome === "ABSTAIN" && <ShieldOff size={12} aria-hidden="true" />}
                {card.outcome}
              </span>
              <span className="mono muted cb-card-slug">{card.calculator_id}</span>
            </div>

            <h3 className="cb-card-title">
              {calcName(card.calculator_id, card.calculator_id)}
            </h3>

            <div className="cb-card-score mono">
              {card.calculated_answer !== null ? (
                <strong>{formatNum(card.calculated_answer)}</strong>
              ) : bounds ? (
                <div className="cb-card-partial-wrap">
                  <span>
                    <strong>{formatNum(card.provisional_answer)}</strong>{" "}
                    <small className="muted">
                      [{formatNum(bounds.min)}..{formatNum(bounds.max)}]
                    </small>
                  </span>
                  <div className="bounds-bar-wrap cb-mini-bounds">
                    <span className="mono bounds-edge">{formatNum(bounds.min)}</span>
                    <div className="bounds-track">
                      <div className="bounds-fill" />
                      <div className="bounds-marker" style={{ left: `${provisionalPct}%` }} />
                    </div>
                    <span className="mono bounds-edge">{formatNum(bounds.max)}</span>
                  </div>
                </div>
              ) : (
                <span className="muted">—</span>
              )}
            </div>

            <div className="cb-card-meta mono muted">
              <span>
                {card.verified_spans.length} spans · {card.unmentioned_fields.length} missing
              </span>
            </div>

            <div className="cb-card-actions" onClick={(e) => e.stopPropagation()}>
              <button
                type="button"
                className="cb-card-inspect-btn"
                onClick={() => {
                  onSelectCard(card.calculator_id);
                  onToggleExpandCard(card.calculator_id);
                }}
              >
                {isExpanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                <span>{isExpanded ? t("cbHideCardBtn") : t("cbInspectCardBtn")}</span>
              </button>
              <button
                type="button"
                className="cb-card-audit-btn"
                onClick={() => onInspectInAudit(card)}
              >
                <span>{t("cbInspectAuditBtn")}</span>
                <ArrowUpRight size={12} aria-hidden="true" />
              </button>
            </div>
          </article>
        );
      })}

      {runningBundle && runningCalcId && (
        <article className="cb-card cb-card-loading" aria-live="polite">
          <div className="cb-card-top">
            <span className="pill pill-muted mono">{runningCalcId}</span>
            {activeProgress && (
              <span
                className="cb-turn-progress-badge mono"
                data-testid="turn-progress-badge"
              >
                {formatTurnProgress(activeProgress)}
              </span>
            )}
          </div>
          <p className="muted mono">{t("cbRunningCard")}</p>
        </article>
      )}
    </div>
  );
}
