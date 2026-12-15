import { useState } from "react";
import { ChevronDown, ChevronRight, Lock, ShieldAlert, ShieldCheck } from "lucide-react";
import type { TurnTrace } from "../types/api";

interface HarnessTraceAccordionProps {
  turns: TurnTrace[];
  inferredMode: string;
}

export function HarnessTraceAccordion({
  turns,
  inferredMode,
}: HarnessTraceAccordionProps) {
  const [expanded, setExpanded] = useState(false);

  const totalMs = turns.reduce((acc, t) => acc + (t.metrics?.total_latency_ms ?? 0), 0);
  const repairTurns = turns.filter(
    (t) => t.turn_index > 0 && t.raw_response_text !== "[operator_resume]"
  ).length;
  const hasOperatorTurn = turns.some((t) => t.raw_response_text === "[operator_resume]");
  const totalBlocked = turns.reduce(
    (acc, t) => acc + (t.frozen_field_overwrites_blocked ?? 0),
    0
  );

  return (
    <section className="trace-accordion" aria-label="Harness Trace">
      <button
        type="button"
        className="trace-toggle-bar"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
      >
        <span className="trace-toggle-left">
          {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          <span className="trace-title">Harness Trace</span>
          <span className="mono trace-summary">
            {inferredMode} · Repair: {repairTurns}
            {hasOperatorTurn ? " · +Operator" : ""} ·{" "}
            {totalMs >= 1000 ? `${(totalMs / 1000).toFixed(2)}s` : `${Math.round(totalMs)}ms`}
          </span>
        </span>
        {totalBlocked > 0 && (
          <span className="pill pill-muted mono">
            <Lock size={11} aria-hidden="true" /> {totalBlocked} freeze-blocked
          </span>
        )}
      </button>

      {expanded && (
        <div className="trace-timeline">
          {turns.map((turn) => {
            const isOperator = turn.raw_response_text === "[operator_resume]";
            const label = isOperator
              ? `Turn ${turn.turn_index} · Operator Resume (0 LLM)`
              : turn.turn_index === 0
                ? "Turn 0 · Initial Extraction"
                : `Turn ${turn.turn_index} · Targeted Repair`;
            const frozenCount = Object.keys(turn.guard_result.normalized_params).length;

            return (
              <article key={turn.turn_index} className="trace-turn-card">
                <header className="trace-turn-header">
                  <div className="trace-turn-left">
                    {turn.guard_result.passed ? (
                      <ShieldCheck size={14} className="icon-pass" aria-hidden="true" />
                    ) : (
                      <ShieldAlert size={14} className="icon-fail" aria-hidden="true" />
                    )}
                    <span className="trace-turn-label">{label}</span>
                    <span
                      className={`pill mono ${turn.guard_result.passed ? "pill-pass" : "pill-fail"}`}
                    >
                      {turn.guard_result.status}
                    </span>
                  </div>
                  <div className="trace-turn-metrics mono">
                    <span>{Math.round(turn.metrics.total_latency_ms)}ms</span>
                    <span>·</span>
                    <span>
                      {turn.metrics.prompt_tokens}/{turn.metrics.completion_tokens} tok
                    </span>
                    {turn.metrics.decode_tok_s > 0 && (
                      <>
                        <span>·</span>
                        <span>{turn.metrics.decode_tok_s.toFixed(1)} tok/s</span>
                      </>
                    )}
                  </div>
                </header>

                <div className="trace-turn-meta mono">
                  <span>normalized: {frozenCount}</span>
                  <span>spans: {turn.guard_result.verified_spans.length}</span>
                  <span>unmentioned: {turn.guard_result.unmentioned_fields.length}</span>
                  {turn.frozen_field_overwrites_blocked > 0 && (
                    <span className="badge-freeze">
                      Partial Freeze blocked: {turn.frozen_field_overwrites_blocked}
                    </span>
                  )}
                </div>

                {turn.guard_result.violations.length > 0 && (
                  <ul className="trace-violations-list">
                    {turn.guard_result.violations.map((v, idx) => (
                      <li key={`${v.field_name}-${v.code}-${idx}`} className="violation-card">
                        <div className="violation-head mono">
                          <span className="violation-gate">{v.gate}</span>
                          <span className="violation-field">{v.field_name}</span>
                          <span className="violation-code">{v.code}</span>
                          {v.related_fields.length > 0 && (
                            <span className="violation-related">
                              unfroze: {v.related_fields.join(", ")}
                            </span>
                          )}
                        </div>
                        <p className="violation-msg">{v.message}</p>
                        {v.raw_quote && (
                          <p className="violation-quote mono">quote: “{v.raw_quote}”</p>
                        )}
                      </li>
                    ))}
                  </ul>
                )}

                {turn.repair_feedback_sent && (
                  <details className="trace-feedback-details">
                    <summary>Repair feedback sent to model</summary>
                    <pre className="trace-feedback-pre">{turn.repair_feedback_sent}</pre>
                  </details>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
