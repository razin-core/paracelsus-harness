import { AlertTriangle, Brain, Send, Square } from "lucide-react";
import { useI18n } from "../i18n";
import { SimpleMarkdown } from "./SimpleMarkdown";

export interface Plane2Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
}

interface WorkspacePlane2ChatProps {
  messages: Plane2Message[];
  input: string;
  deepThink: boolean;
  streaming: boolean;
  streamingMsgId: string | null;
  error: string | null;
  disabledReason?: string | null;
  deepThinkDisabledReason?: string | null;
  onChangeInput: (next: string) => void;
  onToggleDeepThink: (next: boolean) => void;
  onSend: () => void;
  onStop: () => void;
}

export function WorkspacePlane2Chat({
  messages,
  input,
  deepThink,
  streaming,
  streamingMsgId,
  error,
  disabledReason = null,
  deepThinkDisabledReason = null,
  onChangeInput,
  onToggleDeepThink,
  onSend,
  onStop,
}: WorkspacePlane2ChatProps) {
  const { t } = useI18n();
  const isDisabled = Boolean(disabledReason);
  const isDeepThinkDisabled = isDisabled || Boolean(deepThinkDisabledReason);

  return (
    <section
      className="cb-plane2-section"
      aria-label={t("cbDiscussTitle")}
      data-testid="plane2-container"
    >
      <header className="cb-plane-header">
        <span className="cb-plane-badge cb-plane-unverified mono">
          <AlertTriangle size={14} aria-hidden="true" />
          {t("cbUnverifiedPlaneBadge")}
        </span>
        <label
          className="cb-deep-think-toggle mono"
          title={deepThinkDisabledReason ?? undefined}
        >
          <input
            type="checkbox"
            data-testid="plane2-deep-think-checkbox"
            checked={isDeepThinkDisabled ? false : deepThink}
            disabled={isDeepThinkDisabled}
            onChange={(e) => onToggleDeepThink(e.target.checked)}
          />
          <Brain size={13} aria-hidden="true" />
          <span>{t("cbDeepThinkLabel")}</span>
        </label>
      </header>

      <p className="cb-plane2-notice muted">{t("cbPlane2Notice")}</p>

      {deepThinkDisabledReason && !disabledReason && (
        <p
          className="cb-plane2-notice muted"
          data-testid="plane2-deep-think-hint"
        >
          {deepThinkDisabledReason}
        </p>
      )}

      {disabledReason && (
        <div
          className="cb-clinical-note"
          role="status"
          data-testid="plane2-litert-notice"
        >
          <AlertTriangle size={13} aria-hidden="true" />
          <span>{disabledReason}</span>
        </div>
      )}

      {error && (
        <div className="export-error" role="alert">
          {error}
        </div>
      )}

      {messages.length > 0 && (
        <div className="cb-chat-thread">
          {messages.map((msg) => (
            <div key={msg.id} className={`cb-chat-msg cb-chat-${msg.role}`}>
              {msg.role === "assistant" && msg.reasoning && msg.reasoning.trim().length > 0 && (
                <details className="cb-thought-details">
                  <summary className="cb-thought-summary mono">
                    {t("cbThoughtAccordion")}
                  </summary>
                  <pre className="cb-thought-pre mono">{msg.reasoning}</pre>
                </details>
              )}
              <div className="cb-chat-content">
                {msg.content ? (
                  msg.role === "assistant" ? (
                    <SimpleMarkdown text={msg.content} />
                  ) : (
                    msg.content
                  )
                ) : streaming && streamingMsgId === msg.id ? (
                  "…"
                ) : (
                  ""
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="cb-chat-composer">
        <input
          type="text"
          className="cb-chat-input"
          value={input}
          disabled={isDisabled}
          placeholder={t("cbDiscussPlaceholder")}
          onChange={(e) => onChangeInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              if (!isDisabled && !streaming && input.trim()) onSend();
            }
          }}
        />
        {streaming ? (
          <button
            type="button"
            className="btn-danger"
            data-testid="plane2-stop-btn"
            onClick={onStop}
          >
            <Square size={13} aria-hidden="true" />
            <span>{t("cbStopBtn")}</span>
          </button>
        ) : (
          <button
            type="button"
            className="btn-secondary"
            data-testid="plane2-ask-btn"
            disabled={isDisabled || (messages.length > 0 && !input.trim())}
            onClick={onSend}
          >
            <Send size={13} aria-hidden="true" />
            <span>{t("cbDiscussSendBtn")}</span>
          </button>
        )}
      </div>
    </section>
  );
}
