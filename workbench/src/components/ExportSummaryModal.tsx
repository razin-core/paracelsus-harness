import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Check, Copy, Download, FileText, Printer, X } from "lucide-react";
import { postExportSummary } from "../api/client";
import { useI18n } from "../i18n";
import type { CaseDetailResponse, ExportSummaryResponse } from "../types/api";
import { SimpleMarkdown } from "./SimpleMarkdown";

interface ExportSummaryModalProps {
  open: boolean;
  onClose: () => void;
  bundleRunId?: string | null;
  cards: CaseDetailResponse[];
  patientNote?: string | null;
  unverifiedNotes?: string | null;
}

export function ExportSummaryModal({
  open,
  onClose,
  bundleRunId,
  cards,
  patientNote,
  unverifiedNotes,
}: ExportSummaryModalProps) {
  const { locale, t } = useI18n();
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  const [redact, setRedact] = useState(true);
  const [includeUnverified, setIncludeUnverified] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<ExportSummaryResponse | null>(null);
  const [copied, setCopied] = useState(false);

  const hasUnverifiedNotes = Boolean(unverifiedNotes && unverifiedNotes.trim());

  // Open/close native top-layer modal via showModal()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Mandatory light-dismiss fallback for browsers without HTMLDialogElement.prototype.closedBy (e.g. Safari)
  // Requires pointerdown + pointerup outside dialog content box so text-selection drags don't dismiss.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;

    const isOutside = (event: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom
      );
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener("pointerdown", onPointerDown);
    dialog.addEventListener("pointerup", onPointerUp);
    return () => {
      dialog.removeEventListener("pointerdown", onPointerDown);
      dialog.removeEventListener("pointerup", onPointerUp);
    };
  }, []);

  const refreshSummary = useCallback(async () => {
    if (!open || cards.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const payload = bundleRunId
        ? {
            bundle_run_id: bundleRunId,
            format: "markdown" as const,
            language: locale,
            redact,
            include_unverified_notes: includeUnverified && hasUnverifiedNotes,
            unverified_notes: includeUnverified && hasUnverifiedNotes ? unverifiedNotes : null,
          }
        : {
            case_outputs: cards.map((c) => c.output),
            patient_note: patientNote ?? cards[0]?.patient_note ?? null,
            format: "markdown" as const,
            language: locale,
            redact,
            include_unverified_notes: includeUnverified && hasUnverifiedNotes,
            unverified_notes: includeUnverified && hasUnverifiedNotes ? unverifiedNotes : null,
          };
      const resp = await postExportSummary(payload);
      setSummary(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed");
      setSummary(null);
    } finally {
      setLoading(false);
    }
  }, [open, bundleRunId, cards, locale, redact, includeUnverified, hasUnverifiedNotes, unverifiedNotes, patientNote]);

  useEffect(() => {
    void refreshSummary();
  }, [refreshSummary]);

  const handleCopy = async () => {
    if (!summary) return;
    try {
      await navigator.clipboard.writeText(summary.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setError("Clipboard unavailable in this browser context.");
    }
  };

  const handleDownloadMd = () => {
    if (!summary) return;
    const blob = new Blob([summary.content], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = summary.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handlePrintPdf = () => {
    window.print();
  };

  return (
    <>
      <dialog
        ref={dialogRef}
        className="export-modal"
        aria-labelledby={titleId}
        onClose={onClose}
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="export-modal-card">
          <header className="export-modal-header">
            <div className="export-modal-title-row">
              <FileText size={16} aria-hidden="true" />
              <h2 id={titleId}>{t("expModalTitle")}</h2>
              <span
                className={`pill mono ${includeUnverified && hasUnverifiedNotes ? "pill-amber" : "pill-muted"}`}
                data-testid="export-plane2-badge"
              >
                {includeUnverified && hasUnverifiedNotes
                  ? t("expPlane2Included")
                  : t("expPlane2Excluded")}
              </span>
            </div>
            <button
              type="button"
              className="icon-btn"
              onClick={onClose}
              aria-label={t("expCloseBtn")}
              autoFocus
            >
              <X size={16} />
            </button>
          </header>

          <div className="export-modal-controls">
            <label className="export-toggle">
              <input
                type="checkbox"
                checked={redact}
                onChange={(e) => setRedact(e.target.checked)}
              />
              <span>{t("expRedactLabel")}</span>
            </label>

            <label className={`export-toggle${!hasUnverifiedNotes ? " is-disabled" : ""}`}>
              <input
                type="checkbox"
                checked={includeUnverified && hasUnverifiedNotes}
                disabled={!hasUnverifiedNotes}
                onChange={(e) => setIncludeUnverified(e.target.checked)}
              />
              <span>{t("expIncludePlane2Label")}</span>
            </label>
          </div>

          {error && (
            <div className="export-error" role="alert">
              {error}
            </div>
          )}

          <div className="export-preview-wrap">
            {loading ? (
              <p className="muted mono">{t("expLoading")}</p>
            ) : (
              <pre className="export-preview-pre mono">{summary?.content ?? ""}</pre>
            )}
          </div>

          <footer className="export-modal-footer">
            <button
              type="button"
              className="btn-secondary"
              disabled={!summary || loading}
              onClick={() => void handleCopy()}
            >
              {copied ? <Check size={14} /> : <Copy size={14} />}
              <span>{copied ? t("expCopiedBtn") : t("expCopyBtn")}</span>
            </button>
            <button
              type="button"
              className="btn-secondary"
              disabled={!summary || loading}
              onClick={handleDownloadMd}
            >
              <Download size={14} />
              <span>{t("expDownloadMdBtn")}</span>
            </button>
            <button
              type="button"
              className="btn-primary"
              disabled={!summary || loading}
              onClick={handlePrintPdf}
            >
              <Printer size={14} />
              <span>{t("expPrintPdfBtn")}</span>
            </button>
          </footer>
        </div>
      </dialog>

      {/* Dedicated clean printable A4 report (visible only in @media print) */}
      {summary && (
        <section className="print-summary-sheet" aria-hidden="true">
          <SimpleMarkdown text={summary.content} className="print-summary-md" />
        </section>
      )}
    </>
  );
}
