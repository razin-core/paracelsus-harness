import { useEffect, useRef, useState } from "react";
import { ShieldAlert } from "lucide-react";
import { LOCALES, useI18n } from "../i18n";

const SESSION_KEY = "paracelsus_clinician_operator_ack_v1";

interface ClinicianModalProps {
  disclaimer: string;
  onAcknowledge?: () => void;
}

export function ClinicianModal({ disclaimer, onAcknowledge }: ClinicianModalProps) {
  const { locale, setLocale, t } = useI18n();
  const [acknowledged, setAcknowledged] = useState<boolean>(() => {
    try {
      return window.sessionStorage.getItem(SESSION_KEY) === "true";
    } catch {
      return false;
    }
  });
  const [checked, setChecked] = useState(false);
  const [dismissNotice, setDismissNotice] = useState(false);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (!acknowledged && !dialog.open) {
      dialog.showModal();
    } else if (acknowledged && dialog.open) {
      dialog.close("confirmed");
    }
  }, [acknowledged]);

  const handleCancel = (e: React.SyntheticEvent<HTMLDialogElement>) => {
    e.preventDefault();
    setDismissNotice(true);
  };

  const handleConfirm = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!checked) {
      setDismissNotice(true);
      return;
    }
    try {
      window.sessionStorage.setItem(SESSION_KEY, "true");
    } catch {
      // ignore storage restrictions
    }
    setAcknowledged(true);
    dialogRef.current?.close("confirmed");
    onAcknowledge?.();
  };

  if (acknowledged) {
    return null;
  }

  const displayedDisclaimer =
    locale === "en" && disclaimer ? disclaimer : t("modalDisclaimerFallback");

  return (
    <dialog
      ref={dialogRef}
      className="operator-modal"
      aria-labelledby="operator-modal-title"
      aria-describedby="operator-modal-desc"
      onCancel={handleCancel}
      {...({ closedby: "none" } as Record<string, string>)}
    >
      <div className="operator-modal-header">
        <span className="operator-modal-icon" aria-hidden="true">
          <ShieldAlert size={20} />
        </span>
        <div className="operator-modal-title-wrap">
          <h1 id="operator-modal-title" className="operator-modal-title">
            {t("modalTitle")}
          </h1>
          <p className="operator-modal-subtitle">{t("modalSubtitle")}</p>
        </div>
        <div className="lang-toggle" role="group" aria-label="Language">
          {LOCALES.map((loc) => (
            <button
              key={loc.code}
              type="button"
              className={`lang-btn mono${locale === loc.code ? " is-active" : ""}`}
              onClick={() => setLocale(loc.code)}
            >
              {loc.label}
            </button>
          ))}
        </div>
      </div>

      <div id="operator-modal-desc" className="operator-modal-body">
        <p className="operator-disclaimer-box">{displayedDisclaimer}</p>
        <ul className="operator-rules-list">
          <li>
            {t("modalRule1Lead")}
            <strong>{t("modalRule1Strong")}</strong>
            {t("modalRule1Tail")}
          </li>
          <li>
            <strong>{t("modalRule2Strong")}</strong>
            {t("modalRule2Tail")}
          </li>
          <li>
            {t("modalRule3Prefix")}
            <code>PARTIAL</code>
            {t("modalRule3Mid")}
            <code>operator_supplied</code>
            {t("modalRule3Tail")}
          </li>
        </ul>
      </div>

      <form onSubmit={handleConfirm} className="operator-modal-form">
        <label className="operator-checkbox-row">
          <input
            id="clinician-ack-checkbox"
            name="clinician_acknowledged"
            type="checkbox"
            checked={checked}
            onChange={(e) => {
              setChecked(e.target.checked);
              if (e.target.checked) setDismissNotice(false);
            }}
            autoFocus
          />
          <span>{t("modalCheckbox")}</span>
        </label>

        <p
          id="operator-dismiss-hint"
          className="operator-dismiss-hint"
          style={{ visibility: dismissNotice ? "visible" : "hidden" }}
        >
          {t("modalDismissHint")}
        </p>

        <div className="operator-modal-actions">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={!checked}
            aria-describedby={dismissNotice ? "operator-dismiss-hint" : undefined}
          >
            {t("modalConfirmBtn")}
          </button>
        </div>
      </form>
    </dialog>
  );
}
