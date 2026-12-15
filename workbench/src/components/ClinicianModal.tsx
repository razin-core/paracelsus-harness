import { useEffect, useRef, useState } from "react";
import { ShieldAlert } from "lucide-react";

const SESSION_KEY = "paracelsus_clinician_operator_ack_v1";

interface ClinicianModalProps {
  disclaimer: string;
  onAcknowledge?: () => void;
}

export function ClinicianModal({ disclaimer, onAcknowledge }: ClinicianModalProps) {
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
    // Prevent Esc / back-gesture dismissal until the operator explicitly confirms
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
        <div>
          <h1 id="operator-modal-title" className="operator-modal-title">
            Clinician-Operator Verification Notice
          </h1>
          <p className="operator-modal-subtitle">
            HAI-DEF Research &amp; Evaluation Harness · Non-Diagnostic
          </p>
        </div>
      </div>

      <div id="operator-modal-desc" className="operator-modal-body">
        <p className="operator-disclaimer-box">{disclaimer}</p>
        <ul className="operator-rules-list">
          <li>
            Outputs are intended strictly for{" "}
            <strong>trained clinician-operators and clinical AI researchers</strong>{" "}
            auditing extraction provenance, unit normalization, and gate behavior.
          </li>
          <li>
            <strong>Not a medical device (SaMD):</strong> never use unverified outputs
            for autonomous diagnosis, triage, or treatment decisions.
          </li>
          <li>
            All <code>PARTIAL</code> intervals and <code>operator_supplied</code>{" "}
            overrides remain the responsibility of the reviewing clinician.
          </li>
        </ul>
      </div>

      <form onSubmit={handleConfirm} className="operator-modal-form">
        <label className="operator-checkbox-row">
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => {
              setChecked(e.target.checked);
              if (e.target.checked) setDismissNotice(false);
            }}
            autoFocus
          />
          <span>
            I confirm that I am a trained clinician-operator or researcher and
            understand that Paracelsus is a non-diagnostic audit workbench.
          </span>
        </label>

        <p
          id="operator-dismiss-hint"
          className="operator-dismiss-hint"
          style={{ visibility: dismissNotice ? "visible" : "hidden" }}
        >
          Confirmation is required before entering the Evidence Workbench.
        </p>

        <div className="operator-modal-actions">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={!checked}
            aria-describedby={dismissNotice ? "operator-dismiss-hint" : undefined}
          >
            Acknowledge &amp; Enter Workbench
          </button>
        </div>
      </form>
    </dialog>
  );
}
