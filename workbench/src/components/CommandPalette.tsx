import { useEffect, useMemo, useRef, useState } from "react";
import { Calculator, FileText, FolderKanban, Search } from "lucide-react";
import type { CalculatorInfo, CaseListItem, RunSummary } from "../types/api";

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  runs: RunSummary[];
  activeRunId: string;
  calculators: CalculatorInfo[];
  cases: CaseListItem[];
  onSelectRun: (runId: string) => void;
  onSelectCalculator: (slug: string | null) => void;
  onSelectCase: (caseId: string) => void;
}

interface PaletteItem {
  id: string;
  group: "Runs" | "Cases" | "Calculators";
  label: string;
  meta: string;
  action: () => void;
}

export function CommandPalette({
  open,
  onClose,
  runs,
  activeRunId,
  calculators,
  cases,
  onSelectRun,
  onSelectCalculator,
  onSelectCase,
}: CommandPaletteProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setQuery("");
      setSelectedIdx(0);
      dialog.showModal();
      requestAnimationFrame(() => inputRef.current?.focus());
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const items = useMemo<PaletteItem[]>(() => {
    const q = query.trim().toLowerCase();
    const out: PaletteItem[] = [];

    for (const r of runs) {
      if (
        !q ||
        r.label.toLowerCase().includes(q) ||
        r.run_id.toLowerCase().includes(q) ||
        r.model_id.toLowerCase().includes(q)
      ) {
        out.push({
          id: `run:${r.run_id}`,
          group: "Runs",
          label: r.label,
          meta: `${r.n_cases} cases · ${r.missing_criterion_policy}${r.run_id === activeRunId ? " · active" : ""}`,
          action: () => onSelectRun(r.run_id),
        });
      }
    }

    const matchedCases = cases
      .filter(
        (c) =>
          !q ||
          c.case_id.toLowerCase().includes(q) ||
          c.calculator_id.toLowerCase().includes(q) ||
          c.outcome.toLowerCase().includes(q)
      )
      .slice(0, 25);

    for (const c of matchedCases) {
      out.push({
        id: `case:${c.case_id}`,
        group: "Cases",
        label: `${c.case_id} · ${c.calculator_id}`,
        meta: `${c.outcome} · ${c.inferred_mode}${c.was_repaired ? " · repaired" : ""}`,
        action: () => onSelectCase(c.case_id),
      });
    }

    if (!q || "all calculators".includes(q)) {
      out.push({
        id: "calc:__all__",
        group: "Calculators",
        label: "All Calculators (clear filter)",
        meta: `${calculators.length} registered`,
        action: () => onSelectCalculator(null),
      });
    }

    for (const calc of calculators) {
      if (
        !q ||
        calc.slug.toLowerCase().includes(q) ||
        calc.display_name.toLowerCase().includes(q) ||
        calc.domain.toLowerCase().includes(q)
      ) {
        out.push({
          id: `calc:${calc.slug}`,
          group: "Calculators",
          label: `${calc.display_name} (${calc.slug})`,
          meta: `${calc.domain} · ${calc.category}`,
          action: () => onSelectCalculator(calc.slug),
        });
      }
    }

    return out;
  }, [query, runs, activeRunId, cases, calculators, onSelectRun, onSelectCase, onSelectCalculator]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIdx((prev) => (items.length ? (prev + 1) % items.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIdx((prev) => (items.length ? (prev - 1 + items.length) % items.length : 0));
    } else if (e.key === "Enter" && items[selectedIdx]) {
      e.preventDefault();
      items[selectedIdx].action();
      onClose();
    }
  };

  // Fallback light-dismiss when clicking backdrop on browsers without closedby="any"
  const handleDialogClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const rect = dialog.getBoundingClientRect();
    const outside =
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom;
    if (outside) {
      onClose();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="command-palette"
      aria-label="Quick Switcher"
      onClose={onClose}
      onClick={handleDialogClick}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="palette-input-wrap" onKeyDown={handleKeyDown}>
        <Search size={15} className="palette-search-icon" aria-hidden="true" />
        <input
          ref={inputRef}
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Jump to run, case ID, or calculator..."
          aria-label="Search runs, cases, and calculators"
          className="palette-input"
        />
        <kbd className="kbd-hint">ESC</kbd>
      </div>
      <div className="palette-list" role="listbox" aria-label="Search results">
        {items.length === 0 ? (
          <div className="palette-empty">No matching runs, cases, or calculators.</div>
        ) : (
          items.map((item, idx) => {
            const Icon =
              item.group === "Runs"
                ? FolderKanban
                : item.group === "Cases"
                  ? FileText
                  : Calculator;
            return (
              <button
                key={item.id}
                type="button"
                role="option"
                aria-selected={idx === selectedIdx}
                className={`palette-item${idx === selectedIdx ? " is-selected" : ""}`}
                onMouseEnter={() => setSelectedIdx(idx)}
                onClick={() => {
                  item.action();
                  onClose();
                }}
              >
                <span className="palette-item-left">
                  <Icon size={14} className="palette-item-icon" aria-hidden="true" />
                  <span className="palette-item-group">{item.group}</span>
                  <span className="palette-item-label">{item.label}</span>
                </span>
                <span className="palette-item-meta mono">{item.meta}</span>
              </button>
            );
          })
        )}
      </div>
    </dialog>
  );
}
