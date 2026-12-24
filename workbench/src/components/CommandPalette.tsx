import { useEffect, useMemo, useRef, useState } from "react";
import { Calculator, FileText, FolderKanban, Search } from "lucide-react";
import { useI18n } from "../i18n";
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
  groupKind: "Runs" | "Cases" | "Calculators";
  label: string;
  meta: string;
  action: () => void;
}

export function formatRunShortLabel(r: RunSummary): string {
  if (r.run_id === "demo_synthetic_v02") return "Synthetic Demo (OOD + PARTIAL)";
  if (r.run_id === "live_sessions") return "Saved Live Sessions";
  const shortModel = r.model_id.split("/").pop()?.replace(/-it(?:-GGUF)?$/i, "") ?? r.model_id;
  const tag = r.source_dir
    .replace(/^ablation_v0\.\d+_/, "")
    .replace(/^external_ood_v0\.\d+$/, "external_ood");
  const suffix = r.run_id.includes("pre_ngram") ? " (pre-ngram)" : "";
  return `${shortModel} · ${tag}${suffix}`;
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
  const { t, calcName } = useI18n();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const triggerElRef = useRef<HTMLElement | null>(null);
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      triggerElRef.current =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      setQuery("");
      setSelectedIdx(0);
      dialog.showModal();
      requestAnimationFrame(() => inputRef.current?.focus());
    } else if (!open && dialog.open) {
      dialog.close();
      triggerElRef.current?.focus();
    }
  }, [open]);

  const sections = useMemo(() => {
    const q = query.trim().toLowerCase();
    const runItems: PaletteItem[] = [];
    for (const r of runs) {
      const shortLabel = formatRunShortLabel(r);
      if (
        !q ||
        shortLabel.toLowerCase().includes(q) ||
        r.label.toLowerCase().includes(q) ||
        r.run_id.toLowerCase().includes(q) ||
        r.model_id.toLowerCase().includes(q)
      ) {
        runItems.push({
          id: `run:${r.run_id}`,
          groupKind: "Runs",
          label: shortLabel,
          meta: `${r.n_cases}${r.run_id === activeRunId ? " · ●" : ""}`,
          action: () => onSelectRun(r.run_id),
        });
      }
    }

    const caseItems: PaletteItem[] = cases
      .filter(
        (c) =>
          !q ||
          c.case_id.toLowerCase().includes(q) ||
          c.calculator_id.toLowerCase().includes(q) ||
          c.outcome.toLowerCase().includes(q)
      )
      .slice(0, 25)
      .map((c) => ({
        id: `case:${c.case_id}`,
        groupKind: "Cases",
        label: `${c.case_id} · ${c.calculator_id}`,
        meta: `${c.outcome} · ${c.inferred_mode}${c.was_repaired ? " · R" : ""}`,
        action: () => onSelectCase(c.case_id),
      }));

    const calcItems: PaletteItem[] = [];
    const allCalcsLabel = t("paletteAllCalcs");
    if (!q || allCalcsLabel.toLowerCase().includes(q) || "all".includes(q)) {
      calcItems.push({
        id: "calc:__all__",
        groupKind: "Calculators",
        label: allCalcsLabel,
        meta: `${calculators.length}`,
        action: () => onSelectCalculator(null),
      });
    }
    for (const calc of calculators) {
      const localized = calcName(calc.slug, calc.display_name);
      if (
        !q ||
        calc.slug.toLowerCase().includes(q) ||
        calc.display_name.toLowerCase().includes(q) ||
        localized.toLowerCase().includes(q) ||
        calc.domain.toLowerCase().includes(q)
      ) {
        calcItems.push({
          id: `calc:${calc.slug}`,
          groupKind: "Calculators",
          label: localized,
          meta: calc.slug,
          action: () => onSelectCalculator(calc.slug),
        });
      }
    }

    const out: { key: string; title: string; items: PaletteItem[] }[] = [];
    if (runItems.length > 0) {
      out.push({ key: "Runs", title: t("paletteGroupRuns"), items: runItems });
    }
    if (caseItems.length > 0) {
      out.push({ key: "Cases", title: t("paletteGroupCases"), items: caseItems });
    }
    if (calcItems.length > 0) {
      out.push({ key: "Calculators", title: t("paletteGroupCalcs"), items: calcItems });
    }
    return out;
  }, [
    query,
    runs,
    activeRunId,
    cases,
    calculators,
    onSelectRun,
    onSelectCase,
    onSelectCalculator,
    t,
    calcName,
  ]);

  const flatItems = useMemo(
    () => sections.flatMap((sec) => sec.items),
    [sections]
  );

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIdx((prev) => (flatItems.length ? (prev + 1) % flatItems.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIdx((prev) =>
        flatItems.length ? (prev - 1 + flatItems.length) % flatItems.length : 0
      );
    } else if (e.key === "Enter" && flatItems[selectedIdx]) {
      e.preventDefault();
      flatItems[selectedIdx].action();
      onClose();
    }
  };

  const handleDialogClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    if ("closedBy" in HTMLDialogElement.prototype) return;
    const dialog = dialogRef.current;
    if (!dialog || e.target !== dialog) return;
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

  let runningIdx = 0;

  return (
    <dialog
      ref={dialogRef}
      className="command-palette"
      aria-label="Quick Switcher"
      onClose={() => {
        onClose();
        triggerElRef.current?.focus();
      }}
      onClick={handleDialogClick}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="palette-input-wrap" onKeyDown={handleKeyDown}>
        <Search size={15} className="palette-search-icon" aria-hidden="true" />
        <input
          id="command-palette-search"
          name="command_palette_search"
          ref={inputRef}
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={t("palettePlaceholder")}
          aria-label={t("palettePlaceholder")}
          className="palette-input"
        />
        <kbd className="kbd-hint">ESC</kbd>
      </div>
      <div className="palette-list" role="listbox" aria-label={t("palettePlaceholder")}>
        {flatItems.length === 0 ? (
          <div className="palette-empty">{t("paletteEmpty")}</div>
        ) : (
          sections.map((section) => (
            <div key={section.key} className="palette-section">
              <div className="palette-section-header">{section.title}</div>
              {section.items.map((item) => {
                const idx = runningIdx;
                runningIdx += 1;
                const Icon =
                  item.groupKind === "Runs"
                    ? FolderKanban
                    : item.groupKind === "Cases"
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
                      <span className="palette-item-label">{item.label}</span>
                    </span>
                    <span className="palette-item-meta mono">{item.meta}</span>
                  </button>
                );
              })}
            </div>
          ))
        )}
      </div>
    </dialog>
  );
}
