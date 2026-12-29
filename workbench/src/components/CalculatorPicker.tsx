import { useEffect, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, Search, X } from "lucide-react";
import { useI18n, type TranslationKey } from "../i18n";
import type { CalculatorInfo } from "../types/api";

interface CalculatorPickerProps {
  calculators: CalculatorInfo[];
  value?: string;
  onChange?: (slug: string) => void;
  selectedSlugs?: string[];
  maxSelected?: number;
  onToggleSlug?: (slug: string) => void;
  triggerLabel?: string;
}

const DOMAIN_ORDER: readonly string[] = [
  "cardiology",
  "nephrology",
  "critical_care",
  "hepatology",
  "hematology",
];

export function CalculatorPicker({
  calculators,
  value = "",
  onChange,
  selectedSlugs,
  maxSelected = 6,
  onToggleSlug,
  triggerLabel,
}: CalculatorPickerProps) {
  const isMulti = Array.isArray(selectedSlugs);
  const { t, calcName } = useI18n();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const triggerElRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      triggerElRef.current =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      setQuery("");
      dialog.showModal();
      requestAnimationFrame(() => searchRef.current?.focus());
    } else if (!open && dialog.open) {
      dialog.close();
      triggerElRef.current?.focus();
    }
  }, [open]);

  const activeCalc = useMemo(
    () => calculators.find((c) => c.slug === value),
    [calculators, value]
  );

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const byDomain = new Map<string, CalculatorInfo[]>();
    for (const c of calculators) {
      const label = calcName(c.slug, c.display_name);
      if (
        q &&
        !c.slug.toLowerCase().includes(q) &&
        !c.display_name.toLowerCase().includes(q) &&
        !label.toLowerCase().includes(q) &&
        !c.domain.toLowerCase().includes(q)
      ) {
        continue;
      }
      const list = byDomain.get(c.domain) ?? [];
      list.push(c);
      byDomain.set(c.domain, list);
    }

    const ordered: { domain: string; label: string; items: CalculatorInfo[] }[] = [];
    for (const d of DOMAIN_ORDER) {
      const items = byDomain.get(d);
      if (items && items.length > 0) {
        const key = `domain_${d}` as TranslationKey;
        ordered.push({ domain: d, label: t(key), items });
        byDomain.delete(d);
      }
    }
    for (const [d, items] of byDomain.entries()) {
      ordered.push({ domain: d, label: d, items });
    }
    return ordered;
  }, [calculators, query, calcName, t]);

  const handleBackdropClick = (e: React.MouseEvent<HTMLDialogElement>) => {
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
      setOpen(false);
    }
  };

  const pickerPlaceholder = t("calcPickerPlaceholder").replace(
    "{count}",
    String(calculators.length)
  );

  return (
    <>
      {triggerLabel ? (
        <button
          type="button"
          className="cb-add-calc-btn mono"
          aria-expanded={open}
          onClick={() => setOpen(true)}
        >
          <span>{triggerLabel}</span>
        </button>
      ) : (
        <button
          type="button"
          className="calc-picker-trigger"
          aria-expanded={open}
          onClick={() => setOpen(true)}
        >
          <span className="calc-picker-trigger-text">
            <span className="calc-picker-name">
              {activeCalc ? calcName(activeCalc.slug, activeCalc.display_name) : value}
            </span>
            <span className="mono calc-picker-slug">{value}</span>
          </span>
          <ChevronDown size={14} aria-hidden="true" className="calc-picker-chevron" />
        </button>
      )}

      <dialog
        ref={dialogRef}
        className="calc-picker-dialog"
        aria-label={t("liveCalculatorLabel")}
        onClose={() => {
          setOpen(false);
          triggerElRef.current?.focus();
        }}
        onClick={handleBackdropClick}
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="calc-picker-head">
          <Search size={14} className="palette-search-icon" aria-hidden="true" />
          <input
            id="calc-picker-search"
            name="calc_picker_search"
            ref={searchRef}
            type="search"
            className="palette-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={pickerPlaceholder}
            aria-label={pickerPlaceholder}
          />
          <button
            type="button"
            className="icon-btn"
            onClick={() => setOpen(false)}
            aria-label={t("calcPickerClose")}
          >
            <X size={14} />
          </button>
        </div>

        <div className="calc-picker-body" role="listbox" aria-label={t("liveCalculatorLabel")}>
          {grouped.length === 0 ? (
            <div className="palette-empty">{t("paletteEmpty")}</div>
          ) : (
            grouped.map((group) => (
              <div key={group.domain} className="calc-picker-group">
                <div className="palette-section-header">{group.label}</div>
                {group.items.map((c) => {
                  const selected = isMulti
                    ? (selectedSlugs ?? []).includes(c.slug)
                    : c.slug === value;
                  const atMax =
                    isMulti && !selected && (selectedSlugs ?? []).length >= maxSelected;
                  return (
                    <button
                      key={c.slug}
                      type="button"
                      role="option"
                      aria-selected={selected}
                      disabled={atMax}
                      className={`calc-picker-option${selected ? " is-selected" : ""}`}
                      onClick={() => {
                        if (isMulti) {
                          onToggleSlug?.(c.slug);
                        } else {
                          onChange?.(c.slug);
                          setOpen(false);
                        }
                      }}
                    >
                      <span className="calc-picker-opt-main">
                        <span className="calc-picker-opt-name">
                          {calcName(c.slug, c.display_name)}
                        </span>
                        <span className="mono calc-picker-opt-slug">{c.slug}</span>
                      </span>
                      {selected && <Check size={14} className="calc-picker-check" aria-hidden="true" />}
                    </button>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </dialog>
    </>
  );
}
