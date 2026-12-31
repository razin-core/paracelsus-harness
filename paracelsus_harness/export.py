"""Deterministic (0 ms, 0 LLM) clinical summary exporter for Paracelsus Harness.

Generates reproducible Markdown or plain-text summaries strictly from Plane 1 verified
``EngineOutput`` records. Unverified Plane 2 AI commentary is NEVER included unless
``include_unverified_notes=True`` is explicitly requested, in which case it is placed
under a dedicated warning banner at the end of the document.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from paracelsus_harness import GUARD_VERSION, REGULATORY_DISCLAIMER, __version__
from paracelsus_harness.bundles import (
    CrossCardScalarConflict,
    build_bundle_follow_up,
    detect_cross_card_scalar_conflicts,
)
from paracelsus_harness.calculators.registry import get_calculator_spec
from paracelsus_harness.models import EngineOutput

ExportFormat = Literal["markdown", "plain_text"]
ExportLanguage = Literal["en", "uk", "ru"]

_LABELS: dict[ExportLanguage, dict[str, str]] = {
    "en": {
        "title": "Paracelsus Harness — Verified Clinical Calculation Summary",
        "meta_generated": "Generated (UTC)",
        "meta_versions": "Harness / Guard",
        "meta_model": "Model / GGUF SHA-256",
        "meta_input_hash": "Input Note SHA-256",
        "sec_overview": "Summary of Verified Calculations (Plane 1 · Gate 1–3)",
        "sec_conflicts": "Cross-Card Scalar Conflicts",
        "sec_details": "Parameter Provenance & Evidence",
        "sec_followup": "Missing / Unmentioned Criteria Checklist",
        "sec_unverified": "Unverified AI Discussion (Plane 2 — NOT Checked by Gate 1–3)",
        "unverified_warning": (
            "The text below is free-form AI commentary from Plane 2. It has NOT been "
            "verified by Gates 1–3 and must not alter or replace the verified calculations above."
        ),
        "col_calc": "Calculator",
        "col_outcome": "Outcome",
        "col_result": "Result / Bounds",
        "col_missing": "Missing",
        "col_flags": "Flags",
        "col_param": "Parameter",
        "col_status": "Status",
        "col_value": "Normalized Value",
        "col_prov": "Provenance",
        "col_quote": "Verbatim Quote",
        "no_missing": "All required criteria were captured; no missing items.",
        "none": "—",
    },
    "uk": {
        "title": "Paracelsus Harness — Верифікована зведена картка розрахунків",
        "meta_generated": "Сформовано (UTC)",
        "meta_versions": "Harness / Guard",
        "meta_model": "Модель / GGUF SHA-256",
        "meta_input_hash": "SHA-256 тексту виписки",
        "sec_overview": "Зведення верифікованих розрахунків (Plane 1 · Гейти 1–3)",
        "sec_conflicts": "Конфлікти скалярів між шкалами",
        "sec_details": "Параметри, походження та цитати",
        "sec_followup": "Чеклист неуточнених критеріїв (що доспитати)",
        "sec_unverified": "Неверифікований коментар ШІ (Plane 2 — НЕ перевірено Гейтами 1–3)",
        "unverified_warning": (
            "Наведений нижче текст — вільний коментар ШІ з Plane 2. Він НЕ проходив "
            "перевірку Гейтами 1–3 і не може змінювати або замінювати верифіковані розрахунки."
        ),
        "col_calc": "Калькулятор",
        "col_outcome": "Статус",
        "col_result": "Результат / Межі",
        "col_missing": "Не згадано",
        "col_flags": "Прапорці",
        "col_param": "Параметр",
        "col_status": "Критерій",
        "col_value": "Нормалізоване значення",
        "col_prov": "Джерело",
        "col_quote": "Дослівна цитата",
        "no_missing": "Усі необхідні критерії зібрано; пропусків немає.",
        "none": "—",
    },
    "ru": {
        "title": "Paracelsus Harness — Верифицированная сводка расчётов",
        "meta_generated": "Сформировано (UTC)",
        "meta_versions": "Harness / Guard",
        "meta_model": "Модель / GGUF SHA-256",
        "meta_input_hash": "SHA-256 текста выписки",
        "sec_overview": "Сводка верифицированных расчётов (Plane 1 · Гейты 1–3)",
        "sec_conflicts": "Конфликты скаляров между шкалами",
        "sec_details": "Параметры, происхождение и цитаты",
        "sec_followup": "Чеклист недостающих критериев (что доспросить)",
        "sec_unverified": "Неверифицированный комментарий ИИ (Plane 2 — НЕ проверено Гейтами 1–3)",
        "unverified_warning": (
            "Текст ниже — свободный комментарий ИИ из Plane 2. Он НЕ проверялся "
            "Гейтами 1–3 и не может изменять или подменять верифицированные расчёты."
        ),
        "col_calc": "Калькулятор",
        "col_outcome": "Итог",
        "col_result": "Результат / Границы",
        "col_missing": "Пропуски",
        "col_flags": "Флаги",
        "col_param": "Параметр",
        "col_status": "Статус",
        "col_value": "Нормализованное значение",
        "col_prov": "Источник",
        "col_quote": "Дословная цитата",
        "no_missing": "Все необходимые критерии собраны; пропусков нет.",
        "none": "—",
    },
}


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _redact_quote(raw_quote: str) -> str:
    digest = hashlib.sha256(raw_quote.encode("utf-8")).hexdigest()[:12]
    return f"[REDACTED sha256={digest} len={len(raw_quote)}]"


def _format_num(value: float | int) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int) or float(value).is_integer():
        return str(int(value))
    return f"{float(value):.3f}".rstrip("0").rstrip(".")


def _format_result(out: EngineOutput, none_label: str) -> str:
    if out.calculated_answer is not None:
        return _format_num(out.calculated_answer)
    if out.provisional_answer is not None and out.answer_bounds is not None:
        return (
            f"{_format_num(out.provisional_answer)} "
            f"[{_format_num(out.answer_bounds.min)}..{_format_num(out.answer_bounds.max)}]"
        )
    if out.answer_bounds is not None:
        return f"[{_format_num(out.answer_bounds.min)}..{_format_num(out.answer_bounds.max)}]"
    return none_label


def _effective_status_for_output(out: EngineOutput) -> dict[str, str]:
    last_guard = out.turns[-1].guard_result if out.turns else None
    norm = dict(last_guard.normalized_params) if last_guard else {}
    unm = set(out.unmentioned_fields)
    violated = {v.field_name for v in last_guard.violations} if last_guard else set()
    prov = dict(out.parameter_provenance)
    res: dict[str, str] = {}
    for fname in set(norm) | unm | set(prov):
        p = prov.get(fname)
        if p == "operator_supplied" and fname in norm:
            v = norm[fname]
            res[fname] = ("present" if v else "absent") if isinstance(v, bool) else "present"
        elif fname in unm or p == "default_zero_fill":
            res[fname] = "not_mentioned"
        elif fname in violated:
            res[fname] = "violated"
        elif fname in norm:
            v = norm[fname]
            res[fname] = ("present" if v else "absent") if isinstance(v, bool) else "present"
    return res


def render_clinical_summary(
    case_outputs: Sequence[EngineOutput],
    *,
    export_format: ExportFormat = "markdown",
    language: ExportLanguage = "en",
    redact: bool = False,
    include_unverified_notes: bool = False,
    unverified_notes: str | None = None,
    patient_note: str | None = None,
    conflicts: Sequence[CrossCardScalarConflict] | None = None,
    generated_at_utc: str | None = None,
) -> str:
    """Deterministically render a verified clinical calculation summary (0 ms, 0 LLM)."""
    if not case_outputs:
        raise ValueError("At least one EngineOutput is required to export a clinical summary.")

    lbl = _LABELS[language]
    ts = generated_at_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    cards_map: Mapping[str, EngineOutput] = {o.calculator_id: o for o in case_outputs}
    resolved_conflicts = (
        list(conflicts) if conflicts is not None else detect_cross_card_scalar_conflicts(cards_map)
    )
    _, checklist = build_bundle_follow_up(cards_map)

    first_prov = case_outputs[0].provenance
    model_id = first_prov.model_id
    gguf_sha = first_prov.gguf_sha256 or "skipped (interactive)"
    input_hash = (
        hashlib.sha256(patient_note.encode("utf-8")).hexdigest()
        if patient_note is not None
        else first_prov.input_hash
    )

    lines: list[str] = []
    is_md = export_format == "markdown"

    if is_md:
        lines.append(f"# {lbl['title']}")
        lines.append("")
        lines.append(f"> [!IMPORTANT] {REGULATORY_DISCLAIMER}")
        lines.append("")
        lines.append(f"- **{lbl['meta_generated']}:** `{ts}`")
        lines.append(f"- **{lbl['meta_versions']}:** `v{__version__}` / `guard {GUARD_VERSION}`")
        lines.append(f"- **{lbl['meta_model']}:** `{model_id}` (`{gguf_sha}`)")
        lines.append(f"- **{lbl['meta_input_hash']}:** `{input_hash}`")
        lines.append("")
        lines.append(f"## {lbl['sec_overview']}")
        lines.append("")
        lines.append(
            f"| {lbl['col_calc']} | {lbl['col_outcome']} | {lbl['col_result']} | "
            f"{lbl['col_missing']} | {lbl['col_flags']} |"
        )
        lines.append("| :--- | :--- | :--- | ---: | :--- |")
    else:
        lines.append(lbl["title"])
        lines.append("=" * len(lbl["title"]))
        lines.append(REGULATORY_DISCLAIMER)
        lines.append(f"{lbl['meta_generated']}: {ts}")
        lines.append(f"{lbl['meta_versions']}: v{__version__} / guard {GUARD_VERSION}")
        lines.append(f"{lbl['meta_model']}: {model_id} ({gguf_sha})")
        lines.append(f"{lbl['meta_input_hash']}: {input_hash}")
        lines.append("")
        lines.append(lbl["sec_overview"])
        lines.append("-" * len(lbl["sec_overview"]))

    for out in case_outputs:
        spec = get_calculator_spec(out.calculator_id)
        result_str = _format_result(out, lbl["none"])
        flag_codes = [f.flag_code for f in out.clinical_flags]
        flags_str = ", ".join(flag_codes) if flag_codes else lbl["none"]
        if is_md:
            lines.append(
                f"| {_escape_md_cell(spec.display_name)} (`{spec.slug}`) | "
                f"`{out.outcome}` | `{_escape_md_cell(result_str)}` | "
                f"{len(out.unmentioned_fields)} | {_escape_md_cell(flags_str)} |"
            )
        else:
            lines.append(
                f"- {spec.display_name} ({spec.slug}): {out.outcome} | "
                f"{result_str} | missing={len(out.unmentioned_fields)} | flags={flags_str}"
            )

    if resolved_conflicts:
        lines.append("")
        lines.append(f"## {lbl['sec_conflicts']}" if is_md else lbl["sec_conflicts"])
        lines.append("")
        for c in resolved_conflicts:
            if is_md:
                lines.append(f"- **[{c.flag_code}]** `{c.concept_id}`: {c.message}")
            else:
                lines.append(f"! [{c.flag_code}] {c.concept_id}: {c.message}")

    lines.append("")
    lines.append(f"## {lbl['sec_details']}" if is_md else lbl["sec_details"])
    for out in case_outputs:
        spec = get_calculator_spec(out.calculator_id)
        last_guard = out.turns[-1].guard_result if out.turns else None
        norm = dict(last_guard.normalized_params) if last_guard else {}
        spans_by_field: dict[str, str] = {}
        if last_guard is not None:
            for sp in last_guard.verified_spans:
                spans_by_field.setdefault(sp.field_name, sp.raw_quote)
        eff_status = _effective_status_for_output(out)

        lines.append("")
        lines.append(
            f"### {spec.display_name} (`{spec.slug}`)"
            if is_md
            else f"* {spec.display_name} ({spec.slug})"
        )
        if is_md:
            lines.append("")
            lines.append(
                f"| {lbl['col_param']} | {lbl['col_status']} | {lbl['col_value']} | "
                f"{lbl['col_prov']} | {lbl['col_quote']} |"
            )
            lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for policy in spec.fields:
            fname = policy.name
            st = eff_status.get(fname, "missing")
            raw_val = norm.get(fname)
            if raw_val is None:
                val_str = lbl["none"]
            elif isinstance(raw_val, bool):
                val_str = "True" if raw_val else "False"
            elif isinstance(raw_val, (int, float)):
                unit = policy.canonical_unit
                u_part = f" {unit}" if unit and unit != "dimensionless" else ""
                val_str = f"{_format_num(raw_val)}{u_part}"
            else:
                val_str = str(raw_val)
            prov = out.parameter_provenance.get(fname, "missing")
            quote = spans_by_field.get(fname)
            if quote is None:
                quote_str = lbl["none"]
            elif redact:
                quote_str = _redact_quote(quote)
            else:
                quote_str = f'"{quote}"'
            if is_md:
                lines.append(
                    f"| `{fname}` | `{st}` | `{_escape_md_cell(val_str)}` | "
                    f"`{prov}` | {_escape_md_cell(quote_str)} |"
                )
            else:
                lines.append(
                    f"  - {fname}: status={st}, value={val_str}, prov={prov}, quote={quote_str}"
                )

    lines.append("")
    lines.append(f"## {lbl['sec_followup']}" if is_md else lbl["sec_followup"])
    lines.append("")
    if not checklist:
        lines.append(lbl["no_missing"])
    else:
        for item in checklist:
            calcs = ", ".join(item.calculator_ids)
            unit_hint = f" ({item.canonical_unit})" if item.canonical_unit else ""
            if is_md:
                lines.append(
                    f"- [ ] **`{item.field_name}`**{unit_hint} [{calcs}]: {item.description}"
                )
            else:
                lines.append(f"[ ] {item.field_name}{unit_hint} [{calcs}]: {item.description}")

    # Plane 2 opt-in isolation: NEVER emitted unless include_unverified_notes=True
    if include_unverified_notes and unverified_notes and unverified_notes.strip():
        lines.append("")
        if is_md:
            lines.append(f"## {lbl['sec_unverified']}")
            lines.append("")
            lines.append(f"> [!WARNING] {lbl['unverified_warning']}")
            lines.append("")
            lines.append(unverified_notes.strip())
        else:
            lines.append(lbl["sec_unverified"])
            lines.append(f"WARNING: {lbl['unverified_warning']}")
            lines.append("")
            lines.append(unverified_notes.strip())

    return "\n".join(lines).rstrip() + "\n"
