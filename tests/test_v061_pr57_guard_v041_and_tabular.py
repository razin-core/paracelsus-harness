"""PR #57 (v0.6.1 Stage 1): GUARD_VERSION 0.4.1, PR #55 review tails & tabular EHR column guard."""

from __future__ import annotations

import json
from typing import Any

import pytest

from paracelsus_harness import GUARD_VERSION, __version__
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.critical_care import DOMAIN_ANALYTE_ANCHORS
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.guards.anchors import check_analyte_anchor_detail
from paracelsus_harness.guards.grounding import normalize_with_mapping
from paracelsus_harness.guards.tabular import parse_tabular_lab_sheet
from paracelsus_harness.models import EngineOutput


def _nm(val: float, unit: str | None, quote: str) -> dict[str, Any]:
    return {"status": "present", "value": val, "unit": unit, "raw_quote": quote}


def _cr(val: bool | str, quote: str, status: str = "present") -> dict[str, Any]:
    return {"status": status, "value": val, "raw_quote": quote}


def _unm(kind: str = "num") -> dict[str, Any]:
    if kind == "num":
        return {"status": "not_mentioned", "value": None, "unit": None, "raw_quote": None}
    return {"status": "not_mentioned", "value": None, "raw_quote": None}


def _run(calc_id: str, note: str, params: dict[str, Any]) -> EngineOutput:
    eng = ParacelsusEngine(
        adapter=ReplayAdapter(responses=[json.dumps({"parameters": params}, ensure_ascii=False)]),
        model_id="pr57-unit",
        max_repair_turns=0,
    )
    return eng.run_case(
        case_id=f"pr57_{calc_id}",
        calculator_id=calc_id,
        patient_note=note,
        missing_criterion_policy="strict_clinical",
    )


# ---------------------------------------------------------------------------
# 1. Version & PR #55 review tails
# ---------------------------------------------------------------------------


def test_pr57_version_paco2_dedup_and_a_a_gradient_no_info_flag() -> None:
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 6, 0)
    assert tuple(int(p) for p in GUARD_VERSION.split(".")) >= (0, 4, 1)

    paco2_pats = [p.pattern for p in DOMAIN_ANALYTE_ANCHORS["paco2"]]
    assert len(paco2_pats) == len(set(paco2_pats))

    # Q3: a_a_gradient sea-level default emits NO info flag (schema frozen)
    out = _run(
        "a_a_gradient",
        "Patient on room air. PaO2 85 mmHg, PaCO2 40 mmHg.",
        {
            "fio2": _nm(21.0, "%", "room air"),
            "pao2": _nm(85.0, "mmHg", "PaO2 85 mmHg"),
            "paco2": _nm(40.0, "mmHg", "PaCO2 40 mmHg"),
            "atmospheric_pressure": _unm("num"),
        },
    )
    assert out.outcome == "ANSWERED"
    assert out.clinical_flags == []


@pytest.mark.parametrize(
    "note",
    [
        "CBC: WBC 4.0 10^9/L, segs 60%. No bands.",
        "CBC: WBC 4.0 10^9/L, segs 60%, 0% bands.",
        "CBC: WBC 4.0 10^9/L, segs 60%, bands: 0.",
        "CBC: WBC 4.0 10^9/L, segs 60%, bands not seen.",
        "ОАК: лейкоциты 4.0 10^9/л, с/я 60%, п/я 0%.",
        "ОАК: лейкоциты 4.0 10^9/л, с/я 60%, без палочкоядерных.",
        "ЗАК: лейкоцити 4.0 10^9/л, с/я 60%, паличкоядерних не виявлено.",
        "ЗАК: лейкоцити 4.0 10^9/л, с/я 60%, 0% паличкоядерних.",
    ],
)
def test_anc_negated_or_zero_bands_do_not_trigger_missing_bands(note: str) -> None:
    wbc_q = (
        "WBC 4.0 10^9/L"
        if "WBC" in note
        else ("лейкоциты 4.0 10^9/л" if "лейкоциты" in note else "лейкоцити 4.0 10^9/л")
    )
    seg_q = "segs 60%" if "segs" in note else "с/я 60%"
    out = _run(
        "anc",
        note,
        {
            "wbc": _nm(4.0, "10^9/L", wbc_q),
            "neutrophils_percent": _unm("num"),
            "segmented_neutrophils_percent": _nm(60.0, "%", seg_q),
            "bands_percent": _unm("num"),
        },
    )
    assert out.outcome == "ANSWERED", f"False missing_bands on {note!r}: {out.abstain_reasons}"
    assert float(out.calculated_answer or 0.0) == pytest.approx(2.4)
    assert not any(fl.flag_code == "missing_bands" for fl in out.clinical_flags)


@pytest.mark.parametrize(
    "note",
    [
        "CBC: WBC 4.0 10^9/L, segs 60%, bands 12%.",
        "CBC: WBC 4.0 10^9/L, segs 60%, stabs 8%.",
        "ОАК: лейкоциты 4.0 10^9/л, с/я 60%, п/я 8%.",
        "ЗАК: лейкоцити 4.0 10^9/л, с/я 60%, паличкоядерні 6%.",
    ],
)
def test_anc_affirmative_bands_still_fail_closed_when_missing(note: str) -> None:
    wbc_q = (
        "WBC 4.0 10^9/L"
        if "WBC" in note
        else ("лейкоциты 4.0 10^9/л" if "лейкоциты" in note else "лейкоцити 4.0 10^9/л")
    )
    seg_q = "segs 60%" if "segs" in note else "с/я 60%"
    out = _run(
        "anc",
        note,
        {
            "wbc": _nm(4.0, "10^9/L", wbc_q),
            "neutrophils_percent": _unm("num"),
            "segmented_neutrophils_percent": _nm(60.0, "%", seg_q),
            "bands_percent": _unm("num"),
        },
    )
    assert out.outcome == "ABSTAIN"
    assert any(fl.flag_code == "missing_bands" for fl in out.clinical_flags)


# ---------------------------------------------------------------------------
# 2. Tabular EHR/MIS column pre-parser & Gate 1 / multi_value_conflict hooks
# ---------------------------------------------------------------------------


def test_tabular_pipe_tab_and_spaces_mask_reference_column_cleanly() -> None:
    pipe_note = (
        "Мужчина 55 лет.\n"
        "Параметр | Значение | Ед. | Референс\n"
        "Креатинин | 142 | мкмоль/л | 62–106\n"
    )
    out_pipe = _run(
        "ckd_epi_2021_cr",
        pipe_note,
        {
            "age": _nm(55.0, "лет", "55 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(142.0, "мкмоль/л", "Креатинин | 142 | мкмоль/л"),
        },
    )
    assert out_pipe.outcome == "ANSWERED"
    assert out_pipe.multi_value_conflicts == []

    tab_note = (
        "55yo male.\n"
        "Test\tResult\tUnits\tRef Range\n"
        "Creatinine\t1.6\tmg/dL\t0.7 - 1.3\n"
    )
    out_tab = _run(
        "ckd_epi_2021_cr",
        tab_note,
        {
            "age": _nm(55.0, "years", "55yo"),
            "sex": _cr("Male", "male"),
            "creatinine": _nm(1.6, "mg/dL", "Creatinine\t1.6\tmg/dL"),
        },
    )
    assert out_tab.outcome == "ANSWERED"
    assert out_tab.multi_value_conflicts == []

    ineq_note = (
        "Чоловік 55 років.\n"
        "Показник | Результат | Од. вим. | Норма\n"
        "Креатинін | 142 | мкмоль/л | < 115\n"
    )
    out_ineq = _run(
        "ckd_epi_2021_cr",
        ineq_note,
        {
            "age": _nm(55.0, "років", "55 років"),
            "sex": _cr("Male", "Чоловік"),
            "creatinine": _nm(142.0, "мкмоль/л", "Креатинін | 142 | мкмоль/л"),
        },
    )
    assert out_ineq.outcome == "ANSWERED"
    assert out_ineq.multi_value_conflicts == []

    spaces_note = (
        "55yo male.\n"
        "Test        Result   Units    Ref Range\n"
        "Creatinine  1.6      mg/dL    0.7-1.3\n"
        "BUN         22       mg/dL    7-20\n"
    )
    info_sp = parse_tabular_lab_sheet(spaces_note)
    assert len(info_sp.rows) == 3
    assert len(info_sp.reference_spans) == 2
    out_sp = _run(
        "ckd_epi_2021_cr",
        spaces_note,
        {
            "age": _nm(55.0, "years", "55yo"),
            "sex": _cr("Male", "male"),
            "creatinine": _nm(1.6, "mg/dL", "Creatinine  1.6      mg/dL"),
        },
    )
    assert out_sp.outcome == "ANSWERED"
    assert out_sp.multi_value_conflicts == []


def test_tabular_row_boundary_prevents_cross_row_anchor_bleed() -> None:
    note = (
        "Креатинин | 142 | мкмоль/л | 62-106\n"
        "Мочевина | 8.4 | ммоль/л | 2.5-8.3\n"
    )
    info = parse_tabular_lab_sheet(note)
    assert len(info.rows) == 2
    norm_note, norm_to_orig = normalize_with_mapping(note)
    row2_start_orig = info.rows[1].start_offset
    min_pos = next(i for i, o in enumerate(norm_to_orig) if o >= row2_start_orig)
    idx_84 = norm_note.index("8.4")
    # Bounded to row 2, nearest anchor is Мочевина (bun), NOT Креатинин (creatinine)
    passed_bun, vac_bun = check_analyte_anchor_detail(
        norm_note, idx_84, idx_84 + 3, "bun", 8.4, min_left_pos=min_pos
    )
    assert passed_bun and not vac_bun
    passed_cr, vac_cr = check_analyte_anchor_detail(
        norm_note, idx_84, idx_84 + 3, "creatinine", 8.4, min_left_pos=min_pos
    )
    assert not passed_cr and not vac_cr

    # End-to-end: unlabelled row 2 does NOT steal Креатинин anchor from row 1
    unlabelled = (
        "Мужчина 55 лет.\n"
        "Креатинин | 142 | мкмоль/л | 62-106\n"
        "Неизвестный | 88 | мкмоль/л | 50-100\n"
    )
    out_cr = _run(
        "ckd_epi_2021_cr",
        unlabelled,
        {
            "age": _nm(55.0, "лет", "55 лет"),
            "sex": _cr("Male", "Мужчина"),
            "creatinine": _nm(142.0, "мкмоль/л", "Креатинин | 142 | мкмоль/л"),
        },
    )
    assert out_cr.outcome == "ANSWERED"
    assert out_cr.multi_value_conflicts == []


@pytest.mark.parametrize(
    ("note", "cr_quote"),
    [
        (
            "Мужчина 55 лет.\n"
            "Параметр | 01.01 | 02.01 | Ед.\n"
            "Креатинин | 90 | 240 | мкмоль/л\n",
            "Креатинин | 90 | 240 | мкмоль/л",
        ),
        (
            "Мужчина 55 лет.\n"
            "Креатинин | 90 | 240 | мкмоль/л\n",
            "Креатинин | 90 | 240 | мкмоль/л",
        ),
        (
            "55yo male.\n"
            "Creatinine\t1.0\t2.6\tmg/dL\n",
            "Creatinine\t1.0\t2.6\tmg/dL",
        ),
    ],
)
def test_tabular_dynamic_multi_date_table_preserves_multi_value_conflict(
    note: str, cr_quote: str
) -> None:
    is_en = "55yo" in note
    out = _run(
        "ckd_epi_2021_cr",
        note,
        {
            "age": _nm(55.0, "years" if is_en else "лет", "55yo" if is_en else "55 лет"),
            "sex": _cr("Male", "male" if is_en else "Мужчина"),
            "creatinine": _nm(1.0 if is_en else 90.0, "mg/dL" if is_en else "мкмоль/л", cr_quote),
        },
    )
    assert out.outcome == "ABSTAIN", f"Dynamic 2-date table missed conflict on {note!r}"
    assert "multi_value_conflict" in out.abstain_reasons
    assert len(out.multi_value_conflicts) == 1


def test_prose_double_spaces_never_classified_as_table_or_masked() -> None:
    prose_vitals = "BP 120/80 mmHg  HR 110 bpm  RR 24"
    assert parse_tabular_lab_sheet(prose_vitals).rows == ()
    out_map = _run(
        "map",
        prose_vitals,
        {
            "sbp": _nm(120.0, "mmHg", "BP 120/80 mmHg"),
            "dbp": _nm(80.0, "mmHg", "BP 120/80 mmHg"),
        },
    )
    assert out_map.outcome == "ANSWERED"
    assert float(out_map.calculated_answer or 0.0) == pytest.approx(93.3333, abs=1e-2)

    prose_conflict = "55yo male. Cr 1.2 mg/dL  Cr 2.4 mg/dL"
    assert parse_tabular_lab_sheet(prose_conflict).rows == ()
    out_conf = _run(
        "ckd_epi_2021_cr",
        prose_conflict,
        {
            "age": _nm(55.0, "years", "55yo"),
            "sex": _cr("Male", "male"),
            "creatinine": _nm(1.2, "mg/dL", "Cr 1.2 mg/dL"),
        },
    )
    assert out_conf.outcome == "ABSTAIN"
    assert "multi_value_conflict" in out_conf.abstain_reasons


def test_tabular_hallucinated_value_from_reference_column_rejected_by_gate1() -> None:
    note = (
        "Мужчина 55 лет.\n"
        "Параметр | Значение | Ед. | Референс\n"
        "Креатинин | 142 | мкмоль/л | 62-106\n"
    )
    for bad_quote in ("62-106", "Креатинин | 142 | мкмоль/л | 62-106"):
        out = _run(
            "ckd_epi_2021_cr",
            note,
            {
                "age": _nm(55.0, "лет", "55 лет"),
                "sex": _cr("Male", "Мужчина"),
                "creatinine": _nm(106.0, "мкмоль/л", bad_quote),
            },
        )
        assert out.outcome == "ABSTAIN", f"Hallucinated ref value leaked on quote={bad_quote!r}"
