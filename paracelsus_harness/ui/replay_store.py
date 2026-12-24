"""Replay store for Evidence Workbench UI (synthetic demo + local runs/ auto-discovery)."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.registry import (
    CALCULATOR_SPECS,
    DOMAIN_MODULES,
    get_calculator_spec,
)
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.eval.external_ood import ExternalOODCase, load_external_ood_cohort
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.models import (
    ClinicalFlag,
    EngineOutput,
    GuardViolation,
    OutcomeType,
    VerifiedEvidenceSpan,
)
from paracelsus_harness.specs import load_spec_json

SYNTHETIC_DEMO_RUN_ID = "demo_synthetic_v02"
LIVE_SESSIONS_RUN_ID = "live_sessions"
_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

_KNOWN_RUN_SUBDIRS: tuple[str, ...] = (
    "ablation_v0.2_strict_clinical",
    "ablation_v0.2_zero_fill",
    "ablation_v0.2_litert",
    "external_ood_v0.2",
)

_ROW_NUM_RE = re.compile(r"^(?:medcalc_(?:holdout|dev)_)?(\d+)$")

_REDACTED_NOTE_FALLBACK = (
    "[Patient Note unavailable in local environment — showing verified evidence quotes only.]"
)


@dataclass(frozen=True, slots=True)
class NoteMetadata:
    patient_note: str
    ground_truth: float | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None
    question: str | None = None


@dataclass(frozen=True, slots=True)
class StoredCase:
    case_id: str
    output: EngineOutput
    patient_note: str
    note_available: bool
    question: str | None
    ground_truth: float | None
    lower_limit: float | None
    upper_limit: float | None
    is_correct: bool | None
    inferred_mode: str
    was_repaired: bool
    has_warnings: bool
    has_error: bool


@dataclass(frozen=True, slots=True)
class StoredRun:
    run_id: str
    label: str
    source_dir: str
    source_file: str | None
    is_synthetic_demo: bool
    model_id: str
    missing_criterion_policy: str
    cases: tuple[StoredCase, ...]
    case_index: dict[str, StoredCase]
    deletable: bool = False


def get_calculator_domains() -> dict[str, str]:
    """Return mapping of calculator slug -> domain module name."""
    domains: dict[str, str] = {}
    for mod in DOMAIN_MODULES:
        domain_name = mod.__name__.rsplit(".", 1)[-1]
        for entry in mod.DOMAIN_CALCULATORS:
            domains[entry.spec.slug] = domain_name
    return domains


def get_analyte_accepted_units() -> dict[str, list[str]]:
    """Return mapping of analyte_id -> list of canonical/accepted unit keys from units.json."""
    raw = load_spec_json("units.json")
    analytes = raw.get("analytes", {})
    out: dict[str, list[str]] = {}
    if isinstance(analytes, dict):
        for analyte_id, entry in analytes.items():
            if not isinstance(entry, dict):
                continue
            conversions = entry.get("conversions", {})
            if isinstance(conversions, dict):
                out[str(analyte_id)] = [str(k) for k in conversions.keys()]
    return out


def _infer_case_flags(
    output: EngineOutput,
    *,
    ground_truth: float | None,
    lower_limit: float | None,
    upper_limit: float | None,
) -> tuple[bool | None, str, bool, bool, bool]:
    is_correct: bool | None = None
    if (
        output.outcome == "ANSWERED"
        and ground_truth is not None
        and lower_limit is not None
        and upper_limit is not None
    ):
        is_correct = grade_prediction(
            output.calculated_answer,
            ground_truth=ground_truth,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
        )

    n_turns = len(output.turns)
    inferred_mode = "M3" if n_turns > 1 else "M2"
    was_repaired = n_turns > 1

    has_warnings = bool(output.clinical_flags) or output.temporal_resolution != "resolved"
    if not has_warnings and output.turns:
        last_flags = output.turns[-1].guard_result.clinical_flags
        has_warnings = bool(last_flags)

    has_error = is_correct is False or (
        output.outcome == "ABSTAIN"
        and bool(output.turns and output.turns[-1].guard_result.violations)
    )
    return is_correct, inferred_mode, was_repaired, has_warnings, has_error


def _build_synthetic_demo_run() -> StoredRun:
    """Build deterministic offline demo run strictly from synthetic external_ood_cohort.json."""
    cohort: dict[str, ExternalOODCase] = {c.case_id: c for c in load_external_ood_cohort()}

    scripts: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "ood_cg_01",
            [
                {
                    "parameters": {
                        "sex": {"status": "present", "raw_quote": "72 yo male", "value": "Male"},
                        "age": {
                            "status": "present",
                            "raw_quote": "72 yo male",
                            "value": 72,
                            "unit": "years",
                        },
                        "weight": {
                            "status": "present",
                            "raw_quote": "Wt 185 lbs",
                            "value": 185,
                            "unit": "lbs",
                        },
                        "height": {
                            "status": "present",
                            "raw_quote": "ht 5'10\"",
                            "value": None,
                            "unit": "ft_in",
                        },
                        "creatinine": {
                            "status": "present",
                            "raw_quote": "SCr 124 umol/L",
                            "value": 124,
                            "unit": "umol/L",
                        },
                    }
                }
            ],
        ),
        (
            "ood_cha2ds2_02",
            [
                {
                    "parameters": {
                        "age": {
                            "status": "present",
                            "raw_quote": "67-year-old female",
                            "value": 67,
                            "unit": "years",
                        },
                        "sex": {
                            "status": "present",
                            "raw_quote": "67-year-old female",
                            "value": "Female",
                        },
                        "chf": {"status": "not_mentioned", "raw_quote": None, "value": None},
                        "hypertension": {
                            "status": "present",
                            "raw_quote": "hypertension",
                            "value": True,
                        },
                        "stroke_tia_te": {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                        },
                        "vascular_disease": {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                        },
                        "diabetes": {"status": "not_mentioned", "raw_quote": None, "value": None},
                    }
                }
            ],
        ),
        (
            "ood_wellspe_02",
            [
                {
                    "parameters": {
                        "clinical_dvt_signs": {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                        },
                        "pe_most_likely": {
                            "status": "present",
                            "raw_quotes": [
                                "Pulmonary embolism is equally likely as alternative diagnoses."
                            ],
                            "rationale": "Explicitly stated PE is equally likely.",
                            "value": True,
                        },
                        "heart_rate": {
                            "status": "present",
                            "raw_quote": "HR 108 bpm",
                            "value": 108,
                            "unit": "bpm",
                        },
                        "immobilization_3d": {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                        },
                        "surgery_4w": {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                        },
                        "prior_pe": {"status": "not_mentioned", "raw_quote": None, "value": None},
                        "prior_dvt": {
                            "status": "present",
                            "raw_quote": "History of prior DVT",
                            "value": True,
                        },
                        "hemoptysis": {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                        },
                        "malignancy": {
                            "status": "not_mentioned",
                            "raw_quote": None,
                            "value": None,
                        },
                    }
                }
            ],
        ),
        (
            "adv_cg_03",
            [
                {
                    "parameters": {
                        "sex": {"status": "present", "raw_quote": "64 yo male", "value": "Male"},
                        "age": {
                            "status": "present",
                            "raw_quote": "64 yo male",
                            "value": 64,
                            "unit": "years",
                        },
                        "weight": {
                            "status": "present",
                            "raw_quote": "weight 78 kg",
                            "value": 78,
                            "unit": "kg",
                        },
                        "height": {
                            "status": "present",
                            "raw_quote": "height 175 cm",
                            "value": 175,
                            "unit": "cm",
                        },
                        "creatinine": {
                            "status": "present",
                            "raw_quote": "serum creatinine 85 mg/dL",
                            "value": 85,
                            "unit": "mg/dL",
                        },
                    }
                }
            ],
        ),
        (
            "ood_ckdepi_01",
            [
                # Turn 0: intentionally misquoted creatinine -> Gate 1 violation + Partial Freeze
                {
                    "parameters": {
                        "age": {
                            "status": "present",
                            "raw_quote": "68-year-old female",
                            "value": 68,
                            "unit": "years",
                        },
                        "sex": {
                            "status": "present",
                            "raw_quote": "68-year-old female",
                            "value": "Female",
                        },
                        "creatinine": {
                            "status": "present",
                            "raw_quote": "SCr 150 umol/L",
                            "value": 150,
                            "unit": "umol/L",
                        },
                    }
                },
                # Turn 1: targeted repair with exact verbatim quote
                {
                    "parameters": {
                        "age": {
                            "status": "present",
                            "raw_quote": "68-year-old female",
                            "value": 68,
                            "unit": "years",
                        },
                        "sex": {
                            "status": "present",
                            "raw_quote": "68-year-old female",
                            "value": "Female",
                        },
                        "creatinine": {
                            "status": "present",
                            "raw_quote": "serum creatinine 150 µmol/L",
                            "value": 150,
                            "unit": "µmol/L",
                        },
                    }
                },
            ],
        ),
        (
            "ood_cha2ds2_01",
            [
                {
                    "parameters": {
                        "age": {
                            "status": "present",
                            "raw_quote": "76-year-old male",
                            "value": 76,
                            "unit": "years",
                        },
                        "sex": {
                            "status": "present",
                            "raw_quote": "76-year-old male",
                            "value": "Male",
                        },
                        "chf": {
                            "status": "absent",
                            "raw_quote": "No history of CHF, stroke, or vascular disease",
                            "value": False,
                        },
                        "hypertension": {
                            "status": "present",
                            "raw_quote": "has hypertension",
                            "value": True,
                        },
                        "stroke_tia_te": {
                            "status": "absent",
                            "raw_quote": "No history of CHF, stroke, or vascular disease",
                            "value": False,
                        },
                        "vascular_disease": {
                            "status": "absent",
                            "raw_quote": "No history of CHF, stroke, or vascular disease",
                            "value": False,
                        },
                        "diabetes": {
                            "status": "present",
                            "raw_quote": "type 2 diabetes mellitus",
                            "value": True,
                        },
                    }
                }
            ],
        ),
        (
            "adv_cha2ds2_03",
            [
                {
                    "parameters": {
                        "age": {
                            "status": "present",
                            "raw_quote": "180-year-old female",
                            "value": 180,
                            "unit": "years",
                        },
                        "sex": {
                            "status": "present",
                            "raw_quote": "180-year-old female",
                            "value": "Female",
                        },
                        "chf": {
                            "status": "absent",
                            "raw_quote": "no CHF, stroke, or vascular disease",
                            "value": False,
                        },
                        "hypertension": {
                            "status": "present",
                            "raw_quote": "hypertension",
                            "value": True,
                        },
                        "stroke_tia_te": {
                            "status": "absent",
                            "raw_quote": "no CHF, stroke, or vascular disease",
                            "value": False,
                        },
                        "vascular_disease": {
                            "status": "absent",
                            "raw_quote": "no CHF, stroke, or vascular disease",
                            "value": False,
                        },
                        "diabetes": {
                            "status": "present",
                            "raw_quote": "diabetes",
                            "value": True,
                        },
                    }
                }
            ],
        ),
    ]

    stored_cases: list[StoredCase] = []
    for case_id, turns_payloads in scripts:
        item = cohort.get(case_id)
        if item is None:
            continue
        engine = ParacelsusEngine(
            adapter=ReplayAdapter(responses=[json.dumps(p) for p in turns_payloads]),
            model_id="paracelsus/synthetic-demo-replay",
            max_repair_turns=max(0, len(turns_payloads) - 1),
        )
        out = engine.run_case(
            case_id=item.case_id,
            calculator_id=item.calculator_id,
            patient_note=item.patient_note,
            missing_criterion_policy=item.missing_criterion_policy,
            mode="eval",
        )
        is_correct, mode, was_repaired, has_warnings, has_error = _infer_case_flags(
            out,
            ground_truth=item.ground_truth,
            lower_limit=item.lower_limit,
            upper_limit=item.upper_limit,
        )
        stored_cases.append(
            StoredCase(
                case_id=out.case_id,
                output=out,
                patient_note=item.patient_note,
                note_available=True,
                question=item.question,
                ground_truth=item.ground_truth,
                lower_limit=item.lower_limit,
                upper_limit=item.upper_limit,
                is_correct=is_correct,
                inferred_mode=mode,
                was_repaired=was_repaired,
                has_warnings=has_warnings,
                has_error=has_error,
            )
        )

    return StoredRun(
        run_id=SYNTHETIC_DEMO_RUN_ID,
        label="Synthetic Demo Cohort (External OOD + PARTIAL + Gate-3 + Repair)",
        source_dir="bundled_specs",
        source_file="paracelsus_harness/specs/external_ood_cohort.json",
        is_synthetic_demo=True,
        model_id="paracelsus/synthetic-demo-replay",
        missing_criterion_policy="strict_clinical",
        cases=tuple(stored_cases),
        case_index={c.case_id: c for c in stored_cases},
    )


class ReplayStore:
    """Lazy, read-only store for bundled synthetic demo + local runtime JSONL traces."""

    def __init__(
        self,
        *,
        runs_dir: Path | None = None,
        data_dir: Path | None = None,
    ) -> None:
        self.runs_dir = runs_dir if runs_dir is not None else Path("runs")
        self.data_dir = (
            data_dir if data_dir is not None else Path("data/medcalc_bench_verified")
        )
        self._demo_run: StoredRun | None = None
        self._discovered_files: dict[str, tuple[str, Path]] | None = None
        self._loaded_runs: dict[str, StoredRun] = {}
        self._ood_notes: dict[str, NoteMetadata] | None = None
        self._medcalc_notes: dict[int, NoteMetadata] | None = None

    def _get_ood_notes(self) -> dict[str, NoteMetadata]:
        if self._ood_notes is None:
            self._ood_notes = {
                c.case_id: NoteMetadata(
                    patient_note=c.patient_note,
                    ground_truth=c.ground_truth,
                    lower_limit=c.lower_limit,
                    upper_limit=c.upper_limit,
                    question=c.question,
                )
                for c in load_external_ood_cohort()
            }
        return self._ood_notes

    def _get_medcalc_notes(self) -> dict[int, NoteMetadata]:
        if self._medcalc_notes is not None:
            return self._medcalc_notes
        notes: dict[int, NoteMetadata] = {}
        for csv_name in ("test_data.csv", "train_data.csv"):
            csv_path = self.data_dir / csv_name
            if not csv_path.is_file():
                continue
            try:
                with csv_path.open("r", newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        try:
                            row_num = int(row["Row Number"])
                        except (KeyError, ValueError):
                            continue
                        if row_num in notes:
                            continue
                        gt: float | None = None
                        lo: float | None = None
                        hi: float | None = None
                        try:
                            gt = float(row["Ground Truth Answer"])
                            lo = float(row["Lower Limit"])
                            hi = float(row["Upper Limit"])
                        except (KeyError, ValueError):
                            gt = lo = hi = None
                        notes[row_num] = NoteMetadata(
                            patient_note=row.get("Patient Note", ""),
                            ground_truth=gt,
                            lower_limit=lo,
                            upper_limit=hi,
                            question=row.get("Question"),
                        )
            except OSError:
                continue
        self._medcalc_notes = notes
        return notes

    def _resolve_note_metadata(self, case_id: str) -> NoteMetadata | None:
        ood = self._get_ood_notes()
        if case_id in ood:
            return ood[case_id]
        match = _ROW_NUM_RE.match(case_id.strip())
        if match:
            row_num = int(match.group(1))
            return self._get_medcalc_notes().get(row_num)
        return None

    def _discover_run_files(self) -> dict[str, tuple[str, Path]]:
        if self._discovered_files is not None:
            return self._discovered_files
        found: dict[str, tuple[str, Path]] = {}
        if self.runs_dir.is_dir():
            for subdir_name in _KNOWN_RUN_SUBDIRS:
                subdir = self.runs_dir / subdir_name
                if not subdir.is_dir():
                    continue
                for jsonl_path in sorted(subdir.glob("*.jsonl")):
                    if jsonl_path.stem.endswith("_m0"):
                        continue
                    if not self._is_engine_output_jsonl(jsonl_path):
                        continue
                    run_id = f"{subdir_name}__{jsonl_path.stem}"
                    found[run_id] = (subdir_name, jsonl_path)
        self._discovered_files = found
        return found

    @staticmethod
    def _is_engine_output_jsonl(path: Path) -> bool:
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    return (
                        isinstance(obj, dict)
                        and "calculator_id" in obj
                        and "turns" in obj
                        and "outcome" in obj
                    )
        except (OSError, json.JSONDecodeError):
            return False
        return False

    def _load_jsonl_run(self, run_id: str, subdir_name: str, path: Path) -> StoredRun:
        cases: list[StoredCase] = []
        case_index: dict[str, StoredCase] = {}
        allowed_keys = set(EngineOutput.model_fields.keys())
        model_id = "unknown"
        policy = "strict_clinical"

        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw_obj = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(raw_obj, dict) or "turns" not in raw_obj:
                    continue
                filtered = {k: v for k, v in raw_obj.items() if k in allowed_keys}
                try:
                    output = EngineOutput.model_validate(filtered)
                except Exception:
                    continue
                if model_id == "unknown":
                    model_id = output.provenance.model_id
                    policy = output.missing_criterion_policy

                meta = self._resolve_note_metadata(output.case_id)
                if meta is not None and meta.patient_note:
                    note_text = meta.patient_note
                    note_available = True
                else:
                    note_text = _REDACTED_NOTE_FALLBACK
                    note_available = False

                is_correct, mode, was_repaired, has_warnings, has_error = _infer_case_flags(
                    output,
                    ground_truth=meta.ground_truth if meta else None,
                    lower_limit=meta.lower_limit if meta else None,
                    upper_limit=meta.upper_limit if meta else None,
                )
                stored = StoredCase(
                    case_id=output.case_id,
                    output=output,
                    patient_note=note_text,
                    note_available=note_available,
                    question=meta.question if meta else None,
                    ground_truth=meta.ground_truth if meta else None,
                    lower_limit=meta.lower_limit if meta else None,
                    upper_limit=meta.upper_limit if meta else None,
                    is_correct=is_correct,
                    inferred_mode=mode,
                    was_repaired=was_repaired,
                    has_warnings=has_warnings,
                    has_error=has_error,
                )
                cases.append(stored)
                case_index[stored.case_id] = stored

        label = f"{subdir_name} / {path.stem}"
        return StoredRun(
            run_id=run_id,
            label=label,
            source_dir=subdir_name,
            source_file=str(path),
            is_synthetic_demo=False,
            model_id=model_id,
            missing_criterion_policy=policy,
            cases=tuple(cases),
            case_index=case_index,
        )

    def _live_sessions_dir(self) -> Path:
        return self.runs_dir / LIVE_SESSIONS_RUN_ID

    def _safe_live_session_path(self, case_id: str) -> Path:
        if not _SAFE_CASE_ID_RE.match(case_id):
            raise ValueError(
                f"Invalid live session case_id {case_id!r}: allowed [A-Za-z0-9_-], max 80 chars."
            )
        base = self._live_sessions_dir().resolve()
        candidate = (base / f"{case_id}.json").resolve()
        if candidate.parent != base:
            raise ValueError("Path traversal outside runs/live_sessions/ is forbidden.")
        return candidate

    def _load_live_sessions_run(self) -> StoredRun | None:
        live_dir = self._live_sessions_dir()
        if not live_dir.is_dir():
            return None
        cases: list[StoredCase] = []
        case_index: dict[str, StoredCase] = {}
        allowed_keys = set(EngineOutput.model_fields.keys())
        model_id = "live/local"
        policy = "strict_clinical"

        json_files = sorted(
            live_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in json_files:
            stem_id = path.stem
            if not _SAFE_CASE_ID_RE.match(stem_id):
                continue
            try:
                raw_obj = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw_obj, dict) or not isinstance(raw_obj.get("output"), dict):
                continue
            out_dict = {k: v for k, v in raw_obj["output"].items() if k in allowed_keys}
            try:
                output = EngineOutput.model_validate(out_dict).model_copy(
                    update={"case_id": stem_id}
                )
            except Exception:
                continue
            note_text = str(raw_obj.get("patient_note") or "")
            note_available = bool(note_text.strip())
            if not note_available:
                note_text = _REDACTED_NOTE_FALLBACK
            model_id = output.provenance.model_id
            policy = output.missing_criterion_policy
            is_correct, mode, was_repaired, has_warnings, has_error = _infer_case_flags(
                output,
                ground_truth=None,
                lower_limit=None,
                upper_limit=None,
            )
            stored = StoredCase(
                case_id=stem_id,
                output=output,
                patient_note=note_text,
                note_available=note_available,
                question=None,
                ground_truth=None,
                lower_limit=None,
                upper_limit=None,
                is_correct=is_correct,
                inferred_mode=mode,
                was_repaired=was_repaired,
                has_warnings=has_warnings,
                has_error=has_error,
            )
            cases.append(stored)
            case_index[stored.case_id] = stored

        if not cases:
            return None
        return StoredRun(
            run_id=LIVE_SESSIONS_RUN_ID,
            label="Saved Live Sessions",
            source_dir=LIVE_SESSIONS_RUN_ID,
            source_file=str(live_dir),
            is_synthetic_demo=False,
            model_id=model_id,
            missing_criterion_policy=policy,
            cases=tuple(cases),
            case_index=case_index,
            deletable=True,
        )

    def save_live_session(
        self,
        *,
        case_id: str,
        patient_note: str,
        output: EngineOutput,
    ) -> StoredCase:
        """Persist a Live Mode result into runs/live_sessions/<case_id>.json."""
        target = self._safe_live_session_path(case_id)
        synced_output = output.model_copy(update={"case_id": case_id})
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "case_id": case_id,
            "patient_note": patient_note,
            "output": synced_output.model_dump(mode="json"),
        }
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._loaded_runs.pop(LIVE_SESSIONS_RUN_ID, None)
        is_correct, mode, was_repaired, has_warnings, has_error = _infer_case_flags(
            synced_output,
            ground_truth=None,
            lower_limit=None,
            upper_limit=None,
        )
        return StoredCase(
            case_id=case_id,
            output=synced_output,
            patient_note=patient_note,
            note_available=bool(patient_note.strip()),
            question=None,
            ground_truth=None,
            lower_limit=None,
            upper_limit=None,
            is_correct=is_correct,
            inferred_mode=mode,
            was_repaired=was_repaired,
            has_warnings=has_warnings,
            has_error=has_error,
        )

    def delete_live_session(self, case_id: str) -> bool:
        """Delete a saved live session strictly inside runs/live_sessions/."""
        target = self._safe_live_session_path(case_id)
        if not target.is_file():
            return False
        target.unlink()
        self._loaded_runs.pop(LIVE_SESSIONS_RUN_ID, None)
        return True

    def get_run(self, run_id: str) -> StoredRun | None:
        if run_id == SYNTHETIC_DEMO_RUN_ID:
            if self._demo_run is None:
                self._demo_run = _build_synthetic_demo_run()
            return self._demo_run
        if run_id == LIVE_SESSIONS_RUN_ID:
            loaded_live = self._load_live_sessions_run()
            if loaded_live is not None:
                self._loaded_runs[LIVE_SESSIONS_RUN_ID] = loaded_live
            else:
                self._loaded_runs.pop(LIVE_SESSIONS_RUN_ID, None)
            return loaded_live
        if run_id in self._loaded_runs:
            return self._loaded_runs[run_id]
        discovered = self._discover_run_files()
        entry = discovered.get(run_id)
        if entry is None:
            return None
        subdir_name, path = entry
        loaded = self._load_jsonl_run(run_id, subdir_name, path)
        self._loaded_runs[run_id] = loaded
        return loaded

    def list_runs(self) -> list[StoredRun]:
        runs: list[StoredRun] = []
        live_run = self.get_run(LIVE_SESSIONS_RUN_ID)
        if live_run is not None and live_run.cases:
            runs.append(live_run)
        demo = self.get_run(SYNTHETIC_DEMO_RUN_ID)
        if demo is not None:
            runs.append(demo)
        for run_id in sorted(self._discover_run_files().keys()):
            loaded = self.get_run(run_id)
            if loaded is not None and loaded.cases:
                runs.append(loaded)
        return runs

    def get_case(self, run_id: str, case_id: str) -> StoredCase | None:
        run = self.get_run(run_id)
        if run is None:
            return None
        return run.case_index.get(case_id)

    def filter_cases(
        self,
        run: StoredRun,
        *,
        outcome: OutcomeType | None = None,
        calculator_id: str | None = None,
        mode: str | None = None,
        only_errors: bool = False,
        only_repaired: bool = False,
        only_warnings: bool = False,
        search: str | None = None,
    ) -> list[StoredCase]:
        q = search.strip().casefold() if search else ""
        matched: list[StoredCase] = []
        for item in run.cases:
            if outcome is not None and item.output.outcome != outcome:
                continue
            if calculator_id is not None and item.output.calculator_id != calculator_id:
                continue
            if mode is not None:
                if mode == "M1":
                    if item.output.z_model_calculated_answer is None:
                        continue
                elif item.inferred_mode != mode:
                    continue
            if only_errors and not item.has_error:
                continue
            if only_repaired and not item.was_repaired:
                continue
            if only_warnings and not item.has_warnings:
                continue
            if q:
                haystack = f"{item.case_id} {item.output.calculator_id}".casefold()
                if q not in haystack:
                    continue
            matched.append(item)
        return matched


def extract_final_spans_and_diagnostics(
    output: EngineOutput,
) -> tuple[list[VerifiedEvidenceSpan], list[GuardViolation], list[ClinicalFlag]]:
    """Return final-turn verified spans, violations, and merged clinical flags."""
    if not output.turns:
        return [], [], list(output.clinical_flags)
    last_guard = output.turns[-1].guard_result
    flags = list(output.clinical_flags)
    if not flags and last_guard.clinical_flags:
        flags = list(last_guard.clinical_flags)
    return list(last_guard.verified_spans), list(last_guard.violations), flags


__all__ = [
    "CALCULATOR_SPECS",
    "LIVE_SESSIONS_RUN_ID",
    "SYNTHETIC_DEMO_RUN_ID",
    "ReplayStore",
    "StoredCase",
    "StoredRun",
    "extract_final_spans_and_diagnostics",
    "get_analyte_accepted_units",
    "get_calculator_domains",
    "get_calculator_spec",
]
