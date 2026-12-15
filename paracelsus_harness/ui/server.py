"""FastAPI backend for the Paracelsus Evidence Workbench UI (Phase 1: Replay Mode)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from paracelsus_harness import (
    CALCULATOR_VERSION,
    GUARD_VERSION,
    PROMPT_VERSION,
    REGULATORY_DISCLAIMER,
    __version__,
)
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.calculators.registry import CALCULATOR_SPECS, get_calculator_spec
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.eval.grader import grade_prediction
from paracelsus_harness.models import (
    AnswerBounds,
    ClinicalFlag,
    EngineOutput,
    GuardViolation,
    OutcomeType,
    ParameterSource,
    TurnTrace,
    VerifiedEvidenceSpan,
)
from paracelsus_harness.ui.replay_store import (
    ReplayStore,
    StoredCase,
    StoredRun,
    extract_final_spans_and_diagnostics,
    get_analyte_accepted_units,
    get_calculator_domains,
)

_DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:8080",
    "http://localhost:8080",
]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    paracelsus_version: str
    guard_version: str
    calculator_version: str
    prompt_version: str
    regulatory_disclaimer: str
    calculators_count: int
    available_runs: list[str]


class CalculatorFieldInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    field_kind: str
    value_type: str
    description: str
    analyte_id: str | None = None
    canonical_unit: str | None = None
    accepted_units: list[str] = Field(default_factory=list)
    enum_values: list[str] | None = None
    allow_not_mentioned: bool = False
    strict_abstain_if_missing: bool = False


class CalculatorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str
    medcalc_id: int
    display_name: str
    domain: str
    category: str
    version: str
    adult_validated: bool
    superseded_by: str | None = None
    fields: list[CalculatorFieldInfo]


class CalculatorsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    calculators: list[CalculatorInfo]


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    label: str
    source_dir: str
    is_synthetic_demo: bool
    model_id: str
    missing_criterion_policy: str
    n_cases: int
    n_answered: int
    n_partial: int
    n_abstain: int
    n_errors: int
    n_repaired: int
    n_warnings: int


class RunsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    runs: list[RunSummary]


class CaseListItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    calculator_id: str
    outcome: OutcomeType
    result_completeness: str
    inferred_mode: str
    n_turns: int
    was_repaired: bool
    has_warnings: bool
    has_error: bool
    is_correct: bool | None = None
    calculated_answer: float | int | None = None
    provisional_answer: float | int | None = None
    answer_bounds: AnswerBounds | None = None
    ground_truth: float | None = None
    unmentioned_count: int = 0
    violations_count: int = 0


class CaseListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    total: int
    items: list[CaseListItem]


class CaseDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    case_id: str
    calculator_id: str
    patient_note: str
    note_available: bool
    question: str | None = None
    inferred_mode: str
    outcome: OutcomeType
    result_completeness: str
    missing_criterion_policy: str
    temporal_mode: str
    temporal_resolution: str
    calculated_answer: float | int | None = None
    provisional_answer: float | int | None = None
    answer_bounds: AnswerBounds | None = None
    z_model_calculated_answer: float | None = None
    ground_truth: float | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None
    is_correct: bool | None = None
    unmentioned_fields: list[str] = Field(default_factory=list)
    parameter_provenance: dict[str, ParameterSource] = Field(default_factory=dict)
    normalized_params: dict[str, float | int | bool | str] = Field(default_factory=dict)
    verified_spans: list[VerifiedEvidenceSpan] = Field(default_factory=list)
    violations: list[GuardViolation] = Field(default_factory=list)
    warnings: list[ClinicalFlag] = Field(default_factory=list)
    turns: list[TurnTrace] = Field(default_factory=list)
    output: EngineOutput


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    case_id: str | None = None
    previous_output: EngineOutput | None = None
    operator_inputs: dict[str, Any] = Field(min_length=1)
    allow_overwrite_grounded: bool = False
    assume_canonical_units: bool = False


class ResumeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: OutcomeType
    result_completeness: str
    calculated_answer: float | int | None = None
    provisional_answer: float | int | None = None
    answer_bounds: AnswerBounds | None = None
    unmentioned_fields: list[str] = Field(default_factory=list)
    parameter_provenance: dict[str, ParameterSource] = Field(default_factory=dict)
    normalized_params: dict[str, float | int | bool | str] = Field(default_factory=dict)
    verified_spans: list[VerifiedEvidenceSpan] = Field(default_factory=list)
    violations: list[GuardViolation] = Field(default_factory=list)
    warnings: list[ClinicalFlag] = Field(default_factory=list)
    turns: list[TurnTrace] = Field(default_factory=list)
    is_correct: bool | None = None
    output: EngineOutput


def _summarize_run(run: StoredRun) -> RunSummary:
    n_answered = sum(1 for c in run.cases if c.output.outcome == "ANSWERED")
    n_partial = sum(1 for c in run.cases if c.output.outcome == "PARTIAL")
    n_abstain = sum(1 for c in run.cases if c.output.outcome == "ABSTAIN")
    n_errors = sum(1 for c in run.cases if c.has_error)
    n_repaired = sum(1 for c in run.cases if c.was_repaired)
    n_warnings = sum(1 for c in run.cases if c.has_warnings)
    return RunSummary(
        run_id=run.run_id,
        label=run.label,
        source_dir=run.source_dir,
        is_synthetic_demo=run.is_synthetic_demo,
        model_id=run.model_id,
        missing_criterion_policy=run.missing_criterion_policy,
        n_cases=len(run.cases),
        n_answered=n_answered,
        n_partial=n_partial,
        n_abstain=n_abstain,
        n_errors=n_errors,
        n_repaired=n_repaired,
        n_warnings=n_warnings,
    )


def _to_case_list_item(stored: StoredCase) -> CaseListItem:
    out = stored.output
    last_violations = len(out.turns[-1].guard_result.violations) if out.turns else 0
    return CaseListItem(
        case_id=stored.case_id,
        calculator_id=out.calculator_id,
        outcome=out.outcome,
        result_completeness=out.result_completeness,
        inferred_mode=stored.inferred_mode,
        n_turns=len(out.turns),
        was_repaired=stored.was_repaired,
        has_warnings=stored.has_warnings,
        has_error=stored.has_error,
        is_correct=stored.is_correct,
        calculated_answer=out.calculated_answer,
        provisional_answer=out.provisional_answer,
        answer_bounds=out.answer_bounds,
        ground_truth=stored.ground_truth,
        unmentioned_count=len(out.unmentioned_fields),
        violations_count=last_violations,
    )


def _to_case_detail(run_id: str, stored: StoredCase) -> CaseDetailResponse:
    out = stored.output
    spans, violations, flags = extract_final_spans_and_diagnostics(out)
    norm_params = dict(out.turns[-1].guard_result.normalized_params) if out.turns else {}
    return CaseDetailResponse(
        run_id=run_id,
        case_id=stored.case_id,
        calculator_id=out.calculator_id,
        patient_note=stored.patient_note,
        note_available=stored.note_available,
        question=stored.question,
        inferred_mode=stored.inferred_mode,
        outcome=out.outcome,
        result_completeness=out.result_completeness,
        missing_criterion_policy=out.missing_criterion_policy,
        temporal_mode=out.temporal_mode,
        temporal_resolution=out.temporal_resolution,
        calculated_answer=out.calculated_answer,
        provisional_answer=out.provisional_answer,
        answer_bounds=out.answer_bounds,
        z_model_calculated_answer=out.z_model_calculated_answer,
        ground_truth=stored.ground_truth,
        lower_limit=stored.lower_limit,
        upper_limit=stored.upper_limit,
        is_correct=stored.is_correct,
        unmentioned_fields=list(out.unmentioned_fields),
        parameter_provenance=dict(out.parameter_provenance),
        normalized_params=norm_params,
        verified_spans=spans,
        violations=violations,
        warnings=flags,
        turns=list(out.turns),
        output=out,
    )


def create_app(
    *,
    runs_dir: Path | None = None,
    data_dir: Path | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create the Evidence Workbench FastAPI application."""
    store = ReplayStore(runs_dir=runs_dir, data_dir=data_dir)
    domains = get_calculator_domains()
    accepted_units_map = get_analyte_accepted_units()

    app = FastAPI(
        title="Paracelsus Evidence Workbench API",
        version=__version__,
        description=REGULATORY_DISCLAIMER,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_DEFAULT_ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        runs = store.list_runs()
        return HealthResponse(
            paracelsus_version=__version__,
            guard_version=GUARD_VERSION,
            calculator_version=CALCULATOR_VERSION,
            prompt_version=PROMPT_VERSION,
            regulatory_disclaimer=REGULATORY_DISCLAIMER,
            calculators_count=len(CALCULATOR_SPECS),
            available_runs=[r.run_id for r in runs],
        )

    @app.get("/api/calculators", response_model=CalculatorsResponse)
    def get_calculators() -> CalculatorsResponse:
        items: list[CalculatorInfo] = []
        for spec in CALCULATOR_SPECS:
            field_infos: list[CalculatorFieldInfo] = []
            for f in spec.fields:
                units: list[str] = []
                if f.analyte_id and f.analyte_id in accepted_units_map:
                    units = list(accepted_units_map[f.analyte_id])
                elif f.canonical_unit:
                    units = [f.canonical_unit]
                field_infos.append(
                    CalculatorFieldInfo(
                        name=f.name,
                        field_kind=f.field_kind,
                        value_type=f.value_type,
                        description=f.description,
                        analyte_id=f.analyte_id,
                        canonical_unit=f.canonical_unit,
                        accepted_units=units,
                        enum_values=list(f.enum_values) if f.enum_values else None,
                        allow_not_mentioned=f.allow_not_mentioned,
                        strict_abstain_if_missing=f.strict_abstain_if_missing,
                    )
                )
            items.append(
                CalculatorInfo(
                    slug=spec.slug,
                    medcalc_id=spec.medcalc_id,
                    display_name=spec.display_name,
                    domain=domains.get(spec.slug, "general"),
                    category=spec.category,
                    version=spec.version,
                    adult_validated=spec.adult_validated,
                    superseded_by=spec.superseded_by,
                    fields=field_infos,
                )
            )
        return CalculatorsResponse(total=len(items), calculators=items)

    @app.get("/api/runs", response_model=RunsResponse)
    def get_runs() -> RunsResponse:
        runs = store.list_runs()
        return RunsResponse(total=len(runs), runs=[_summarize_run(r) for r in runs])

    @app.get("/api/runs/{run_id}/cases", response_model=CaseListResponse)
    def get_run_cases(
        run_id: str,
        outcome: Annotated[OutcomeType | None, Query()] = None,
        calculator_id: Annotated[str | None, Query()] = None,
        mode: Annotated[str | None, Query()] = None,
        only_errors: Annotated[bool, Query()] = False,
        only_repaired: Annotated[bool, Query()] = False,
        only_warnings: Annotated[bool, Query()] = False,
        search: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 250,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> CaseListResponse:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run not found: {run_id!r}",
            )
        matched = store.filter_cases(
            run,
            outcome=outcome,
            calculator_id=calculator_id,
            mode=mode,
            only_errors=only_errors,
            only_repaired=only_repaired,
            only_warnings=only_warnings,
            search=search,
        )
        sliced = matched[offset : offset + limit]
        return CaseListResponse(
            run_id=run.run_id,
            total=len(matched),
            items=[_to_case_list_item(c) for c in sliced],
        )

    @app.get("/api/runs/{run_id}/cases/{case_id}", response_model=CaseDetailResponse)
    def get_run_case_detail(run_id: str, case_id: str) -> CaseDetailResponse:
        stored = store.get_case(run_id, case_id)
        if stored is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Case {case_id!r} not found in run {run_id!r}",
            )
        return _to_case_detail(run_id, stored)

    @app.post("/api/resume", response_model=ResumeResponse)
    def post_resume(payload: ResumeRequest) -> ResumeResponse:
        stored_case: StoredCase | None = None
        if payload.previous_output is not None:
            prev_output = payload.previous_output
            if payload.run_id and payload.case_id:
                stored_case = store.get_case(payload.run_id, payload.case_id)
        elif payload.run_id and payload.case_id:
            stored_case = store.get_case(payload.run_id, payload.case_id)
            if stored_case is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Case {payload.case_id!r} not found in run {payload.run_id!r}",
                )
            prev_output = stored_case.output
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'previous_output' or both 'run_id' and 'case_id'.",
            )

        try:
            get_calculator_spec(prev_output.calculator_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        engine = ParacelsusEngine(
            adapter=ReplayAdapter(responses=[]),
            model_id=prev_output.provenance.model_id,
        )
        try:
            resumed = engine.resume_with_operator_inputs(
                prev_output,
                payload.operator_inputs,
                allow_overwrite_grounded=payload.allow_overwrite_grounded,
                assume_canonical_units=payload.assume_canonical_units,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        spans, violations, flags = extract_final_spans_and_diagnostics(resumed)
        norm_params = (
            dict(resumed.turns[-1].guard_result.normalized_params) if resumed.turns else {}
        )
        is_correct: bool | None = None
        if (
            stored_case is not None
            and resumed.outcome == "ANSWERED"
            and stored_case.ground_truth is not None
            and stored_case.lower_limit is not None
            and stored_case.upper_limit is not None
        ):
            is_correct = grade_prediction(
                resumed.calculated_answer,
                ground_truth=stored_case.ground_truth,
                lower_limit=stored_case.lower_limit,
                upper_limit=stored_case.upper_limit,
            )

        return ResumeResponse(
            outcome=resumed.outcome,
            result_completeness=resumed.result_completeness,
            calculated_answer=resumed.calculated_answer,
            provisional_answer=resumed.provisional_answer,
            answer_bounds=resumed.answer_bounds,
            unmentioned_fields=list(resumed.unmentioned_fields),
            parameter_provenance=dict(resumed.parameter_provenance),
            normalized_params=norm_params,
            verified_spans=spans,
            violations=violations,
            warnings=flags,
            turns=list(resumed.turns),
            is_correct=is_correct,
            output=resumed,
        )

    resolved_static = (
        static_dir
        if static_dir is not None
        else Path(__file__).resolve().parents[2] / "workbench" / "dist"
    )
    if resolved_static.is_dir() and (resolved_static / "index.html").is_file():
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="workbench-assets")

        index_html = resolved_static / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
            candidate = (resolved_static / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and resolved_static.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(index_html)

    return app


__all__ = ["create_app"]
