"""Pydantic v2 data contracts for Paracelsus (paracelsus-harness)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from paracelsus_harness import REGULATORY_DISCLAIMER

T = TypeVar("T")

TemporalMode = Literal["admission_baseline", "latest_current"]
MissingCriterionPolicy = Literal["benchmark_zero_fill", "strict_clinical"]
CriterionStatus = Literal["present", "absent", "not_mentioned", "conflicting"]
AgeGroup = Literal["adult", "pediatric", "all_ages"]
FieldKind = Literal["numeric_measurement", "clinical_criterion", "clinical_judgment"]
ResultCompleteness = Literal["complete", "zero_filled", "incomplete"]
OutcomeType = Literal["ANSWERED", "PARTIAL", "ABSTAIN"]
PartialReason = Literal[
    "missing_required",
    "incomplete_criteria",
    "qualitative_normal",
    "unassessable_airway_or_not_assessed",
    "pending_or_unperformed",
    "multi_value_conflict",
    "observed_vs_derived",
    "panel_alignment_ambiguous",
    "confounded_by",
    "subjective_operator_only",
]
AbstainReason = Literal[
    "missing_required",
    "incomplete_criteria",
    "invalid_json",
    "negation",
    "family_history",
    "unit_scale",
    "physiology",
    "applicability",
    "qualitative_normal",
    "multi_value_conflict",
    "observed_vs_derived",
    "panel_alignment_ambiguous",
    "confounded_by",
    "subjective_operator_only",
    "grounding_violation",
]
ParameterSource = Literal["extracted", "default_zero_fill", "operator_supplied", "derived"]
TemporalResolution = Literal["resolved", "temporally_unresolved"]
ResolutionReason = Literal[
    "admission_value",
    "latest_explicit_time",
    "lab_sheet",
    "implausible_artifact",
    "clinical_confirmation",
]

GateName = Literal["grounding_guard", "unit_guard", "physiology_guard"]
ViolationCode = Literal[
    "invalid_json",
    "missing_required",
    "conflicting_evidence",
    "quote_not_found",
    "value_not_in_quote",
    "unit_not_in_quote",
    "analyte_anchor_mismatch",
    "absent_without_negation_evidence",
    "temporal_mismatch",
    "negated_criterion_marked_true",
    "family_history_disallowed",
    "non_patient_target_value",
    "unknown_or_incompatible_unit",
    "hard_impossible_bound",
    "applicability_violation",
    "result_out_of_range",
    "cross_field_inconsistency",
    "population_mismatch_strict",
    "incomplete_criteria_strict",
    "qualitative_normal_numeric_not_allowed",
    "adapter_terminal_error",
]
GateStatus = Literal["PASS", "PASS_WITH_FLAGS", "REJECT_REPAIRABLE", "ABSTAIN_MISSING"]


class NumericMeasurementField(BaseModel):
    """Type 1 (numeric_measurement): labs, vitals, age, and anthropometry."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["present", "not_mentioned", "conflicting"]
    raw_quote: str | None = Field(
        default=None,
        description=(
            "Verbatim substring from Patient Note containing the number and unit "
            "(null only when status='not_mentioned')."
        ),
    )
    value: float | None = Field(
        default=None,
        description=(
            "Numeric value from raw_quote without conversion; null when "
            "not_mentioned/conflicting or compound height unit='ft_in'."
        ),
    )
    unit: str | None = Field(
        default=None,
        description=(
            "Unit from raw_quote ('ft_in' with value=null for compound height like 5'10\"; "
            "null/'dimensionless' only for INR)."
        ),
    )


class ClinicalCriterionField(BaseModel, Generic[T]):
    """Type 2 (clinical_criterion): objective binary comorbidities/symptoms or categorical sex."""

    model_config = ConfigDict(extra="forbid")

    status: CriterionStatus
    raw_quote: str | None = Field(
        default=None,
        description=(
            "Verbatim substring for present/absent/conflicting; must be null when 'not_mentioned'."
        ),
    )
    value: T | None = Field(
        default=None,
        description=(
            "Boolean value (True/False) or strict literal ('Male'/'Female' for sex); "
            "null when not_mentioned/conflicting."
        ),
    )


class ClinicalJudgmentField(BaseModel, Generic[T]):
    """Type 3 (clinical_judgment): graded or subjective clinical criteria."""

    model_config = ConfigDict(extra="forbid")

    status: CriterionStatus
    raw_quotes: list[str] = Field(
        default_factory=list,
        description=(
            "List of verbatim supporting phrases from Patient Note "
            "([] when status='not_mentioned'; never include character offsets)."
        ),
    )
    rationale: str = Field(
        max_length=200,
        description="Brief justification for the selected grade based on raw_quotes.",
    )
    value: T | None = Field(
        default=None,
        description="Selected enum literal or bool; null when not_mentioned/conflicting.",
    )


class VerifiedEvidenceSpan(BaseModel):
    """Offsets are computed deterministically by Gate 1 in Python (never by LLM)."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    raw_quote: str
    start_offset: int
    end_offset: int


class GuardViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate: GateName
    field_name: str
    code: ViolationCode
    message: str
    extracted_value: float | str | bool | None = None
    extracted_unit: str | None = None
    raw_quote: str | None = None
    related_fields: list[str] = Field(default_factory=list)


class ClinicalFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str
    analyte_id: str
    flag_code: str
    canonical_value: float | str | None = None
    canonical_unit: str | None = None
    severity: Literal["warning", "critical_clinical"]
    message: str | None = None


class GuardResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: GateStatus
    passed: bool
    normalized_params: dict[str, float | int | bool | str] = Field(default_factory=dict)
    verified_spans: list[VerifiedEvidenceSpan] = Field(default_factory=list)
    unmentioned_fields: list[str] = Field(default_factory=list)
    violations: list[GuardViolation] = Field(default_factory=list)
    clinical_flags: list[ClinicalFlag] = Field(default_factory=list)
    temporal_resolution: TemporalResolution = "resolved"
    anchor_checks_total: int = 0
    anchor_checks_vacuous: int = 0
    age_profile: AgeGroup | None = None


class TurnMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    prefill_ms: float
    decode_ms: float
    total_latency_ms: float
    decode_tok_s: float
    peak_ram_mb: float | None = None


class TurnTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    prompt_sha256_prefix: str = Field(
        description="SHA-256 of system prefix + schema for cache_prompt audit."
    )
    raw_response_text: str
    valid_json: bool
    parsed_payload: dict[str, Any] | None = None
    guard_result: GuardResult
    repair_feedback_sent: str | None = None
    frozen_field_overwrites_blocked: int = 0
    metrics: TurnMetrics


class ProvenanceMeta(BaseModel):
    """Mandatory provenance block in every JSONL trace row."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    prompt_version: str
    calculator_version: str
    guard_version: str
    input_hash: str = Field(description="SHA-256 of calculator_id + Patient Note.")
    llama_server_version: str | None = None
    gguf_sha256: str | None = None
    derivation_rules_sha256: str | None = None
    research_only: Literal[True] = True


class DerivedParameterProvenance(BaseModel):
    """Cryptographically auditable provenance record for a DAG-derived parameter."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    rule_id: str
    rule_version: str
    derived_from: list[str]
    derived_value: float | int | bool | str
    derived_unit: str | None = None
    source_quotes: list[str] = Field(default_factory=list)


class ObservedVsDerivedConflict(BaseModel):
    """Fail-closed conflict record when an observed value disagrees with a derived value."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    rule_id: str
    observed_value: float | int | bool | str
    observed_unit: str | None = None
    derived_value: float | int | bool | str
    derived_unit: str | None = None
    tolerance: float | None = None
    blocked_downstream_fields: list[str] = Field(default_factory=list)


class MultiValueCandidate(BaseModel):
    """Single canonicalized intra-note candidate measurement for conflict resolution."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    value: float
    unit: str | None = None
    canonical_value: float
    canonical_unit: str
    raw_quote: str
    start_offset: int
    end_offset: int
    temporal_hint: Literal["admission", "latest", "unspecified"] = "unspecified"


class MultiValueConflict(BaseModel):
    """Fail-closed record of conflicting intra-note measurements for one numeric field."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    analyte_id: str
    candidates: list[MultiValueCandidate]
    risk_class_invariant: bool = False
    resolved_candidate_id: str | None = None
    resolution_reason: ResolutionReason | None = None


class ConflictResolution(BaseModel):
    """Structured operator resolution strictly by candidate_id and closed ResolutionReason."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    candidate_id: str
    reason: ResolutionReason


class AnswerBounds(BaseModel):
    """Deterministic [min, max] score interval over unmentioned boolean criteria (S-05)."""

    model_config = ConfigDict(extra="forbid")

    min: float
    max: float


class EngineOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    regulatory_disclaimer: str = REGULATORY_DISCLAIMER
    provenance: ProvenanceMeta
    case_id: str
    calculator_id: str
    temporal_mode: TemporalMode
    temporal_resolution: TemporalResolution = "resolved"
    missing_criterion_policy: MissingCriterionPolicy = "strict_clinical"
    result_completeness: ResultCompleteness = "complete"
    outcome: OutcomeType
    partial_reasons: list[PartialReason] = Field(default_factory=list)
    abstain_reasons: list[AbstainReason] = Field(default_factory=list)
    decision_sensitive_fields: list[str] = Field(default_factory=list)
    calculated_answer: float | int | None = None
    provisional_answer: float | int | None = None
    answer_bounds: AnswerBounds | None = None
    z_model_calculated_answer: float | None = None
    unmentioned_fields: list[str] = Field(default_factory=list)
    parameter_provenance: dict[str, ParameterSource] = Field(default_factory=dict)
    derived_parameters: list[DerivedParameterProvenance] = Field(default_factory=list)
    derivation_conflicts: list[ObservedVsDerivedConflict] = Field(default_factory=list)
    multi_value_conflicts: list[MultiValueConflict] = Field(default_factory=list)
    clinical_flags: list[ClinicalFlag] = Field(default_factory=list)
    terminal_error_code: str | None = None
    turns: list[TurnTrace]

    def to_canonical_json(self, *, exclude_telemetry: bool = False) -> str:
        """Return deterministic canonical JSON (optionally stripping hardware latency metrics)."""
        payload = self.model_dump(mode="json")
        if exclude_telemetry:
            for turn in payload.get("turns", []):
                metrics = turn.get("metrics")
                if isinstance(metrics, dict):
                    for key in (
                        "cached_tokens",
                        "prefill_ms",
                        "decode_ms",
                        "total_latency_ms",
                        "decode_tok_s",
                        "peak_ram_mb",
                    ):
                        metrics.pop(key, None)
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    def verdict_sha256(self) -> str:
        """Return hardware-independent SHA-256 over canonical JSON without latency telemetry."""
        canonical = self.to_canonical_json(exclude_telemetry=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RepairTransitions(BaseModel):
    """Outcome transition matrix between M2 (Turn 0 only) and M3 (after Targeted Repair)."""

    model_config = ConfigDict(extra="forbid")

    abstain_to_correct: int = 0
    abstain_to_false_answer: int = 0
    correct_to_false_answer: int = 0
    false_answer_to_correct: int = 0
    abstain_to_abstain: int = 0


class EvalMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    ablation_mode: Literal["M0", "M1", "M2", "M3"]
    llama_server_version: str | None = None
    gguf_sha256: str | None = None
    guard_version: str | None = None
    missing_criterion_policy: MissingCriterionPolicy | None = None
    prompt_version: str | None = None
    prompt_sha256: str | None = None
    source_commit: str | None = None
    n_total: int
    n_answered: int
    n_abstain: int
    n_partial: int = 0
    n_partial_bounds_checked: int = 0
    partial_bounds_contain_truth_rate: float | None = None
    n_correct: int
    n_false_answers: int
    overall_accuracy: float
    overall_accuracy_ci95: tuple[float, float]
    coverage: float
    accuracy_on_answered: float
    false_answer_rate: float
    false_answer_rate_ci95: tuple[float, float]
    false_discovery_rate: float = 0.0
    false_discovery_rate_ci95: tuple[float, float] = (0.0, 0.0)
    gate_trigger_counts: dict[str, int] = Field(default_factory=dict)
    gate_false_reject_counts: dict[str, int] = Field(default_factory=dict)
    repair_candidates: int = 0
    repair_recovered_correct: int = 0
    repair_regression_count: int = 0
    repair_net_effect: int = 0
    repair_recovery_rate: float = 0.0
    repair_regression_rate: float = 0.0
    repair_transitions: RepairTransitions = Field(default_factory=RepairTransitions)
    repair_regressions_by_calculator: dict[str, int] = Field(default_factory=dict)
    repair_regressions_by_final_status: dict[str, int] = Field(default_factory=dict)
    repair_regressions_by_class: dict[str, int] = Field(default_factory=dict)
    anchor_vacuous_rate: float = 0.0
    m0_unparsed_pct: float = 0.0
    valid_json_pct: float
    latency_p50_ms: float
    latency_p95_ms: float
    mean_prefill_ms: float
    mean_decode_tok_s: float
    peak_ram_mb: float | None = None
