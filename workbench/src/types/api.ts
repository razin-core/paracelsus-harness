export type OutcomeType = "ANSWERED" | "PARTIAL" | "ABSTAIN";
export type ParameterSource = "extracted" | "default_zero_fill" | "operator_supplied";
export type EffectiveCriterionStatus = "present" | "absent" | "not_mentioned";
export type SpanTone = "extracted" | "absent" | "warning" | "violation";

export interface HealthResponse {
  status: string;
  paracelsus_version: string;
  guard_version: string;
  calculator_version: string;
  prompt_version: string;
  regulatory_disclaimer: string;
  calculators_count: number;
  available_runs: string[];
}

export interface CalculatorFieldInfo {
  name: string;
  field_kind: "numeric_measurement" | "clinical_criterion" | "clinical_judgment" | string;
  value_type: "float" | "bool" | "enum" | string;
  description: string;
  analyte_id: string | null;
  canonical_unit: string | null;
  accepted_units: string[];
  enum_values: string[] | null;
  allow_not_mentioned: boolean;
  strict_abstain_if_missing: boolean;
}

export interface CalculatorInfo {
  slug: string;
  medcalc_id: number;
  display_name: string;
  domain: string;
  category: string;
  version: string;
  adult_validated: boolean;
  superseded_by: string | null;
  fields: CalculatorFieldInfo[];
}

export interface CalculatorsResponse {
  total: number;
  calculators: CalculatorInfo[];
}

export interface RunSummary {
  run_id: string;
  label: string;
  source_dir: string;
  is_synthetic_demo: boolean;
  deletable?: boolean;
  model_id: string;
  missing_criterion_policy: string;
  n_cases: number;
  n_answered: number;
  n_partial: number;
  n_abstain: number;
  n_errors: number;
  n_repaired: number;
  n_warnings: number;
}

export interface RunsResponse {
  total: number;
  runs: RunSummary[];
}

export interface AnswerBounds {
  min: number;
  max: number;
}

export interface CaseListItem {
  case_id: string;
  calculator_id: string;
  outcome: OutcomeType;
  result_completeness: string;
  inferred_mode: string;
  n_turns: number;
  was_repaired: boolean;
  has_warnings: boolean;
  has_error: boolean;
  is_correct: boolean | null;
  calculated_answer: number | null;
  provisional_answer: number | null;
  answer_bounds: AnswerBounds | null;
  ground_truth: number | null;
  unmentioned_count: number;
  violations_count: number;
}

export interface CaseListResponse {
  run_id: string;
  total: number;
  items: CaseListItem[];
}

export interface VerifiedEvidenceSpan {
  field_name: string;
  raw_quote: string;
  start_offset: number;
  end_offset: number;
}

export interface GuardViolation {
  gate: "grounding_guard" | "unit_guard" | "physiology_guard" | string;
  field_name: string;
  code: string;
  message: string;
  extracted_value: number | string | boolean | null;
  extracted_unit: string | null;
  raw_quote: string | null;
  related_fields: string[];
}

export interface ClinicalFlag {
  field_name: string;
  analyte_id: string;
  flag_code: string;
  canonical_value: number | string | null;
  canonical_unit: string | null;
  severity: "warning" | "critical_clinical" | string;
  message?: string | null;
}

export interface GuardResult {
  status: string;
  passed: boolean;
  normalized_params: Record<string, number | boolean | string>;
  verified_spans: VerifiedEvidenceSpan[];
  unmentioned_fields: string[];
  violations: GuardViolation[];
  clinical_flags: ClinicalFlag[];
  temporal_resolution: string;
  anchor_checks_total: number;
  anchor_checks_vacuous: number;
}

export interface TurnMetrics {
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  prefill_ms: number;
  decode_ms: number;
  total_latency_ms: number;
  decode_tok_s: number;
  peak_ram_mb: number | null;
}

export interface TurnTrace {
  turn_index: number;
  prompt_sha256_prefix: string;
  raw_response_text: string;
  valid_json: boolean;
  parsed_payload: Record<string, unknown> | null;
  guard_result: GuardResult;
  repair_feedback_sent: string | null;
  frozen_field_overwrites_blocked: number;
  metrics: TurnMetrics;
}

export interface CaseDetailResponse {
  run_id: string;
  case_id: string;
  calculator_id: string;
  patient_note: string;
  note_available: boolean;
  question: string | null;
  inferred_mode: string;
  outcome: OutcomeType;
  result_completeness: string;
  missing_criterion_policy: string;
  temporal_mode: string;
  temporal_resolution: string;
  calculated_answer: number | null;
  provisional_answer: number | null;
  answer_bounds: AnswerBounds | null;
  z_model_calculated_answer: number | null;
  direct_model_answer?: number | null;
  terminal_error_code?: string | null;
  ground_truth: number | null;
  lower_limit: number | null;
  upper_limit: number | null;
  is_correct: boolean | null;
  unmentioned_fields: string[];
  parameter_provenance: Record<string, ParameterSource>;
  effective_criterion_status?: Record<string, EffectiveCriterionStatus>;
  normalized_params: Record<string, number | boolean | string>;
  verified_spans: VerifiedEvidenceSpan[];
  violations: GuardViolation[];
  warnings: ClinicalFlag[];
  turns: TurnTrace[];
  output: Record<string, unknown>;
}

export interface ResumeRequestPayload {
  run_id?: string;
  case_id?: string;
  previous_output?: Record<string, unknown>;
  operator_inputs: Record<string, unknown>;
  allow_overwrite_grounded?: boolean;
  assume_canonical_units?: boolean;
}

export interface ResumeResponse {
  outcome: OutcomeType;
  result_completeness: string;
  calculated_answer: number | null;
  provisional_answer: number | null;
  answer_bounds: AnswerBounds | null;
  unmentioned_fields: string[];
  parameter_provenance: Record<string, ParameterSource>;
  effective_criterion_status?: Record<string, EffectiveCriterionStatus>;
  normalized_params: Record<string, number | boolean | string>;
  verified_spans: VerifiedEvidenceSpan[];
  violations: GuardViolation[];
  warnings: ClinicalFlag[];
  turns: TurnTrace[];
  is_correct: boolean | null;
  output: Record<string, unknown>;
}

export type LiveBackendName = "openai_compat" | "litert";
export type LivePresetName = "safety" | "coverage";

export interface LocalModelInfo {
  name: string;
  filename: string;
  path: string;
  format: "litertlm" | "gguf";
  size_mb: number;
}

export interface LiveSamplePreset {
  case_id: string;
  calculator_id: string;
  cohort_slice: string;
  label: string;
  patient_note: string;
}

export interface LiveStatusResponse {
  default_endpoint_url: string;
  llama_server_reachable: boolean;
  llama_server_status: string;
  litert_lm_available: boolean;
  local_models: LocalModelInfo[];
  allow_remote_endpoints: boolean;
  sample_presets: LiveSamplePreset[];
}

export interface LiveRunRequestPayload {
  patient_note: string;
  calculator_id: string;
  backend: LiveBackendName;
  preset: LivePresetName;
  abstain_on_incomplete: boolean;
  endpoint_url?: string;
  model_id?: string;
  litert_model_path?: string;
  litert_device?: "cpu" | "gpu" | "npu";
  temporal_mode?: "admission_baseline" | "latest_current";
}

export interface LiveSuggestionItem {
  calculator_id: string;
  display_name: string;
  matched_fields: string[];
  matched_count: number;
  total_required: number;
  all_required_matched: boolean;
  specific_matched_count: number;
}

export interface LiveSuggestResponse {
  suggestions: LiveSuggestionItem[];
  auto_select_id: string | null;
}


export interface GateSnippet {
  gate_id: string;
  title: string;
  module_path: string;
  source: string;
}

export interface CalculatorSourceField {
  name: string;
  field_kind: string;
  value_type: string;
  allow_not_mentioned: boolean;
  strict_abstain_if_missing: boolean;
  canonical_unit: string | null;
  accepted_units: string[];
  bounds: {
    unit?: string;
    profiles?: Record<
      string,
      {
        hard_impossible_bounds?: [number, number];
        critical_low?: { threshold: number; flag_code: string } | null;
        critical_high?: { threshold: number; flag_code: string } | null;
        pediatric_suspected_below?: number;
      }
    >;
  } | null;
  enum_values: string[] | null;
}

export interface CalculatorSourceResponse {
  slug: string;
  display_name: string;
  domain: string;
  category: string;
  calculator_version: string;
  guard_version: string;
  source_module: string;
  source_available: boolean;
  formula_source: string;
  dispatch_source: string;
  source_sha256: string;
  fields: CalculatorSourceField[];
  gate_snippets: GateSnippet[];
}
