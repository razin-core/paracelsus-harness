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
  litert_default_max_num_tokens?: number;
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
  decision_sensitive_fields?: string[];
  cache_reused?: boolean;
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
  decision_sensitive_fields?: string[];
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
  litert_default_max_num_tokens?: number;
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
  litert_max_num_tokens?: number;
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

export interface ClinicalBundlePreset {
  bundle_id: string;
  calculator_ids: string[];
  title_en: string;
  title_uk: string;
  title_ru: string;
  description_en: string;
  description_uk: string;
  description_ru: string;
  clinical_note_en: string | null;
  clinical_note_uk: string | null;
  clinical_note_ru: string | null;
}

export interface CanonicalScalarConcept {
  concept_id: string;
  value_type: "float" | "enum";
  canonical_unit: string | null;
  analyte_id: string | null;
  enum_values: string[];
  qualifier_en: string | null;
  mappings: [string, string][];
}

export interface BundlesCatalogResponse {
  bundles: ClinicalBundlePreset[];
  scalar_concepts: CanonicalScalarConcept[];
  max_calculators: number;
}

export interface CrossCardScalarConflict {
  flag_code: "cross_card_scalar_conflict";
  concept_id: string;
  canonical_unit: string | null;
  values_by_calculator: Record<string, number | string>;
  message: string;
}

export interface SharedMissingScalarItem {
  concept_id: string;
  value_type: "float" | "enum";
  canonical_unit: string | null;
  accepted_units: string[];
  enum_values: string[];
  qualifier_en: string | null;
  calculator_ids: string[];
}

export interface FollowUpChecklistItem {
  field_name: string;
  concept_id: string | null;
  calculator_ids: string[];
  value_type: string;
  description: string;
  canonical_unit: string | null;
  accepted_units: string[];
  enum_values: string[];
  impacted_bounds: Record<string, AnswerBounds>;
  is_decision_sensitive?: boolean;
  threshold_crossing_calculators?: string[];
}

export interface BundleStreamRequestPayload {
  patient_note: string;
  bundle_id?: string | null;
  calculator_ids?: string[] | null;
  backend?: LiveBackendName;
  preset?: LivePresetName;
  abstain_on_incomplete?: boolean;
  endpoint_url?: string;
  model_id?: string;
  litert_model_path?: string;
  litert_device?: "cpu" | "gpu" | "npu";
  litert_max_num_tokens?: number;
  temporal_mode?: "admission_baseline" | "latest_current";
}

export type TurnProgressPhase = "extracting" | "repairing" | "repair_queued";

export interface TurnProgressEvent {
  calculator_id: string;
  turn_index: number;
  max_turns: number;
  phase: TurnProgressPhase;
  violations_count: number;
}

export interface BundleResumeRequestPayload {
  bundle_run_id: string;
  shared_scalar_inputs?: Record<string, unknown>;
  per_calc_inputs?: Record<string, Record<string, unknown>>;
  allow_overwrite_grounded?: boolean;
}

export interface BundleResumeResponse {
  bundle_run_id: string;
  bundle_id: string;
  cards: CaseDetailResponse[];
  conflicts: CrossCardScalarConflict[];
  shared_missing_scalars: SharedMissingScalarItem[];
  follow_up_checklist: FollowUpChecklistItem[];
}

export interface ExportSummaryRequestPayload {
  bundle_run_id?: string | null;
  case_outputs?: Record<string, unknown>[] | null;
  format?: "markdown" | "plain_text";
  language?: "en" | "uk" | "ru";
  redact?: boolean;
  include_unverified_notes?: boolean;
  unverified_notes?: string | null;
  patient_note?: string | null;
}

export interface ExportSummaryResponse {
  format: "markdown" | "plain_text";
  language: "en" | "uk" | "ru";
  redacted: boolean;
  include_unverified_notes: boolean;
  filename: string;
  content: string;
}

export interface ChatHistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface CommentaryRequestPayload {
  bundle_run_id: string;
  user_question?: string | null;
  history?: ChatHistoryTurn[];
  language?: "en" | "uk" | "ru";
  deep_think?: boolean;
  reasoning_budget_tokens?: number;
  max_tokens?: number;
  backend?: LiveBackendName;
  endpoint_url?: string;
  model_id?: string;
  backend_profile?: "llama_server" | "openai_strict";
  litert_model_path?: string;
  litert_device?: "cpu" | "gpu" | "npu";
  litert_max_num_tokens?: number;
}
