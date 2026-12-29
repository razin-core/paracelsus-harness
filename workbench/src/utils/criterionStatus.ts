import type { CaseDetailResponse, EffectiveCriterionStatus } from "../types/api";

export type DisplayCriterionStatus = EffectiveCriterionStatus | "missing" | "unknown";

function isEffectiveStatus(value: unknown): value is EffectiveCriterionStatus {
  return value === "present" || value === "absent" || value === "not_mentioned";
}

/**
 * Resolve per-field criterion status with backend `effective_criterion_status`
 * as the primary source of truth and safe fallback for legacy saved traces.
 * Never falls back fail-open to `"present"` when status cannot be determined.
 */
export function resolveCriterionStatusByField(
  detail: CaseDetailResponse
): Map<string, EffectiveCriterionStatus> {
  const map = new Map<string, EffectiveCriterionStatus>();

  if (detail.effective_criterion_status) {
    for (const [field, status] of Object.entries(detail.effective_criterion_status)) {
      if (isEffectiveStatus(status)) {
        map.set(field, status);
      }
    }
    if (map.size > 0) {
      return map;
    }
  }

  // Legacy fallback: accumulate accepted statuses from non-resume extraction turns
  // earliest -> latest, skipping fields that failed Gate 1-3 on that turn.
  for (const turn of detail.turns) {
    if (turn.raw_response_text === "[operator_resume]") {
      continue;
    }
    const rawParams = turn.parsed_payload?.parameters as
      | Record<string, { status?: unknown } | undefined>
      | undefined;
    if (!rawParams || typeof rawParams !== "object") {
      continue;
    }

    const violatedFields = new Set<string>();
    for (const v of turn.guard_result?.violations ?? []) {
      violatedFields.add(v.field_name);
      for (const rf of v.related_fields ?? []) {
        violatedFields.add(rf);
      }
    }
    const turnNorm = turn.guard_result?.normalized_params ?? {};
    const turnUnmentioned = new Set(turn.guard_result?.unmentioned_fields ?? []);

    for (const [field, entry] of Object.entries(rawParams)) {
      if (violatedFields.has(field) || !entry || !isEffectiveStatus(entry.status)) {
        continue;
      }
      if (!(field in turnNorm) && !turnUnmentioned.has(field)) {
        continue;
      }
      if ((turn.frozen_field_overwrites_blocked ?? 0) > 0 && map.has(field)) {
        continue;
      }
      map.set(field, entry.status);
    }
  }

  const finalViolationFields = new Set(detail.violations.map((v) => v.field_name));
  for (const field of finalViolationFields) {
    map.delete(field);
  }

  for (const field of detail.unmentioned_fields) {
    if (detail.parameter_provenance[field] !== "operator_supplied") {
      map.set(field, "not_mentioned");
    }
  }

  for (const [field, prov] of Object.entries(detail.parameter_provenance)) {
    if (prov === "operator_supplied") {
      const val = detail.normalized_params[field];
      if (typeof val === "boolean") {
        map.set(field, val ? "present" : "absent");
      } else if (val !== undefined) {
        map.set(field, "present");
      }
    } else if (prov === "default_zero_fill") {
      map.set(field, "not_mentioned");
    }
  }

  for (const [field, val] of Object.entries(detail.normalized_params)) {
    if (finalViolationFields.has(field)) {
      continue;
    }
    if (typeof val === "boolean" && !map.has(field)) {
      map.set(field, val ? "present" : "absent");
    }
  }

  return map;
}

export function getDisplayCriterionStatus(
  detail: CaseDetailResponse,
  statusMap: Map<string, EffectiveCriterionStatus>,
  fieldName: string
): DisplayCriterionStatus {
  const resolved = statusMap.get(fieldName);
  if (resolved) {
    return resolved;
  }
  if (detail.unmentioned_fields.includes(fieldName)) {
    return "not_mentioned";
  }
  if (detail.normalized_params[fieldName] === undefined) {
    return "missing";
  }
  return "unknown";
}
