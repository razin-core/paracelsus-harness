import type { CalculatorInfo, CaseDetailResponse } from "../types/api";

/**
 * Build a deterministic 1..N parameter numbering map matching VerificationPanel row order.
 */
export function buildFieldNumberMap(
  detail: CaseDetailResponse,
  calculator: CalculatorInfo | undefined
): Map<string, number> {
  const ordered: string[] = [];
  const seen = new Set<string>();
  for (const f of calculator?.fields ?? []) {
    ordered.push(f.name);
    seen.add(f.name);
  }
  for (const k of Object.keys(detail.normalized_params)) {
    if (!seen.has(k)) {
      ordered.push(k);
      seen.add(k);
    }
  }
  for (const k of detail.unmentioned_fields) {
    if (!seen.has(k)) {
      ordered.push(k);
      seen.add(k);
    }
  }
  for (const s of detail.verified_spans) {
    if (!seen.has(s.field_name)) {
      ordered.push(s.field_name);
      seen.add(s.field_name);
    }
  }
  const map = new Map<string, number>();
  ordered.forEach((name, idx) => map.set(name, idx + 1));
  return map;
}
