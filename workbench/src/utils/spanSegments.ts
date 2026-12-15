import type { SpanTone, VerifiedEvidenceSpan } from "../types/api";

export interface AnnotatedSpan extends VerifiedEvidenceSpan {
  tone: SpanTone;
}

export interface AtomicTextSegment {
  key: string;
  start: number;
  end: number;
  text: string;
  spans: AnnotatedSpan[];
  primaryTone: SpanTone | null;
}

const TONE_PRIORITY: Record<SpanTone, number> = {
  violation: 4,
  warning: 3,
  absent: 2,
  extracted: 1,
};

/**
 * Deterministically partition a Patient Note into non-overlapping atomic segments
 * even when multiple verified_spans share or overlap character offsets
 * (e.g. "72 yo male" used for both `age` and `sex`).
 */
export function buildAtomicSegments(
  note: string,
  spans: AnnotatedSpan[]
): AtomicTextSegment[] {
  const len = note.length;
  if (len === 0) {
    return [];
  }

  const validSpans = spans
    .map((s) => ({
      ...s,
      start_offset: Math.max(0, Math.min(len, s.start_offset)),
      end_offset: Math.max(0, Math.min(len, s.end_offset)),
    }))
    .filter((s) => s.end_offset > s.start_offset);

  if (validSpans.length === 0) {
    return [
      {
        key: `0-${len}`,
        start: 0,
        end: len,
        text: note,
        spans: [],
        primaryTone: null,
      },
    ];
  }

  const boundarySet = new Set<number>([0, len]);
  for (const s of validSpans) {
    boundarySet.add(s.start_offset);
    boundarySet.add(s.end_offset);
  }
  const boundaries = Array.from(boundarySet).sort((a, b) => a - b);

  const segments: AtomicTextSegment[] = [];
  for (let i = 0; i < boundaries.length - 1; i += 1) {
    const start = boundaries[i];
    const end = boundaries[i + 1];
    if (end <= start) continue;

    const covering = validSpans.filter(
      (s) => s.start_offset <= start && s.end_offset >= end
    );
    let primaryTone: SpanTone | null = null;
    for (const s of covering) {
      if (primaryTone === null || TONE_PRIORITY[s.tone] > TONE_PRIORITY[primaryTone]) {
        primaryTone = s.tone;
      }
    }

    segments.push({
      key: `${start}-${end}`,
      start,
      end,
      text: note.slice(start, end),
      spans: covering,
      primaryTone,
    });
  }
  return segments;
}
