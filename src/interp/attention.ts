/**
 * Attention patterns for visualization and quick head summaries (spec §9.2,
 * issue 704). Works on activation records of `blocks.<l>.attn.hook_pattern`
 * made with all positions (701).
 *
 * A pattern row q holds the probabilities with which query position q reads
 * from key positions 0 … q. Keys after q are masked (causal attention): they
 * are not "probability 0 by choice" but impossible, and the UI draws them
 * empty.
 *
 * Caution (spec §9.2): attention weights show where information is read
 * from, not why the model produced an output. Causal claims need
 * interventions (ablation, 802).
 */
import type { ActivationRecord } from './recorder';

export interface PatternMatrix {
  layer: number;
  head: number;
  /** Tokens (rows = queries, columns = keys). */
  T: number;
  /** T × T probabilities, row-major; masked cells are 0. */
  values: Float32Array | Float64Array;
  /** Whether a cell is masked (key after query), i.e. never attendable. */
  masked: (query: number, key: number) => boolean;
}

function checkPatternRecord(record: ActivationRecord): [number, number] {
  if (!record.site.endsWith('attn.hook_pattern')) {
    throw new RangeError(`${record.site} is not an attention pattern`);
  }
  const [H, P, T] = record.shape as [number, number, number];
  if (P !== T || record.positions.some((p, i) => p !== i)) {
    throw new RangeError('attention views need patterns recorded at all positions');
  }
  return [H, T];
}

/** The T × T pattern of one head, exactly as `hook_pattern` produced it. */
export function patternMatrix(record: ActivationRecord, head: number): PatternMatrix {
  const [, T] = checkPatternRecord(record);
  const h = (record.heads as number[]).indexOf(head);
  if (h < 0) throw new RangeError(`head ${head} was not recorded`);
  return {
    layer: record.layer as number,
    head,
    T,
    values: record.data.slice(h * T * T, (h + 1) * T * T),
    masked: (q, k) => k > q,
  };
}

/** For one query token: its attention row in every recorded layer and head. */
export function attentionFrom(
  records: ActivationRecord[],
  query: number,
): { layer: number; head: number; weights: number[] }[] {
  const out: { layer: number; head: number; weights: number[] }[] = [];
  for (const r of records) {
    const [, T] = checkPatternRecord(r);
    if (query < 0 || query >= T) throw new RangeError(`query ${query} not in 0..${T - 1}`);
    (r.heads as number[]).forEach((head, h) => {
      const row = h * T * T + query * T;
      out.push({
        layer: r.layer as number,
        head,
        weights: Array.from(r.data.subarray(row, row + query + 1)),
      });
    });
  }
  return out;
}

export interface HeadSummary {
  layer: number;
  head: number;
  /** Mean attention from each token to the one before it (queries ≥ 1). */
  previous: number;
  /** Mean attention to the first token (queries ≥ 1). */
  first: number;
  /** Mean attention to itself (queries ≥ 1). */
  self: number;
  /** Mean entropy of the rows divided by the uniform row's, ln(q + 1): 1 = spread evenly, 0 = one token. */
  entropy: number;
  /** Rows averaged over. */
  rows: number;
}

/**
 * Per-head averages over every query position ≥ 1 of every recorded input:
 * hints at roles such as previous-token heads (previous ≈ 1) or attention
 * sinks on the first token (first ≈ 1). Position 0 is skipped: it can only
 * attend to itself.
 */
export function headSummaries(records: ActivationRecord[]): HeadSummary[] {
  const sums = new Map<string, HeadSummary>();
  for (const r of records) {
    const [, T] = checkPatternRecord(r);
    (r.heads as number[]).forEach((head, h) => {
      const key = `${r.layer}/${head}`;
      const s = sums.get(key) ?? {
        layer: r.layer as number,
        head,
        previous: 0,
        first: 0,
        self: 0,
        entropy: 0,
        rows: 0,
      };
      for (let q = 1; q < T; q++) {
        const row = h * T * T + q * T;
        s.previous += r.data[row + q - 1] as number;
        s.first += r.data[row] as number;
        s.self += r.data[row + q] as number;
        let H = 0;
        for (let k = 0; k <= q; k++) {
          const p = r.data[row + k] as number;
          if (p > 0) H -= p * Math.log(p);
        }
        s.entropy += H / Math.log(q + 1);
        s.rows++;
      }
      sums.set(key, s);
    });
  }
  return [...sums.values()]
    .map((s) =>
      s.rows === 0
        ? s
        : {
            ...s,
            previous: s.previous / s.rows,
            first: s.first / s.rows,
            self: s.self / s.rows,
            entropy: s.entropy / s.rows,
          },
    )
    .sort((a, b) => a.layer - b.layer || a.head - b.head);
}
