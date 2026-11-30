/**
 * Softmax: turn a row of scores into probabilities, p_j = exp(x_j) / Σ_k exp(x_k).
 *
 * Subtracting the row maximum first gives the same result (the factor exp(-m)
 * cancels) but keeps every exponent ≤ 0, so exp never overflows. Without it,
 * scores around 1000 would produce Infinity / Infinity = NaN.
 *
 * `out` may be the same array as the input.
 */
import type { Data } from '../tensor';
import { checkLength } from './check';

/** Softmax of each row of a [rows, cols] matrix. */
export function softmaxRows(x: Data, out: Data, rows: number, cols: number): void {
  checkLength(x, rows * cols, 'x', 'softmaxRows');
  checkLength(out, rows * cols, 'out', 'softmaxRows');
  for (let r = 0; r < rows; r++) softmaxSpan(x, out, r * cols, cols);
}

/**
 * Causal softmax for attention: in each T×T score matrix, row i may only look
 * at columns 0..i (a token can't attend to later tokens). Columns j > i are
 * treated as -∞, so their probability is exactly 0.
 *
 * `scores` holds any number of stacked T×T matrices (e.g. batch × heads).
 */
export function causalSoftmax(scores: Data, out: Data, T: number): void {
  checkLength(out, scores.length, 'out', 'causalSoftmax');
  if (T === 0 || scores.length % (T * T) !== 0) {
    throw new RangeError(
      `causalSoftmax: length ${scores.length} is not a multiple of T² = ${T * T}`,
    );
  }
  const matrices = scores.length / (T * T);
  for (let m = 0; m < matrices; m++) {
    for (let i = 0; i < T; i++) {
      const row = (m * T + i) * T;
      softmaxSpan(scores, out, row, i + 1); // the visible part: columns 0..i
      out.fill(0, row + i + 1, row + T); // the masked future
    }
  }
}

/** Softmax over x[start .. start+len), written to the same positions of out. */
function softmaxSpan(x: Data, out: Data, start: number, len: number): void {
  const end = start + len;
  let max = Number.NEGATIVE_INFINITY;
  for (let j = start; j < end; j++) max = Math.max(max, x[j] as number);
  let sum = 0;
  for (let j = start; j < end; j++) {
    const e = Math.exp((x[j] as number) - max);
    out[j] = e;
    sum += e;
  }
  const inv = 1 / sum;
  for (let j = start; j < end; j++) out[j] = (out[j] as number) * inv;
}

/**
 * Backward pass of softmax over rows: given p = softmax(s) and dp = ∂L/∂p,
 *
 *   ds_j = p_j · (dp_j − Σ_k dp_k · p_k)
 *
 * (from ∂p_k/∂s_j = p_k·(δ_kj − p_j)). Writes ds, or adds to it with
 * `accumulate`. Also correct for causal softmax: masked entries have p = 0,
 * so their gradient is 0.
 */
export function softmaxBackward(
  p: Data,
  dp: Data,
  ds: Data,
  rows: number,
  cols: number,
  accumulate = false,
): void {
  checkLength(p, rows * cols, 'p', 'softmaxBackward');
  checkLength(dp, rows * cols, 'dp', 'softmaxBackward');
  checkLength(ds, rows * cols, 'ds', 'softmaxBackward');
  for (let r = 0; r < rows; r++) {
    const row = r * cols;
    let dot = 0;
    for (let j = 0; j < cols; j++) dot += (dp[row + j] as number) * (p[row + j] as number);
    for (let j = 0; j < cols; j++) {
      const v = (p[row + j] as number) * ((dp[row + j] as number) - dot);
      ds[row + j] = accumulate ? (ds[row + j] as number) + v : v;
    }
  }
}
