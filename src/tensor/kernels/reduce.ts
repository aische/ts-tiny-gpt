/** Reductions. Sums are accumulated in a JS number (f64), whatever the array type. */
import type { Data } from '../tensor';
import { checkLength } from './check';

export function sum(a: Data): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] as number;
  return s;
}

export function mean(a: Data): number {
  if (a.length === 0) throw new RangeError('mean of an empty array');
  return sum(a) / a.length;
}

/**
 * out[c] = Σ_r x[r, c]: sum a [rows, cols] matrix over its rows. This is the
 * gradient of a bias that was added to every row (see `addBias`).
 */
export function sumRows(x: Data, out: Data, rows: number, cols: number, accumulate = false): void {
  checkLength(x, rows * cols, 'x', 'sumRows');
  checkLength(out, cols, 'out', 'sumRows');
  if (!accumulate) out.fill(0);
  for (let r = 0; r < rows; r++) {
    const row = r * cols;
    for (let c = 0; c < cols; c++) out[c] = (out[c] as number) + (x[row + c] as number);
  }
}

/** out[r] = max_c x[r, c] */
export function maxPerRow(x: Data, out: Data, rows: number, cols: number): void {
  checkLength(x, rows * cols, 'x', 'maxPerRow');
  checkLength(out, rows, 'out', 'maxPerRow');
  if (cols === 0) throw new RangeError('maxPerRow: rows are empty');
  for (let r = 0; r < rows; r++) {
    const row = r * cols;
    let m = x[row] as number;
    for (let c = 1; c < cols; c++) m = Math.max(m, x[row + c] as number);
    out[r] = m;
  }
}
