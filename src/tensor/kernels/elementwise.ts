/**
 * Elementwise kernels. `out` may be the same array as an input (in place),
 * since each output element depends only on the inputs at the same position.
 */
import type { Data } from '../tensor';
import { checkLength } from './check';

/** out = a + b */
export function add(a: Data, b: Data, out: Data): void {
  checkLength(a, out.length, 'a', 'add');
  checkLength(b, out.length, 'b', 'add');
  for (let i = 0; i < out.length; i++) out[i] = (a[i] as number) + (b[i] as number);
}

/** out = a - b */
export function sub(a: Data, b: Data, out: Data): void {
  checkLength(a, out.length, 'a', 'sub');
  checkLength(b, out.length, 'b', 'sub');
  for (let i = 0; i < out.length; i++) out[i] = (a[i] as number) - (b[i] as number);
}

/** out = a ⊙ b (elementwise product) */
export function mul(a: Data, b: Data, out: Data): void {
  checkLength(a, out.length, 'a', 'mul');
  checkLength(b, out.length, 'b', 'mul');
  for (let i = 0; i < out.length; i++) out[i] = (a[i] as number) * (b[i] as number);
}

/** out = s · a */
export function scale(a: Data, s: number, out: Data): void {
  checkLength(a, out.length, 'a', 'scale');
  for (let i = 0; i < out.length; i++) out[i] = s * (a[i] as number);
}

/** y += alpha · x (named after the BLAS routine). Used to accumulate gradients. */
export function axpy(alpha: number, x: Data, y: Data): void {
  checkLength(x, y.length, 'x', 'axpy');
  for (let i = 0; i < y.length; i++) y[i] = (y[i] as number) + alpha * (x[i] as number);
}

/** out[r, c] = x[r, c] + bias[c]: add a vector to every row of a [rows, cols] matrix. */
export function addBias(x: Data, bias: Data, out: Data, rows: number, cols: number): void {
  checkLength(x, rows * cols, 'x', 'addBias');
  checkLength(bias, cols, 'bias', 'addBias');
  checkLength(out, rows * cols, 'out', 'addBias');
  for (let r = 0; r < rows; r++) {
    const row = r * cols;
    for (let c = 0; c < cols; c++) out[row + c] = (x[row + c] as number) + (bias[c] as number);
  }
}

/** out += a ⊙ b. The backward pass of an elementwise product uses this. */
export function addProduct(a: Data, b: Data, out: Data): void {
  checkLength(a, out.length, 'a', 'addProduct');
  checkLength(b, out.length, 'b', 'addProduct');
  for (let i = 0; i < out.length; i++)
    out[i] = (out[i] as number) + (a[i] as number) * (b[i] as number);
}
