/**
 * GELU activation, tanh approximation (as in GPT-2):
 *
 *   u = c · (x + 0.044715·x³),  c = √(2/π)
 *   t = tanh(u)
 *   gelu(x)  = 0.5 · x · (1 + t)
 *   gelu'(x) = 0.5 · (1 + t) + 0.5 · x · (1 − t²) · c · (1 + 3·0.044715·x²)
 *
 * The derivative follows from the product rule and tanh' = 1 − tanh².
 * The exact GELU is x·Φ(x) with Φ the normal CDF; this approximation is within
 * about 5e-4 of it everywhere.
 */
import type { Data } from '../tensor';
import { checkLength } from './check';

const C = Math.sqrt(2 / Math.PI);
const A = 0.044715;

export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(C * (x + A * x * x * x)));
}

export function geluDerivative(x: number): number {
  const t = Math.tanh(C * (x + A * x * x * x));
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * C * (1 + 3 * A * x * x);
}

/** out = gelu(x). `out` may be the same array as `x`. */
export function geluForward(x: Data, out: Data): void {
  checkLength(out, x.length, 'out', 'geluForward');
  for (let i = 0; i < x.length; i++) out[i] = gelu(x[i] as number);
}

/** dx = dy ⊙ gelu'(x), or dx += … with `accumulate`. */
export function geluBackward(x: Data, dy: Data, dx: Data, accumulate = false): void {
  checkLength(dy, x.length, 'dy', 'geluBackward');
  checkLength(dx, x.length, 'dx', 'geluBackward');
  for (let i = 0; i < x.length; i++) {
    const g = (dy[i] as number) * geluDerivative(x[i] as number);
    dx[i] = accumulate ? (dx[i] as number) + g : g;
  }
}
