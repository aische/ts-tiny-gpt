/**
 * Layer normalization, forward pass (the backward pass is part of the fused
 * op in issue 205).
 *
 * For each row x of length D:
 *   μ    = mean(x)
 *   σ²   = mean((x − μ)²)             (biased variance, as in PyTorch)
 *   rstd = 1 / √(σ² + ε)
 *   y    = γ ⊙ (x − μ) · rstd + β
 *
 * μ and rstd are written out per row because the backward pass needs them.
 */
import type { Data } from '../tensor';
import { checkLength } from './check';

export const LAYERNORM_EPS = 1e-5;

export function layerNormForward(
  x: Data,
  gamma: Data,
  beta: Data,
  out: Data,
  mean: Data,
  rstd: Data,
  rows: number,
  cols: number,
  eps = LAYERNORM_EPS,
): void {
  const fn = 'layerNormForward';
  checkLength(x, rows * cols, 'x', fn);
  checkLength(gamma, cols, 'gamma', fn);
  checkLength(beta, cols, 'beta', fn);
  checkLength(out, rows * cols, 'out', fn);
  checkLength(mean, rows, 'mean', fn);
  checkLength(rstd, rows, 'rstd', fn);

  for (let r = 0; r < rows; r++) {
    const row = r * cols;
    let mu = 0;
    for (let c = 0; c < cols; c++) mu += x[row + c] as number;
    mu /= cols;
    let variance = 0;
    for (let c = 0; c < cols; c++) {
      const d = (x[row + c] as number) - mu;
      variance += d * d;
    }
    variance /= cols;
    const rs = 1 / Math.sqrt(variance + eps);
    for (let c = 0; c < cols; c++) {
      out[row + c] =
        (gamma[c] as number) * ((x[row + c] as number) - mu) * rs + (beta[c] as number);
    }
    mean[r] = mu;
    rstd[r] = rs;
  }
}
