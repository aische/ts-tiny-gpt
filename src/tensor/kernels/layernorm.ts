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

/**
 * Layer normalization, backward pass. With x̂ = (x − μ)·rstd and ĝ = dy ⊙ γ,
 * per row (means over the D columns):
 *
 *   dβ += Σ_rows dy
 *   dγ += Σ_rows dy ⊙ x̂
 *   dx += rstd · (ĝ − mean(ĝ) − x̂ · mean(ĝ ⊙ x̂))
 *
 * Why dx looks like that: x̂ depends on every element of its row through μ
 * and σ. Differentiating through both removes from ĝ its mean (the μ path)
 * and its component along x̂ (the σ path).
 *
 * Gradients are added into dx, dgamma and dbeta; pass null for any not needed.
 */
export function layerNormBackward(
  x: Data,
  gamma: Data,
  mean: Data,
  rstd: Data,
  dy: Data,
  dx: Data | null,
  dgamma: Data | null,
  dbeta: Data | null,
  rows: number,
  cols: number,
): void {
  const fn = 'layerNormBackward';
  checkLength(x, rows * cols, 'x', fn);
  checkLength(dy, rows * cols, 'dy', fn);
  checkLength(gamma, cols, 'gamma', fn);
  checkLength(mean, rows, 'mean', fn);
  checkLength(rstd, rows, 'rstd', fn);
  if (dx) checkLength(dx, rows * cols, 'dx', fn);
  if (dgamma) checkLength(dgamma, cols, 'dgamma', fn);
  if (dbeta) checkLength(dbeta, cols, 'dbeta', fn);

  for (let r = 0; r < rows; r++) {
    const row = r * cols;
    const mu = mean[r] as number;
    const rs = rstd[r] as number;
    // First pass: the two row means, and the parameter gradients.
    let meanG = 0;
    let meanGX = 0;
    for (let c = 0; c < cols; c++) {
      const xhat = ((x[row + c] as number) - mu) * rs;
      const d = dy[row + c] as number;
      const g = d * (gamma[c] as number);
      meanG += g;
      meanGX += g * xhat;
      if (dgamma) dgamma[c] = (dgamma[c] as number) + d * xhat;
      if (dbeta) dbeta[c] = (dbeta[c] as number) + d;
    }
    if (!dx) continue;
    meanG /= cols;
    meanGX /= cols;
    // Second pass: the input gradient.
    for (let c = 0; c < cols; c++) {
      const xhat = ((x[row + c] as number) - mu) * rs;
      const g = (dy[row + c] as number) * (gamma[c] as number);
      dx[row + c] = (dx[row + c] as number) + rs * (g - meanG - xhat * meanGX);
    }
  }
}
