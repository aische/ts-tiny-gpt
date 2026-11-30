/**
 * Gradient clipping by global norm.
 *
 * The global norm is the length of all gradients taken together as one long
 * vector: √(Σ g²) over every element of every parameter. If it exceeds
 * `maxNorm`, every gradient is scaled by maxNorm / norm. That keeps the
 * update's direction and only shortens it, which protects training from a
 * rare huge gradient (a "loss spike").
 */
import type { Tensor } from '../tensor/tensor';

/** √(Σ g²) over all parameters that have a gradient. */
export function globalGradNorm(params: Iterable<Tensor>): number {
  let sumSq = 0;
  for (const p of params) {
    const g = p.grad?.data;
    if (!g) continue;
    for (let i = 0; i < g.length; i++) sumSq += (g[i] as number) * (g[i] as number);
  }
  return Math.sqrt(sumSq);
}

/**
 * Scale gradients down so their global norm is at most `maxNorm`. Returns the
 * norm before clipping (worth logging as a training statistic). A non-finite
 * norm is returned as is, and nothing is scaled.
 */
export function clipGradNorm(params: Iterable<Tensor>, maxNorm: number): number {
  if (!(maxNorm > 0)) throw new RangeError(`maxNorm must be > 0, got ${maxNorm}`);
  const list = [...params];
  const norm = globalGradNorm(list);
  if (norm > maxNorm && Number.isFinite(norm)) {
    const factor = maxNorm / norm;
    for (const p of list) {
      const g = p.grad?.data;
      if (!g) continue;
      for (let i = 0; i < g.length; i++) g[i] = (g[i] as number) * factor;
    }
  }
  return norm;
}
