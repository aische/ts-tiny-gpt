/**
 * Numerical gradient check: compare the gradients computed by backward
 * functions with finite differences (spec §13).
 *
 * The output is reduced to one number with a fixed random projection,
 * L = Σ out ⊙ R. Starting backward from `out` with gradient R gives exactly
 * ∂L/∂input, so the check doesn't depend on any other op being correct.
 * A random R is better than a plain sum, which can hide bugs (e.g. a
 * gradient routed to the wrong position but summing correctly).
 *
 * For each checked input element x:
 *   numeric  = (L(x + ε) − L(x − ε)) / 2ε      (central difference, error O(ε²))
 *   analytic = what backward produced
 * Inputs must be f64: in f32 the rounding noise of L(x ± ε) swamps the difference.
 */
import { randn, type Tensor } from '../tensor/tensor';
import { Rng } from '../util/rng';
import { backward, noGrad } from './graph';

export interface GradcheckOptions {
  /** Finite-difference step. Default 1e-6. */
  eps?: number;
  /** Pass if |analytic − numeric| ≤ atol + rtol·max(|analytic|, |numeric|). */
  atol?: number;
  rtol?: number;
  /** Check at most this many elements per input, chosen at random (default 256). */
  maxChecksPerInput?: number;
  /** Seed for the projection R and the sampled elements. */
  seed?: string;
}

export interface GradcheckResult {
  /** Number of elements compared. */
  checked: number;
  /** Largest |analytic − numeric| over all compared elements. */
  maxAbsError: number;
}

export class GradcheckError extends Error {
  override name = 'GradcheckError';
}

/**
 * Check the gradients of `fn` with respect to every input. Sets
 * `requiresGrad` on the inputs. Throws a GradcheckError describing the worst
 * mismatch if any element fails.
 */
export function gradcheck(
  fn: (...inputs: Tensor[]) => Tensor,
  inputs: Tensor[],
  options: GradcheckOptions = {},
): GradcheckResult {
  const {
    eps = 1e-6,
    atol = 1e-8,
    rtol = 1e-5,
    maxChecksPerInput = 256,
    seed = 'gradcheck',
  } = options;
  inputs.forEach((t, k) => {
    if (t.dtype !== 'f64') {
      throw new GradcheckError(`gradcheck: input ${k} is ${t.dtype}; use f64 inputs`);
    }
  });
  const rng = new Rng(seed);

  // Analytic gradients: backward from out with seed gradient R.
  for (const t of inputs) {
    t.requiresGrad = true;
    t.grad = null;
  }
  const out = fn(...inputs);
  if (!out.requiresGrad)
    throw new GradcheckError('gradcheck: the output does not depend on the inputs');
  const R = randn(out.shape, rng.fork('projection'), { dtype: 'f64' });
  backward(out, { grad: R });
  const analytic = inputs.map((t) => t.grad?.data.slice() ?? new Float64Array(t.numel));

  const projected = () =>
    noGrad(() => {
      const o = fn(...inputs);
      let s = 0;
      for (let i = 0; i < o.numel; i++) s += (o.data[i] as number) * (R.data[i] as number);
      return s;
    });

  let checked = 0;
  let maxAbsError = 0;
  const sampler = rng.fork('elements');
  inputs.forEach((t, k) => {
    const all = Array.from({ length: t.numel }, (_, i) => i);
    const indices =
      t.numel <= maxChecksPerInput ? all : sampler.shuffle(all).slice(0, maxChecksPerInput);
    for (const i of indices) {
      const original = t.data[i] as number;
      t.data[i] = original + eps;
      const plus = projected();
      t.data[i] = original - eps;
      const minus = projected();
      t.data[i] = original;

      const numeric = (plus - minus) / (2 * eps);
      const a = analytic[k]?.[i] as number;
      const error = Math.abs(a - numeric);
      maxAbsError = Math.max(maxAbsError, error);
      checked++;
      if (!(error <= atol + rtol * Math.max(Math.abs(a), Math.abs(numeric)))) {
        const name = t.name ? ` "${t.name}"` : '';
        throw new GradcheckError(
          `gradcheck failed for input ${k}${name} [${t.shape.join(', ')}] at element [${unravel(i, t.shape).join(', ')}]: ` +
            `analytic ${a}, numeric ${numeric}, difference ${error}`,
        );
      }
    }
  });
  return { checked, maxAbsError };
}

/** Flat row-major index → multi-dimensional index. */
function unravel(flat: number, shape: readonly number[]): number[] {
  const index = new Array<number>(shape.length);
  for (let d = shape.length - 1; d >= 0; d--) {
    const size = shape[d] as number;
    index[d] = flat % size;
    flat = Math.floor(flat / size);
  }
  return index;
}
