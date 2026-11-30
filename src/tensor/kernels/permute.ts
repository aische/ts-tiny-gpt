/**
 * Reorder the dimensions of a row-major array (a generalized transpose).
 *
 * Output dimension d is input dimension perm[d]. With shape [B, T, H, D] and
 * perm [0, 2, 1, 3], the result has shape [B, H, T, D]: this is how attention
 * splits the embedding into heads.
 *
 * Walks the output in order and keeps a running offset into the input,
 * updated like an odometer, so there's no division per element.
 */
import type { Shape } from '../../util/shape';
import type { Data } from '../tensor';
import { checkLength, checkNoOverlap } from './check';

/** Shape after applying `perm`. Throws if `perm` isn't a permutation of 0..ndim-1. */
export function permutedShape(shape: Shape, perm: readonly number[]): number[] {
  const n = shape.length;
  const seen = new Set(perm);
  if (
    perm.length !== n ||
    seen.size !== n ||
    perm.some((p) => !Number.isInteger(p) || p < 0 || p >= n)
  ) {
    throw new RangeError(`[${perm.join(', ')}] is not a permutation of the ${n} dimensions`);
  }
  return perm.map((p) => shape[p] as number);
}

/** The permutation that undoes `perm`. */
export function inversePermutation(perm: readonly number[]): number[] {
  const inv = new Array<number>(perm.length);
  perm.forEach((p, d) => {
    inv[p] = d;
  });
  return inv;
}

export function permute(
  src: Data,
  shape: Shape,
  perm: readonly number[],
  out: Data,
  accumulate = false,
): void {
  const outShape = permutedShape(shape, perm);
  checkLength(out, src.length, 'out', 'permute');
  checkNoOverlap(out, src, 'src', 'permute');

  const n = shape.length;
  // Row-major strides of the input, then the input stride for each output dimension.
  const inStrides = new Array<number>(n);
  let stride = 1;
  for (let d = n - 1; d >= 0; d--) {
    inStrides[d] = stride;
    stride *= shape[d] as number;
  }
  const step = perm.map((p) => inStrides[p] as number);

  const index = new Array<number>(n).fill(0);
  let srcOffset = 0;
  for (let o = 0; o < out.length; o++) {
    const v = src[srcOffset] as number;
    out[o] = accumulate ? (out[o] as number) + v : v;
    // Advance the output index like an odometer, keeping srcOffset in sync.
    for (let d = n - 1; d >= 0; d--) {
      index[d] = (index[d] as number) + 1;
      srcOffset += step[d] as number;
      if ((index[d] as number) < (outShape[d] as number)) break;
      srcOffset -= (step[d] as number) * (outShape[d] as number);
      index[d] = 0;
    }
  }
}
